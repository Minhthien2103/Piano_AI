"""
FastAPI backend for Pianora Studio.
Serves the minimalist HTML/CSS/JS workspace and exposes score, practice, and RAG endpoints.
"""

from dataclasses import dataclass, field
from email.parser import BytesParser
from email.policy import default as email_default_policy
import argparse
import asyncio
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import uuid
from typing import Any, Callable

# Prevent HuggingFace transformers from pulling TensorFlow / mutating TF_USE_LEGACY_KERAS="1"
os.environ.setdefault("USE_TF", "0")
os.environ.pop("TF_USE_LEGACY_KERAS", None)

# Ensure project root is importable regardless of working directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config import (
    EMBEDDING_DEVICE,
    OLLAMA_MODEL_NAME,
    RAW_MUSICXML_DIR,
    SLM_PRESETS,
    get_pipeline_models_metadata,
    resolve_slm_model,
)

UI_DIR = os.path.join(PROJECT_ROOT, "src", "ui")

app = FastAPI(title="Pianora Studio", version="2.0.0")


class _NoCacheStaticFiles(StaticFiles):
    """Serve static frontend assets with no-cache headers without wrapping API streams in BaseHTTPMiddleware."""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return response


app.mount("/static", _NoCacheStaticFiles(directory=UI_DIR), name="static")

PITCH_NAMES_ASCII = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAX_ACTIVE_SESSIONS = 6


@dataclass
class UploadedPart:
    filename: str
    content: bytes


@dataclass
class ScoreSession:
    session_id: str
    filename: str
    musicxml_path: str
    musicxml_name: str
    omr_engine: str
    roll_data: dict[str, Any]
    analysis: dict[str, Any]
    qa_chain: Any = None
    rag_ready: bool = False
    rag_error: str | None = None
    warnings: list[str] = field(default_factory=list)
    page_image_paths: list[str] = field(default_factory=list)
    pages_dir: str | None = None
    sheet_layout: dict[str, Any] = field(default_factory=dict)


_SESSIONS: dict[str, ScoreSession] = {}
_DEMO_CLIP_CACHE: dict[str, Any] | None = None
_EMBEDDER_SINGLETON: Any = None
_CHATBOT_SINGLETON: Any = None
_TRACKER_SINGLETON: Any = None
_LIBRARY_RETRIEVER_SINGLETON: Any = None
_SESSION_STORE_SINGLETON: Any = None
_REMOTE_HOMR_HANDLER: Callable[..., tuple[str, list[str]]] | None = None
_REMOTE_LLM_ADAPTER: Any = None
_RUNTIME_SLM_MODEL: str = OLLAMA_MODEL_NAME
_RUNTIME_EMBED_DEVICE: str = EMBEDDING_DEVICE


def get_session_store():
    global _SESSION_STORE_SINGLETON
    if _SESSION_STORE_SINGLETON is None:
        from src.app.session_store import SessionStore
        _SESSION_STORE_SINGLETON = SessionStore()
    return _SESSION_STORE_SINGLETON


def register_remote_homr_handler(handler: Callable[..., tuple[str, list[str]]] | None) -> None:
    """Optional hook used by serverless deployments (e.g. Modal) to offload HOMR GPU inference."""
    global _REMOTE_HOMR_HANDLER
    _REMOTE_HOMR_HANDLER = handler


def register_remote_llm_adapter(adapter: Any) -> None:
    """Optional hook used by serverless deployments (e.g. Modal) to stream LLM via remote GPU worker."""
    global _REMOTE_LLM_ADAPTER, _CHATBOT_SINGLETON
    _REMOTE_LLM_ADAPTER = adapter
    _CHATBOT_SINGLETON = None


def _get_library_retriever():
    global _LIBRARY_RETRIEVER_SINGLETON
    if _LIBRARY_RETRIEVER_SINGLETON is None:
        from src.library.catalog import LibraryCatalogRetriever
        _LIBRARY_RETRIEVER_SINGLETON = LibraryCatalogRetriever()
    return _LIBRARY_RETRIEVER_SINGLETON


def _get_embedder():
    global _EMBEDDER_SINGLETON
    if _EMBEDDER_SINGLETON is None:
        from src.rag.embeddings import DocumentEmbedder
        _EMBEDDER_SINGLETON = DocumentEmbedder(device=_RUNTIME_EMBED_DEVICE)
    return _EMBEDDER_SINGLETON


def _get_chatbot():
    global _CHATBOT_SINGLETON
    if _CHATBOT_SINGLETON is None:
        from src.rag.chatbot import MusicTutorChatbot
        _CHATBOT_SINGLETON = MusicTutorChatbot(
            model_name=_RUNTIME_SLM_MODEL,
            custom_llm=_REMOTE_LLM_ADAPTER,
        )
    return _CHATBOT_SINGLETON


def _get_pitch_tracker():
    global _TRACKER_SINGLETON
    if _TRACKER_SINGLETON is None:
        from src.audio.pitch_tracker import PitchTracker
        _TRACKER_SINGLETON = PitchTracker()
    return _TRACKER_SINGLETON


def midi_to_ascii_note(midi_num: int) -> str:
    """Deterministic ASCII note name (e.g. 60 -> C4, 61 -> C#4) without Unicode sharps."""
    octave = (midi_num // 12) - 1
    pc = PITCH_NAMES_ASCII[midi_num % 12]
    return f"{pc}{octave}"


def format_music21_note_display(raw_name: str, midi_num: int) -> str:
    """Normalize music21 flat notation (e.g. 'B-3' -> 'Bb3') for clean UI display."""
    if not raw_name:
        return midi_to_ascii_note(midi_num)
    # music21 uses '-' for flat before the octave digit (e.g. E-4, B--4)
    prefix = raw_name[:-1] if raw_name[-1].isdigit() else raw_name
    suffix = raw_name[-1] if raw_name[-1].isdigit() else ""
    return prefix.replace("-", "b") + suffix


async def parse_multipart_request(request: Request) -> tuple[dict[str, str], dict[str, list[UploadedPart]]]:
    """
    Parse multipart/form-data using python-multipart when installed,
    falling back to stdlib email.parser.BytesParser so uploads work without extra binary wheels.
    """
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type.lower():
        raise HTTPException(status_code=400, detail="Expected multipart/form-data request.")

    try:
        import multipart  # noqa: F401
        form = await request.form()
        fields: dict[str, str] = {}
        files: dict[str, list[UploadedPart]] = {}
        for key, value in form.multi_items():
            if hasattr(value, "filename") and value.filename is not None:
                data = await value.read()
                files.setdefault(key, []).append(UploadedPart(filename=value.filename, content=data))
            else:
                fields[key] = str(value)
        return fields, files
    except ImportError:
        body = await request.body()
        raw_msg = (
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
        )
        msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
        if not msg.is_multipart():
            raise HTTPException(status_code=400, detail="Malformed multipart payload.")

        fields = {}
        files = {}
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            filename = part.get_filename()
            payload = part.get_payload(decode=True) or b""
            if filename is not None:
                files.setdefault(name, []).append(UploadedPart(filename=filename, content=payload))
            else:
                charset = part.get_content_charset() or "utf-8"
                fields[name] = payload.decode(charset, errors="replace")
        return fields, files


def _cleanup_session_files(session: ScoreSession | None) -> None:
    if session and session.pages_dir and os.path.isdir(session.pages_dir):
        shutil.rmtree(session.pages_dir, ignore_errors=True)


def _store_session(session: ScoreSession) -> None:
    while len(_SESSIONS) >= MAX_ACTIVE_SESSIONS:
        oldest_key = next(iter(_SESSIONS))
        evicted = _SESSIONS.pop(oldest_key, None)
        _cleanup_session_files(evicted)
    _SESSIONS[session.session_id] = session


def _run_homr_images(
    image_paths: list[str],
    base_name: str,
    out_dir: str,
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[str, list[str]]:
    if _REMOTE_HOMR_HANDLER is not None:
        return _REMOTE_HOMR_HANDLER(image_paths, base_name, out_dir, on_progress)
    from src.omr.homr_runner import HomrRunner

    return HomrRunner(output_dir=out_dir).process_images(
        image_paths,
        base_name,
        on_progress=on_progress,
        return_warnings=True,
    )


def _process_score_sync(
    uploaded_files: list[UploadedPart],
    omr_engine: str,
    fix_lh_octave: bool,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> ScoreSession:
    from PIL import Image
    from src.parser.mxml_parser import MusicXMLParser
    from src.analyzer.difficulty_scorer import DifficultyScorer
    from src.analyzer.practice_advisor import PracticeAdvisor
    from src.omr.audiveris_runner import AudiverisRunner
    from src.omr.preprocessor import preprocess_for_audiveris
    from src.omr.postprocessor import postprocess_musicxml

    def _emit(current: int, total: int, message: str, percent: int) -> None:
        if progress_cb is not None:
            progress_cb(
                {
                    "type": "progress",
                    "current": current,
                    "total": total,
                    "percent": percent,
                    "message": message,
                }
            )

    first_name = os.path.basename(uploaded_files[0].filename)
    base_name = os.path.splitext(first_name)[0]
    out_dir = os.path.abspath(os.path.join(PROJECT_ROOT, RAW_MUSICXML_DIR))
    os.makedirs(out_dir, exist_ok=True)

    session_id = uuid.uuid4().hex
    session_pages_dir = os.path.join(out_dir, "_session_pages", session_id)
    session_page_paths: list[str] = []

    def _persist_session_pages(img_paths: list[str]) -> None:
        if not img_paths:
            return
        os.makedirs(session_pages_dir, exist_ok=True)
        for idx_p, src_p in enumerate(img_paths):
            if os.path.isfile(src_p):
                dst_p = os.path.join(session_pages_dir, f"page_{idx_p}.png")
                shutil.copy2(src_p, dst_p)
                session_page_paths.append(dst_p)

    used_engine = "musicxml"
    warnings: list[str] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Case 1: Pre-existing MusicXML / MXL
        if len(uploaded_files) == 1 and first_name.lower().endswith((".xml", ".musicxml", ".mxl")):
            _emit(1, 1, "Đang đọc file MusicXML...", 30)
            musicxml_path = os.path.join(out_dir, first_name)
            with open(musicxml_path, "wb") as f:
                f.write(uploaded_files[0].content)

        # Case 2: Single PDF
        elif len(uploaded_files) == 1 and first_name.lower().endswith(".pdf"):
            input_path = os.path.join(tmp_dir, first_name)
            with open(input_path, "wb") as f:
                f.write(uploaded_files[0].content)

            if omr_engine == "homr":
                used_engine = "homr"
                try:
                    from src.omr.pdf_utils import render_pdf_to_pngs

                    _emit(0, 1, "Đang tách các trang PDF...", 8)
                    saved_paths = render_pdf_to_pngs(input_path, tmp_dir, base_name, dpi=200)
                    _persist_session_pages(saved_paths)
                    tot_pages = len(saved_paths)
                    _emit(0, tot_pages, "Đang khởi chạy HOMR...", 12)

                    def _on_homr_pdf_page(cur: int, tot: int) -> None:
                        pct = 12 + int(((cur - 1) / max(tot, 1)) * 72)
                        _emit(cur, tot, f"Đang đọc trang {cur}/{tot}...", pct)

                    musicxml_path, warnings = _run_homr_images(
                        saved_paths,
                        base_name,
                        out_dir,
                        on_progress=_on_homr_pdf_page,
                    )
                except RuntimeError:
                    if _REMOTE_HOMR_HANDLER is not None:
                        raise
                    from src.omr.homr_runner import HomrRunner

                    _emit(1, 1, "Đang đọc PDF bằng HOMR...", 25)
                    musicxml_path = HomrRunner(output_dir=out_dir).process_pdf(input_path, base_name=base_name)
            else:
                used_engine = "audiveris"
                try:
                    from src.omr.pdf_utils import render_pdf_to_pngs
                    pdf_pngs = render_pdf_to_pngs(input_path, tmp_dir, base_name, dpi=180)
                    _persist_session_pages(pdf_pngs)
                except Exception:
                    pass
                _emit(1, 1, "Đang khởi chạy Audiveris...", 10)

                def _on_aud_pdf_page(cur: int, tot: int) -> None:
                    pct = 12 + int(((cur - 1) / max(tot, 1)) * 72)
                    _emit(cur, tot, f"Đang đọc trang {cur}/{tot}...", pct)

                musicxml_path = AudiverisRunner(output_dir=out_dir).process_image(
                    input_path, on_progress=_on_aud_pdf_page
                )

        # Case 3: Single or multi-page images (processed page-by-page for all engines)
        else:
            raw_images = [f for f in uploaded_files if not f.filename.lower().endswith(".pdf")]
            if not raw_images:
                raise ValueError("No valid sheet music image or PDF files found in upload.")

            total_imgs = len(raw_images)
            _emit(0, total_imgs, f"Đang chuẩn bị {total_imgs} trang ảnh...", 8)
            os.makedirs(session_pages_dir, exist_ok=True)

            if omr_engine == "homr":
                used_engine = "homr"
                saved_paths = []
                for i, f in enumerate(raw_images, start=1):
                    img = Image.open(io.BytesIO(f.content)).convert("RGB")
                    p = os.path.join(tmp_dir, f"{base_name}_p{i}.png")
                    img.save(p, format="PNG")
                    saved_paths.append(p)
                    disp_p = os.path.join(session_pages_dir, f"page_{i - 1}.png")
                    shutil.copy2(p, disp_p)
                    session_page_paths.append(disp_p)

                def _on_homr_img_page(cur: int, tot: int) -> None:
                    pct = 12 + int(((cur - 1) / max(tot, 1)) * 72)
                    _emit(cur, tot, f"Đang đọc trang {cur}/{tot}...", pct)

                musicxml_path, warnings = _run_homr_images(
                    saved_paths,
                    base_name,
                    out_dir,
                    on_progress=_on_homr_img_page,
                )
            else:
                used_engine = "audiveris"
                saved_paths = []
                for i, f in enumerate(raw_images, start=1):
                    orig_img = Image.open(io.BytesIO(f.content)).convert("RGB")
                    disp_p = os.path.join(session_pages_dir, f"page_{i - 1}.png")
                    orig_img.save(disp_p, format="PNG")
                    session_page_paths.append(disp_p)

                    img = preprocess_for_audiveris(orig_img)
                    p = os.path.join(tmp_dir, f"{base_name}_p{i}.png")
                    img.save(p, format="PNG", dpi=(300, 300))
                    saved_paths.append(p)

                def _on_aud_img_page(cur: int, tot: int) -> None:
                    pct = 12 + int(((cur - 1) / max(tot, 1)) * 72)
                    _emit(cur, tot, f"Đang đọc trang {cur}/{tot}...", pct)

                musicxml_path, warnings = AudiverisRunner(output_dir=out_dir).process_images(
                    saved_paths,
                    base_name,
                    on_progress=_on_aud_img_page,
                    return_warnings=True,
                )

    _emit(1, 1, "Đang hậu kiểm...", 86)

    if musicxml_path.lower().endswith((".xml", ".musicxml")):
        try:
            target_xml_out = (
                os.path.join(out_dir, f"{base_name}_fixed.musicxml")
                if used_engine == "musicxml"
                else musicxml_path
            )
            post_report = postprocess_musicxml(
                musicxml_path,
                output_path=target_xml_out,
                fix_lh_guard=fix_lh_octave,
                sync_keys=True,
                filter_outliers=True,
                only_write_if_modified=(used_engine == "musicxml"),
            )
            if post_report["modified"]:
                musicxml_path = post_report["output_path"]
                warnings.extend(post_report["messages"])
        except Exception:
            pass

    _emit(1, 1, "Đang phân tích độ khó...", 88)

    # Parse MusicXML ONCE and reuse across Piano Roll, Analyzer, Sheet Layout, and RAG
    parser = MusicXMLParser()
    parsed_score = parser.parse_score(musicxml_path)
    roll_data = parser.parse_to_roll(
        musicxml_path,
        fix_omr_lh_octave=fix_lh_octave,
        score=parsed_score,
    )

    from src.omr.sheet_layout import build_sheet_layout

    sheet_layout = build_sheet_layout(
        musicxml_path,
        roll_data=roll_data,
        page_image_paths=session_page_paths,
    )

    scorer = DifficultyScorer()
    advisor = PracticeAdvisor()
    metrics = scorer.analyze(musicxml_path, score=parsed_score)
    hardest = advisor.get_hardest_measures(musicxml_path, score=parsed_score)
    plan = advisor.generate_practice_plan(
        musicxml_path,
        metrics,
        score=parsed_score,
        hardest=hardest,
    )
    analysis_payload = {
        "metrics": metrics,
        "hardest_measures": hardest,
        "practice_plan": plan,
    }

    _emit(1, 1, "Đang lập chỉ mục cho Gia sư AI...", 95)

    # Build RAG QA chain (non-fatal if local embeddings/Ollama not yet active)
    qa_chain = None
    rag_ready = False
    rag_error = None
    try:
        global_summary, measure_docs = parser.parse_to_rag_documents(
            musicxml_path,
            score=parsed_score,
            analysis=analysis_payload,
            roll_data=roll_data,
        )
        embedder = _get_embedder()
        vector_store = embedder.embed_documents(measure_docs)
        chatbot = _get_chatbot()
        qa_chain = chatbot.get_qa_chain(
            vector_store,
            score_summary=global_summary,
            measure_docs=measure_docs,
        )
        rag_ready = True
    except Exception as e:
        rag_error = str(e)

    display_label = first_name if len(uploaded_files) == 1 else f"{first_name} (+{len(uploaded_files) - 1})"
    session = ScoreSession(
        session_id=session_id,
        filename=display_label,
        musicxml_path=musicxml_path,
        musicxml_name=os.path.basename(musicxml_path),
        omr_engine=used_engine,
        roll_data=roll_data,
        analysis=analysis_payload,
        qa_chain=qa_chain,
        rag_ready=rag_ready,
        rag_error=rag_error,
        warnings=warnings,
        page_image_paths=session_page_paths,
        pages_dir=session_pages_dir if session_page_paths else None,
        sheet_layout=sheet_layout,
    )
    _store_session(session)
    try:
        get_session_store().save_score_session(session, source_kind="upload")
    except Exception:
        pass
    return session


def _evaluate_practice_sync(
    session: ScoreSession,
    audio_part: UploadedPart,
    target_measure_raw: str,
    target_hand: str = "both",
) -> dict[str, Any]:
    from src.audio.score_follower import (
        ScoreFollower,
        filter_detected_notes_for_hand,
        filter_score_notes_by_hand,
    )

    hand = (target_hand or "both").strip().lower()
    if hand not in ("both", "cover", "rh", "lh"):
        hand = "both"

    roll_data = session.roll_data
    all_score_notes = roll_data.get("notes", [])
    hand_notes = filter_score_notes_by_hand(all_score_notes, hand=hand)
    if not hand_notes:
        raise ValueError("Bản nhạc hiện tại không có nốt nào thuộc phần tay đã chọn.")

    ext = os.path.splitext(audio_part.filename)[1].lower() or ".wav"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_in:
        tmp_in.write(audio_part.content)
        tmp_in_path = tmp_in.name

    tmp_wav_path = None
    try:
        if ext == ".wav":
            analysis_wav_path = tmp_in_path
        else:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
                tmp_wav_path = tmp_out.name
            from pydub import AudioSegment

            audio_seg = AudioSegment.from_file(tmp_in_path)
            audio_seg.export(tmp_wav_path, format="wav")
            analysis_wav_path = tmp_wav_path

        tracker = _get_pitch_tracker()
        detected = tracker.detect_from_file(analysis_wav_path)
    finally:
        if os.path.exists(tmp_in_path):
            os.remove(tmp_in_path)
        if tmp_wav_path and os.path.exists(tmp_wav_path):
            os.remove(tmp_wav_path)

    eval_detected = filter_detected_notes_for_hand(detected, all_score_notes, hand=hand)

    follower = ScoreFollower()
    auto_detected = True
    measure_start = 1
    measure_end = 1
    alignment_similarity = 0.0
    matched = False

    if target_measure_raw and target_measure_raw != "auto":
        try:
            measure_start = int(target_measure_raw)
            measure_end = measure_start
            auto_detected = False
        except ValueError:
            region = follower.find_target_region(eval_detected, roll_data, hand=hand)
            measure_start = int(region["measure_start"])
            measure_end = int(region["measure_end"])
            alignment_similarity = float(region["similarity"])
            matched = bool(region["matched"])
    else:
        region = follower.find_target_region(eval_detected, roll_data, hand=hand)
        measure_start = int(region["measure_start"])
        measure_end = int(region["measure_end"])
        alignment_similarity = float(region["similarity"])
        matched = bool(region["matched"])

    region_notes = [n for n in hand_notes if measure_start <= int(n["measure"]) <= measure_end]
    prev_m_all = [n for n in hand_notes if int(n["measure"]) == measure_start - 1]
    next_m_all = [n for n in hand_notes if int(n["measure"]) == measure_end + 1]

    leading_notes: list[dict] = []
    if prev_m_all:
        prev_end_beat = max(
            float(n["start_beat"]) + float(n.get("duration_beats", 0.25)) for n in prev_m_all
        )
        leading_notes = [n for n in prev_m_all if float(n["start_beat"]) >= prev_end_beat - 1.5]

    trailing_notes: list[dict] = []
    if next_m_all:
        next_start_beat = min(float(n["start_beat"]) for n in next_m_all)
        trailing_notes = [n for n in next_m_all if float(n["start_beat"]) <= next_start_beat + 2.0]

    midi_spelling: dict[int, str] = {}
    for n in all_score_notes:
        m_val = int(n["midi"])
        if m_val not in midi_spelling:
            midi_spelling[m_val] = format_music21_note_display(n.get("note", ""), m_val)

    grade_res = follower.grade_region(
        eval_detected,
        region_notes,
        midi_spelling=midi_spelling,
        leading_notes=leading_notes,
        trailing_notes=trailing_notes,
        accompaniment_mode="harmonic" if hand == "cover" else "strict",
        full_score_notes=all_score_notes,
    )
    seq_acc = float(grade_res["sequence_accuracy"])
    if not auto_detected:
        alignment_similarity = seq_acc
        matched = bool(detected and seq_acc >= 0.35)

    matched_fb = [f for f in grade_res["note_feedback"] if f.get("status") == "correct"]
    measure_start_beat = min(
        [float(n["start_beat"]) for n in region_notes]
        + [float(f["start_beat"]) for f in matched_fb],
        default=0.0,
    )
    region_end_beat = max(
        [float(n["start_beat"]) + float(n.get("duration_beats", 0.25)) for n in region_notes]
        + [float(f["start_beat"]) + float(f.get("duration_beats", 0.25)) for f in matched_fb],
        default=measure_start_beat + 4.0,
    )

    return {
        "target_measure": measure_start,
        "measure_start": measure_start,
        "measure_end": measure_end,
        "target_hand": hand,
        "auto_detected": auto_detected,
        "matched": matched,
        "alignment_similarity": alignment_similarity,
        "sequence_accuracy": seq_acc,
        "measure_start_beat": round(measure_start_beat, 4),
        "region_end_beat": round(region_end_beat, 4),
        "detected_count": len(detected),
        "correct": grade_res["correct_events"],
        "missing": grade_res["missing_events"],
        "extra": grade_res["extra_events"],
        "note_feedback": grade_res["note_feedback"],
        "ghost_notes": grade_res["ghost_notes"],
        "measure_summaries": grade_res["measure_summaries"],
        "events": [
            {
                "midi": int(d["midi"]),
                "note": midi_spelling.get(int(d["midi"]), midi_to_ascii_note(int(d["midi"]))),
                "confidence": round(float(d["confidence"]), 3),
                "start_time": round(float(d["start_time"]), 3),
                "end_time": round(float(d["end_time"]), 3),
            }
            for d in detected
        ],
    }


class ChatRequest(BaseModel):
    session_id: str = ""
    chat_session_id: str = ""
    message: str
    history: list[dict[str, str]] = []


class OpenLibraryRequest(BaseModel):
    previous_session_id: str = ""


class UpdateSessionRequest(BaseModel):
    title: str | None = None
    pinned: bool | None = None


@app.get("/", include_in_schema=False)
async def serve_index():
    index_path = os.path.join(UI_DIR, "index.html")
    return FileResponse(index_path, headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "active_sessions": len(_SESSIONS)}


@app.get("/api/models")
async def list_models():
    return {"models": get_pipeline_models_metadata()}


def _open_library_song_sync(
    song_id: str,
    previous_session_id: str = "",
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> ScoreSession:
    """Load a pre-existing benchmark song (GT .mxl/.musicxml + optional .pdf pages) into a live ScoreSession."""
    from src.library.catalog import get_library_song
    from src.omr.sheet_layout import build_sheet_layout

    def _emit(percent: int, message: str) -> None:
        if progress_cb is not None:
            progress_cb({"type": "progress", "percent": percent, "message": message})

    song = get_library_song(song_id)
    if not song:
        raise FileNotFoundError(f"Không tìm thấy bài '{song_id}' trong Kho bản nhạc.")

    score_path = os.path.join(PROJECT_ROOT, song["score_relpath"])
    if not os.path.isfile(score_path):
        raise FileNotFoundError(f"File bản nhạc không tồn tại trên ổ cứng: {song['score_relpath']}")

    _emit(10, f"Đang chuẩn bị bản nhạc {song['title']}...")

    if previous_session_id:
        old_sess = _SESSIONS.pop(previous_session_id, None)
        _cleanup_session_files(old_sess)

    session_id = uuid.uuid4().hex
    out_dir = os.path.abspath(os.path.join(PROJECT_ROOT, RAW_MUSICXML_DIR))
    os.makedirs(out_dir, exist_ok=True)
    session_pages_dir = os.path.join(out_dir, "_session_pages", session_id)
    session_page_paths: list[str] = []

    pdf_rel = song.get("pdf_relpath")
    if pdf_rel:
        abs_pdf = os.path.join(PROJECT_ROOT, pdf_rel)
        if os.path.isfile(abs_pdf):
            _emit(22, "Đang tách trang tờ nhạc gốc...")
            try:
                from src.omr.pdf_utils import render_pdf_to_pngs

                with tempfile.TemporaryDirectory() as tmp_d:
                    rendered = render_pdf_to_pngs(abs_pdf, tmp_d, song_id, dpi=165)
                    if rendered:
                        os.makedirs(session_pages_dir, exist_ok=True)
                        for idx_p, src_p in enumerate(rendered):
                            dst_p = os.path.join(session_pages_dir, f"page_{idx_p}.png")
                            shutil.copy2(src_p, dst_p)
                            session_page_paths.append(dst_p)
            except Exception:
                pass

    qa_chain = None
    rag_ready = False
    rag_error = None

    _emit(48, "Đang đọc nốt Piano Roll & phân tích độ khó...")
    try:
        from src.parser.mxml_parser import MusicXMLParser
        from src.analyzer.difficulty_scorer import DifficultyScorer
        from src.analyzer.practice_advisor import PracticeAdvisor

        parser = MusicXMLParser()
        parsed_score = parser.parse_score(score_path)
        roll_data = parser.parse_to_roll(score_path, fix_omr_lh_octave=False, score=parsed_score)
        metrics = DifficultyScorer().analyze(score_path, score=parsed_score)
        advisor = PracticeAdvisor()
        hardest = advisor.get_hardest_measures(score_path, score=parsed_score)
        plan = advisor.generate_practice_plan(score_path, metrics, score=parsed_score, hardest=hardest)
        analysis_payload = {
            "metrics": metrics,
            "hardest_measures": hardest,
            "practice_plan": plan,
        }
        _emit(76, "Đang nạp dữ liệu cho Gia sư AI...")
        try:
            global_summary, measure_docs = parser.parse_to_rag_documents(
                score_path,
                score=parsed_score,
                analysis=analysis_payload,
                roll_data=roll_data,
            )
            embedder = _get_embedder()
            vector_store = embedder.embed_documents(measure_docs)
            chatbot = _get_chatbot()
            qa_chain = chatbot.get_qa_chain(
                vector_store,
                score_summary=global_summary,
                measure_docs=measure_docs,
            )
            rag_ready = True
        except Exception as e:
            rag_error = str(e)
    except ImportError as e:
        # Lightweight stdlib XML fallback when music21 is absent in minimal test runners
        rag_error = str(e)
        clip_full = _extract_benchmark_demo_clip(
            mxl_path=score_path,
            max_systems=9999,
            default_bpm=int(song.get("tempo_bpm", 92)),
        )
        roll_data = {
            "notes": clip_full["notes"],
            "tempo_bpm": clip_full["tempo_bpm"],
            "time_signature": clip_full["time_signature"],
            "total_beats": clip_full["total_beats"],
        }
        analysis_payload = {
            "metrics": {
                "overall": song.get("difficulty", 5.0),
                "key": song.get("key", "C major"),
                "time_signature": song.get("time_signature", "4/4"),
                "tempo": song.get("tempo_bpm", 92),
                "total_measures": song.get("total_measures", clip_full["measures"]),
                "key_complexity": 4.0,
                "rhythmic_complexity": 4.5,
                "chord_density": 4.5,
                "hand_span": 5.0,
                "note_density": 4.5,
                "range": 5.0,
            },
            "hardest_measures": [],
            "practice_plan": f"**{song['title']}** ({song.get('lh_style', '')})",
        }

    _emit(94, "Đang đồng bộ khuông nhạc với Piano Roll...")
    sheet_layout = build_sheet_layout(
        score_path,
        roll_data=roll_data,
        page_image_paths=session_page_paths,
    )

    session = ScoreSession(
        session_id=session_id,
        filename=song["title"],
        musicxml_path=score_path,
        musicxml_name=os.path.basename(score_path),
        omr_engine="library",
        roll_data=roll_data,
        analysis=analysis_payload,
        qa_chain=qa_chain,
        rag_ready=rag_ready,
        rag_error=rag_error,
        warnings=[],
        page_image_paths=session_page_paths,
        pages_dir=session_pages_dir if session_page_paths else None,
        sheet_layout=sheet_layout,
    )
    _store_session(session)
    try:
        get_session_store().save_score_session(session, source_kind="library", song_id=song_id)
    except Exception:
        pass
    return session


@app.get("/api/library")
async def list_library_songs():
    from src.library.catalog import load_library_catalog

    songs = await run_in_threadpool(load_library_catalog)
    return {"songs": songs, "total": len(songs)}


@app.post("/api/library/sync")
async def sync_library_endpoint():
    from src.library.catalog import sync_library_catalog

    res = await run_in_threadpool(sync_library_catalog, force_rescan=True)
    _get_library_retriever().invalidate()
    return res


@app.get("/api/library/{song_id}/thumbnail")
async def get_library_song_thumbnail(song_id: str):
    from src.library.catalog import ensure_song_thumbnail, get_library_song

    song = await run_in_threadpool(get_library_song, song_id)
    if not song:
        raise HTTPException(status_code=404, detail="Library song not found.")
    thumb_path = await run_in_threadpool(ensure_song_thumbnail, song)
    return FileResponse(
        thumb_path,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.post("/api/library/{song_id}/open")
async def open_library_song(
    song_id: str,
    request: Request,
    payload: OpenLibraryRequest | None = None,
):
    prev_id = payload.previous_session_id.strip() if payload and payload.previous_session_id else ""
    accept = request.headers.get("accept", "") if request is not None else ""

    if "application/x-ndjson" in accept:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def _push_evt(evt: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(q.put_nowait, evt)

        def _worker() -> None:
            try:
                sess = _open_library_song_sync(song_id, prev_id, progress_cb=_push_evt)
                _push_evt({"type": "result", "data": _serialize_session(sess)})
            except Exception as exc:
                _push_evt({"type": "error", "detail": str(exc)})
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        threading.Thread(target=_worker, daemon=True).start()

        async def _stream_open():
            while True:
                item = await q.get()
                if item is None:
                    break
                yield json.dumps(item, ensure_ascii=False) + "\n"

        return StreamingResponse(
            _stream_open(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        sess = await run_in_threadpool(_open_library_song_sync, song_id, prev_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Không thể mở bài nhạc: {exc}")
    return _serialize_session(sess)


def _extract_benchmark_demo_clip(
    mxl_path: str | None = None,
    max_systems: int = 2,
    default_bpm: int = 80,
) -> dict[str, Any]:
    """Extract the opening systems from the Cause I Love You benchmark GT MXL cleanly in stdlib Python."""
    from src.omr.compare_omr import _load_xml_root, _note_midi

    target_path = mxl_path or os.path.join(
        PROJECT_ROOT, "data", "piano_sheet", "benchmark", "cause_i_love_you", "cause-i-love-you.mxl"
    )
    if not os.path.isfile(target_path):
        raise FileNotFoundError(f"Benchmark GT score not found: {target_path}")

    root = _load_xml_root(target_path)
    parts = root.findall(".//part")
    if not parts:
        raise ValueError(f"No <part> found in {target_path}")

    ref_measures = parts[0].findall("measure")
    systems_seen = 1
    measure_limit = len(ref_measures)
    for idx, m_el in enumerate(ref_measures):
        if idx == 0:
            continue
        pr = m_el.find("print")
        if pr is not None and (pr.attrib.get("new-system") == "yes" or pr.attrib.get("new-page") == "yes"):
            systems_seen += 1
            if systems_seen > max_systems:
                measure_limit = idx
                break

    multi_part = len(parts) >= 2
    parsed_parts = parts[:2] if multi_part else [parts[0]]
    notes: list[dict[str, Any]] = []
    tempo_bpm: int | None = None
    time_sig = "4/4"
    total_beats = 0.0

    for p_idx, part_el in enumerate(parsed_parts):
        divisions = 1
        beats_per_measure = 4.0
        beat_base = 0.0

        for m_idx, m_el in enumerate(part_el.findall("measure")[:measure_limit], start=1):
            raw_num = (m_el.attrib.get("number") or "").strip()
            measure_num = int(raw_num) if raw_num.isdigit() else m_idx

            if tempo_bpm is None:
                for sound_el in m_el.findall(".//sound"):
                    t_attr = sound_el.attrib.get("tempo")
                    if t_attr:
                        try:
                            tempo_bpm = max(20, min(300, int(round(float(t_attr)))))
                            break
                        except ValueError:
                            pass
                if tempo_bpm is None:
                    pm_text = m_el.findtext(".//per-minute")
                    if pm_text:
                        try:
                            tempo_bpm = max(20, min(300, int(round(float(pm_text)))))
                        except ValueError:
                            pass

            cursor = beat_base
            last_start = beat_base

            for child in m_el:
                if child.tag == "attributes":
                    div_txt = child.findtext("divisions")
                    if div_txt:
                        try:
                            divisions = max(1, int(float(div_txt)))
                        except ValueError:
                            pass
                    beats_txt = child.findtext("time/beats")
                    beat_type_txt = child.findtext("time/beat-type")
                    if beats_txt and beat_type_txt:
                        try:
                            b_num = int(beats_txt)
                            b_den = int(beat_type_txt)
                            if b_num > 0 and b_den > 0:
                                time_sig = f"{b_num}/{b_den}"
                                beats_per_measure = b_num * (4.0 / b_den)
                        except ValueError:
                            pass
                elif child.tag == "backup":
                    dur_txt = child.findtext("duration")
                    if dur_txt:
                        cursor -= float(dur_txt) / divisions
                elif child.tag == "forward":
                    dur_txt = child.findtext("duration")
                    if dur_txt:
                        cursor += float(dur_txt) / divisions
                elif child.tag == "note":
                    dur_txt = child.findtext("duration")
                    if not dur_txt:
                        continue
                    dur_beats = float(dur_txt) / divisions
                    if dur_beats <= 0:
                        continue
                    is_chord = child.find("chord") is not None
                    start_beat = last_start if is_chord else cursor
                    if not is_chord:
                        last_start = start_beat
                        cursor += dur_beats

                    if child.find("rest") is not None:
                        continue
                    midi = _note_midi(child)
                    if midi is None:
                        continue

                    staff_txt = child.findtext("staff")
                    hand_idx = p_idx if multi_part else (1 if staff_txt == "2" else 0)
                    notes.append(
                        {
                            "note": midi_to_ascii_note(midi),
                            "midi": midi,
                            "start_beat": round(max(0.0, start_beat), 4),
                            "duration_beats": round(dur_beats, 4),
                            "part_index": hand_idx,
                            "measure": measure_num,
                        }
                    )

            beat_base += beats_per_measure
            if beat_base > total_beats:
                total_beats = beat_base

    notes.sort(key=lambda x: (x["start_beat"], x["part_index"], x["midi"]))
    return {
        "title": "Cause I Love You (GT · 2 dòng đầu)",
        "source": "data/piano_sheet/benchmark/cause_i_love_you/cause-i-love-you.mxl",
        "measures": measure_limit,
        "tempo_bpm": tempo_bpm or default_bpm,
        "time_signature": time_sig,
        "total_beats": round(total_beats, 4),
        "notes": notes,
    }


@app.get("/api/demo/piano-sample")
async def get_demo_piano_sample():
    global _DEMO_CLIP_CACHE
    if _DEMO_CLIP_CACHE is None:
        try:
            _DEMO_CLIP_CACHE = _extract_benchmark_demo_clip()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to load demo excerpt: {exc}")
    return _DEMO_CLIP_CACHE


def _serialize_session(session: ScoreSession) -> dict[str, Any]:
    return {
        "session_id": session.session_id,
        "filename": session.filename,
        "musicxml_name": session.musicxml_name,
        "omr_engine": session.omr_engine,
        "roll_data": session.roll_data,
        "analysis": session.analysis,
        "rag_ready": session.rag_ready,
        "rag_error": session.rag_error,
        "warnings": session.warnings,
        "sheet_layout": session.sheet_layout,
    }


@app.post("/api/score/process")
async def process_score(request: Request):
    fields, files = await parse_multipart_request(request)
    uploaded = files.get("files", [])
    if not uploaded:
        raise HTTPException(status_code=400, detail="No sheet music file uploaded.")

    prev_id = fields.get("previous_session_id", "").strip()
    if prev_id:
        old_sess = _SESSIONS.pop(prev_id, None)
        _cleanup_session_files(old_sess)

    omr_engine = fields.get("omr_engine", "homr").strip().lower()
    if omr_engine not in ("homr", "audiveris"):
        omr_engine = "homr"

    default_fix = "true" if omr_engine == "audiveris" else "false"
    fix_lh_octave = fields.get("fix_lh_octave", default_fix).lower() == "true"

    accept = request.headers.get("accept", "")
    if "application/x-ndjson" in accept:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def _push_event(evt: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(q.put_nowait, evt)

        def _worker() -> None:
            try:
                sess = _process_score_sync(
                    uploaded, omr_engine, fix_lh_octave, progress_cb=_push_event
                )
                _push_event({"type": "result", "data": _serialize_session(sess)})
            except Exception as exc:
                _push_event({"type": "error", "detail": str(exc)})
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        threading.Thread(target=_worker, daemon=True).start()

        async def _stream_events():
            while True:
                item = await q.get()
                if item is None:
                    break
                yield json.dumps(item, ensure_ascii=False) + "\n"

        return StreamingResponse(
            _stream_events(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        session = await run_in_threadpool(_process_score_sync, uploaded, omr_engine, fix_lh_octave)
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))

    return _serialize_session(session)


@app.get("/api/score/{session_id}/musicxml")
async def download_musicxml(session_id: str):
    session = _SESSIONS.get(session_id)
    if not session or not os.path.exists(session.musicxml_path):
        raise HTTPException(status_code=404, detail="Score session or MusicXML file not found.")
    return FileResponse(
        session.musicxml_path,
        media_type="application/xml",
        filename=session.musicxml_name,
    )


@app.get("/api/score/{session_id}/page/{page_index}")
async def get_score_page_image(session_id: str, page_index: int):
    session = _SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Score session not found.")
    if page_index < 0 or page_index >= len(session.page_image_paths):
        raise HTTPException(status_code=404, detail="Requested sheet page image not found.")
    img_path = session.page_image_paths[page_index]
    if not os.path.isfile(img_path):
        raise HTTPException(status_code=404, detail="Sheet page image file missing on disk.")
    return FileResponse(
        img_path,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.delete("/api/score/{session_id}")
async def delete_score_session(session_id: str):
    removed = _SESSIONS.pop(session_id, None)
    _cleanup_session_files(removed)
    return {"cleared": removed is not None, "session_id": session_id}


def _ensure_session_qa_chain(session: ScoreSession) -> Any:
    """Lazily rebuild vector store + hybrid QA chain when a restored session starts chatting."""
    if session.qa_chain is not None:
        return session.qa_chain
    if not session.musicxml_path or not os.path.isfile(session.musicxml_path):
        session.rag_ready = False
        session.rag_error = "Không tìm thấy file MusicXML của phiên đã lưu."
        return None
    try:
        from src.parser.mxml_parser import MusicXMLParser

        parser = MusicXMLParser()
        parsed_score = parser.parse_score(session.musicxml_path)
        global_summary, measure_docs = parser.parse_to_rag_documents(
            session.musicxml_path,
            score=parsed_score,
            analysis=session.analysis,
            roll_data=session.roll_data,
        )
        embedder = _get_embedder()
        vector_store = embedder.embed_documents(measure_docs)
        chatbot = _get_chatbot()
        session.qa_chain = chatbot.get_qa_chain(
            vector_store,
            score_summary=global_summary,
            measure_docs=measure_docs,
        )
        session.rag_ready = True
        session.rag_error = None
        return session.qa_chain
    except Exception as exc:
        session.rag_ready = False
        session.rag_error = str(exc)
        return None


@app.get("/api/sessions")
async def list_saved_sessions():
    sessions = await run_in_threadpool(get_session_store().list_sessions)
    return {"sessions": sessions}


@app.post("/api/sessions/{session_id}/restore")
async def restore_saved_session(session_id: str):
    rec = await run_in_threadpool(get_session_store().get_session, session_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên lịch sử này.")

    if rec.get("source_kind") == "chat":
        return {
            "session_id": rec["session_id"],
            "source_kind": "chat",
            "title": rec["title"],
            "pinned": rec["pinned"],
            "chat_history": rec.get("chat_history") or [],
        }

    # Check if already live in memory so qa_chain & temp state are preserved cleanly
    live = _SESSIONS.get(session_id)
    if live is None:
        live = ScoreSession(
            session_id=rec["session_id"],
            filename=rec["title"],
            musicxml_path=rec["musicxml_path"],
            musicxml_name=rec["musicxml_name"],
            omr_engine=rec["omr_engine"],
            roll_data=rec["roll_data"],
            analysis=rec["analysis"],
            qa_chain=None,
            rag_ready=bool(rec["musicxml_path"] and os.path.isfile(rec["musicxml_path"])),
            rag_error=None,
            warnings=rec.get("warnings") or [],
            page_image_paths=rec.get("page_image_paths") or [],
            # Keep pages_dir=None so closing active view (×) never deletes permanent history assets
            pages_dir=None,
            sheet_layout=rec.get("sheet_layout") or {"has_images": False, "page_count": 0, "measures": []},
        )
        _store_session(live)

    payload = _serialize_session(live)
    payload.update(
        {
            "source_kind": rec["source_kind"],
            "song_id": rec["song_id"],
            "pinned": rec["pinned"],
            "chat_history": rec.get("chat_history") or [],
            "last_practice": rec.get("last_practice") or {},
        }
    )
    return payload


@app.patch("/api/sessions/{session_id}")
async def update_saved_session(session_id: str, payload: UpdateSessionRequest):
    updated = await run_in_threadpool(
        get_session_store().update_session,
        session_id,
        title=payload.title,
        pinned=payload.pinned,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên lịch sử này.")
    if session_id in _SESSIONS and payload.title:
        _SESSIONS[session_id].filename = updated["title"]
    return {"session": updated}


@app.delete("/api/sessions/{session_id}")
async def delete_saved_session(session_id: str):
    removed = _SESSIONS.pop(session_id, None)
    _cleanup_session_files(removed)
    deleted = await run_in_threadpool(get_session_store().delete_session, session_id)
    if not deleted and removed is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy phiên lịch sử này.")
    return {"deleted": True, "session_id": session_id}


@app.post("/api/practice/evaluate")
async def evaluate_practice(request: Request):
    fields, files = await parse_multipart_request(request)
    session_id = fields.get("session_id", "").strip()
    session = _SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Active score session not found. Please upload a score first.")

    audio_list = files.get("audio", [])
    if not audio_list:
        raise HTTPException(status_code=400, detail="No audio recording provided.")

    target_measure = fields.get("target_measure", "auto").strip()
    target_hand = fields.get("target_hand", "both").strip().lower()
    try:
        result = await run_in_threadpool(
            _evaluate_practice_sync,
            session,
            audio_list[0],
            target_measure,
            target_hand,
        )
        try:
            await run_in_threadpool(get_session_store().update_practice_summary, session_id, result)
        except Exception:
            pass
        return result
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Audio evaluation failed: {e}")


def _format_ollama_error(err_msg: str) -> str:
    if "Connection refused" in err_msg or "11434" in err_msg or "ConnectError" in err_msg:
        return "Không kết nối được tới Ollama local (cổng 11434). Hãy bật Ollama và kiểm tra model đang cấu hình."
    return f"Tutor error: {err_msg}"


@app.post("/api/chat")
async def chat_with_tutor(payload: ChatRequest, request: Request):
    from src.library.catalog import load_library_catalog

    question = payload.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    sid = (payload.session_id or "").strip()
    session: ScoreSession | None = None
    if sid:
        session = _SESSIONS.get(sid)
        if not session:
            raise HTTPException(status_code=404, detail="Score session not found. Please upload a score first.")
        if session.qa_chain is None and session.rag_ready:
            await run_in_threadpool(_ensure_session_qa_chain, session)
        if not session.rag_ready or session.qa_chain is None:
            detail = session.rag_error or "RAG tutor is not initialized for this score."
            raise HTTPException(status_code=503, detail=f"RAG unavailable: {detail}")

    persist_chat_sid = sid or (payload.chat_session_id or "").strip() or f"chat_{uuid.uuid4().hex[:12]}"

    def _persist_turn(answer_text: str) -> None:
        if not answer_text:
            return
        try:
            updated_hist = list(payload.history or []) + [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer_text},
            ]
            get_session_store().save_chat_history(
                persist_chat_sid,
                updated_hist,
                fallback_title=question,
            )
        except Exception:
            pass

    def _prepare_library_ctx() -> str:
        try:
            songs = load_library_catalog()
            active_metrics = (session.analysis or {}).get("metrics", {}) if session else None
            # Reuse initialized embedder for Qdrant `song_library_catalog` when available
            emb = _EMBEDDER_SINGLETON
            return _get_library_retriever().retrieve_relevant_songs(
                question,
                songs=songs,
                active_score_info=active_metrics,
                embedder=emb,
                top_k=8,
            )
        except Exception:
            return ""

    library_ctx = await run_in_threadpool(_prepare_library_ctx)
    active_chain = session.qa_chain if session else None
    chatbot = _get_chatbot()
    accept = request.headers.get("accept", "").lower()
    use_sse = "text/event-stream" in accept
    use_ndjson = "application/x-ndjson" in accept

    if use_sse or use_ndjson:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def _push(evt: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(q.put_nowait, evt)

        def _worker() -> None:
            full_parts: list[str] = []
            try:
                for delta in chatbot.stream_answer(
                    question,
                    active_chain,
                    payload.history,
                    library_context=library_ctx,
                ):
                    full_parts.append(delta)
                    _push({"type": "token", "delta": delta})
                final_answer = "".join(full_parts)
                _persist_turn(final_answer)
                _push({"type": "done", "answer": final_answer, "chat_session_id": persist_chat_sid})
            except Exception as exc:
                _push({"type": "error", "detail": _format_ollama_error(str(exc))})
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        threading.Thread(target=_worker, daemon=True).start()

        async def _stream_chat():
            while True:
                item = await q.get()
                if item is None:
                    break
                payload_str = json.dumps(item, ensure_ascii=False)
                if use_sse:
                    yield f"data: {payload_str}\n\n"
                else:
                    yield payload_str + "\n"

        return StreamingResponse(
            _stream_chat(),
            media_type="text/event-stream" if use_sse else "application/x-ndjson",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        answer = await run_in_threadpool(
            chatbot.get_answer,
            question,
            active_chain,
            payload.history,
            library_ctx,
        )
        await run_in_threadpool(_persist_turn, answer)
        return {"answer": answer, "chat_session_id": persist_chat_sid}
    except Exception as e:
        err_msg = str(e)
        if "Connection refused" in err_msg or "11434" in err_msg or "ConnectError" in err_msg:
            raise HTTPException(status_code=503, detail=_format_ollama_error(err_msg))
        raise HTTPException(status_code=500, detail=f"Tutor error: {err_msg}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pianora Studio — Local FastAPI Server & Web Workspace",
    )
    presets_help = ", ".join(f"{k} -> {v}" for k, v in SLM_PRESETS.items())
    parser.add_argument("--slm", "--model", dest="slm", default=os.getenv("PIANO_AI_OLLAMA_MODEL", OLLAMA_MODEL_NAME), help=f"Local Ollama SLM model or alias ({presets_help}). Default: %(default)s")
    parser.add_argument("--embed-device", choices=["cpu", "cuda", "auto"], default=os.getenv("PIANO_AI_EMBEDDING_DEVICE", EMBEDDING_DEVICE), help="Device for RAG embedding model (default: %(default)s)")
    parser.add_argument("--host", default=os.getenv("PIANO_AI_HOST", "127.0.0.1"), help="Server bind host (default: %(default)s)")
    parser.add_argument("--port", type=int, default=int(os.getenv("PIANO_AI_PORT", "8000")), help="Server bind port (default: %(default)s)")
    return parser


def apply_cli_args(args: argparse.Namespace) -> tuple[str, str]:
    """Apply parsed CLI model & device flags to runtime state and environment."""
    global _RUNTIME_SLM_MODEL, _RUNTIME_EMBED_DEVICE, _CHATBOT_SINGLETON, _EMBEDDER_SINGLETON
    resolved_slm = resolve_slm_model(args.slm)
    resolved_embed_device = (args.embed_device or "cpu").strip().lower()

    if resolved_slm != _RUNTIME_SLM_MODEL:
        _CHATBOT_SINGLETON = None
    if resolved_embed_device != _RUNTIME_EMBED_DEVICE:
        _EMBEDDER_SINGLETON = None

    _RUNTIME_SLM_MODEL = resolved_slm
    _RUNTIME_EMBED_DEVICE = resolved_embed_device
    os.environ["PIANO_AI_OLLAMA_MODEL"] = resolved_slm
    os.environ["PIANO_AI_EMBEDDING_DEVICE"] = resolved_embed_device
    return resolved_slm, resolved_embed_device


if __name__ == "__main__":
    import uvicorn

    cli_args = build_arg_parser().parse_args()
    active_slm, active_embed_dev = apply_cli_args(cli_args)
    print(
        f"Pianora Studio | SLM: {active_slm} | Embed device: {active_embed_dev} "
        f"| http://{cli_args.host}:{cli_args.port}"
    )
    uvicorn.run(app, host=cli_args.host, port=cli_args.port, reload=False)
