"""
Built-in Song Library Catalog, Benchmark Scanner, Cover Thumbnailer & Qdrant Song Retriever.

Scans `data/piano_sheet/benchmark/` for ground-truth `.mxl` / `.musicxml` scores (and paired `.pdf`
sheets), automatically extracts key, time signature, tempo, difficulty (1-10), and Left-Hand
accompaniment style, persists `data/piano_sheet/library_catalog.json`, and maintains a dedicated
Qdrant collection (`song_library_catalog`) for AI Tutor song recommendations.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from PIL import Image, ImageDraw

from src.omr.compare_omr import _load_xml_root, _note_midi

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
BENCHMARK_DIR = os.path.join(PROJECT_ROOT, "data", "piano_sheet", "benchmark")
CATALOG_JSON_PATH = os.path.join(PROJECT_ROOT, "data", "piano_sheet", "library_catalog.json")
THUMBNAIL_DIR = os.path.join(PROJECT_ROOT, "data", "piano_sheet", "_library_thumbs")
LIBRARY_QDRANT_COLLECTION = "song_library_catalog"

_GENERATED_XML_SUFFIXES = ("_audiveris", "_homr", "_oemer", "_fixed")

_FIFTHS_MAJOR = {
    -7: ("Cb", 11),
    -6: ("Gb", 6),
    -5: ("Db", 1),
    -4: ("Ab", 8),
    -3: ("Eb", 3),
    -2: ("Bb", 10),
    -1: ("F", 5),
    0: ("C", 0),
    1: ("G", 7),
    2: ("D", 2),
    3: ("A", 9),
    4: ("E", 4),
    5: ("B", 11),
    6: ("F#", 6),
    7: ("C#", 1),
}
_FIFTHS_MINOR = {
    -7: ("Ab", 8),
    -6: ("Eb", 3),
    -5: ("Bb", 10),
    -4: ("F", 5),
    -3: ("C", 0),
    -2: ("G", 7),
    -1: ("D", 2),
    0: ("A", 9),
    1: ("E", 4),
    2: ("B", 11),
    3: ("F#", 6),
    4: ("C#", 1),
    5: ("G#", 8),
    6: ("D#", 3),
    7: ("A#", 10),
}

# Rich display labels & genre/mood tags for the 21 benchmark songs; any newly added folder
# without an entry here still gets 100% automatic title, key, difficulty, and LH-style metadata!
_CURATED_SONG_META: dict[str, dict[str, Any]] = {
    "vet_mua": {
        "title": "Vết Mưa",
        "artist": "Vũ Cát Tường",
        "genre": "V-Pop Ballad",
        "mood": "Trầm lắng, lãng mạn, sâu sắc",
    },
    "mo": {
        "title": "Mơ",
        "artist": "Vũ Cát Tường",
        "genre": "V-Pop Ballad",
        "mood": "Bay bổng, hoài niệm, du dương",
    },
    "cause_i_love_you": {
        "title": "Cause I Love You",
        "artist": "Noo Phước Thịnh",
        "genre": "V-Pop Ballad",
        "mood": "Da diết, cảm xúc, cao trào",
    },
    "chuyen_doi_ta": {
        "title": "Chuyện Đôi Ta",
        "artist": "Emcee L (Da LAB)",
        "genre": "V-Pop Ballad",
        "mood": "Nhẹ nhàng, ngọt ngào, buồn man mác",
    },
    "buong_doi_tay_nhau_ra": {
        "title": "Buông Đôi Tay Nhau Ra",
        "artist": "Sơn Tùng M-TP",
        "genre": "V-Pop Pop/R&B",
        "mood": "Hiện đại, bắt tai, nhịp nhàng",
    },
    "ny_bo_lo": {
        "title": "Người Yêu Bỏ Lỡ",
        "artist": "Ballad Piano Cover",
        "genre": "V-Pop Ballad",
        "mood": "Sâu lắng, trữ tình, dễ cảm",
    },
    "song_gio": {
        "title": "Sóng Gió",
        "artist": "Jack & K-ICM",
        "genre": "V-Pop Ballad",
        "mood": "Kịch tính, giai điệu Á Đông, cao trào",
    },
    "troi_giau_troi_mang_di": {
        "title": "Trời Giấu Trời Mang Đi",
        "artist": "AMEE x ViruSs",
        "genre": "V-Pop Ballad",
        "mood": "Trong trẻo, buồn nhẹ, tình cảm",
    },
    "tuy_am": {
        "title": "Túy Âm",
        "artist": "Xesi x Masew",
        "genre": "V-Pop Indie",
        "mood": "Ma mị, cuốn hút, ngũ cung hiện đại",
    },
    "river_flows_in_you": {
        "title": "River Flows in You",
        "artist": "Yiruma",
        "genre": "New Age",
        "mood": "Tinh tế, chảy trôi, kinh điển cho người tập Piano",
    },
    "golden_hour": {
        "title": "Golden Hour",
        "artist": "JVKE",
        "genre": "US-UK Pop",
        "mood": "Rực rỡ, arpeggio cuốn hút, lãng mạn",
    },
    "love_story": {
        "title": "Love Story",
        "artist": "Taylor Swift",
        "genre": "US-UK Pop",
        "mood": "Tươi sáng, ngọt ngào, dễ thương",
    },
    "blue": {
        "title": "Blue",
        "artist": "yung kai",
        "genre": "US-UK Indie",
        "mood": "Mơ màng, ấm áp, thư giãn",
    },
    "shape_of_you": {
        "title": "Shape of You",
        "artist": "Ed Sheeran",
        "genre": "US-UK Pop",
        "mood": "Sôi động, tiết tấu nảy, hiện đại",
    },
    "despacito": {
        "title": "Despacito",
        "artist": "Luis Fonsi",
        "genre": "US-UK Pop",
        "mood": "Latin sôi động, cuốn hút, tiết tấu mạnh",
    },
    "merry_christmas_mr_lawrence": {
        "title": "Merry Christmas, Mr. Lawrence",
        "artist": "Ryuichi Sakamoto",
        "genre": "Nhạc phim / OST",
        "mood": "Hoài niệm, tinh tế, giàu chiều sâu",
    },
    "interstellar": {
        "title": "Interstellar (Cornfield Chase)",
        "artist": "Hans Zimmer",
        "genre": "Nhạc phim / OST",
        "mood": "Hùng vĩ, arpeggio lặp dồn dập, vũ trụ",
    },
    "pirates_of_the_carribean": {
        "title": "He's a Pirate (Pirates of the Caribbean)",
        "artist": "Klaus Badelt & Hans Zimmer",
        "genre": "Nhạc phim / OST",
        "mood": "Mạnh mẽ, dồn dập, hào hùng",
    },
    "detective_conan": {
        "title": "Detective Conan Main Theme",
        "artist": "Katsuo Ohno",
        "genre": "Nhạc phim / OST",
        "mood": "Kịch tính, nhanh, tiết tấu jazz-rock",
    },
    "carol_of_the_bells": {
        "title": "Carol of the Bells",
        "artist": "Mykola Leontovych",
        "genre": "New Age",
        "mood": "Rộn ràng, ostinato lặp nhanh, Giáng sinh",
    },
    "icarus": {
        "title": "Icarus",
        "artist": "Tony Ann",
        "genre": "New Age",
        "mood": "Đương đại, rải hợp âm điêu luyện, kịch tính",
    },
}


def _safe_relpath(path: str) -> str:
    try:
        return os.path.relpath(path, PROJECT_ROOT).replace("\\", "/")
    except ValueError:
        return os.path.abspath(path).replace("\\", "/")


def _humanize_slug(slug: str) -> str:
    cleaned = re.sub(r"[_-]+", " ", slug).strip()
    return " ".join(w.capitalize() for w in cleaned.split()) or slug


_PLACEHOLDER_TITLE_RE = re.compile(
    r"^(?:untitled(?:\s+score)?(?:\s*\(\d+\)|\s+\d+)?|bản\s+nhạc\s+không\s+tên|music21\s+fragment|score|title|song\s+title)$",
    re.IGNORECASE,
)
_PLACEHOLDER_CREATOR_RE = re.compile(
    r"^(?:composer\s*/\s*arranger|composer|arranger|tác\s+giả\s*/\s*người\s+biên\s+soạn|nhạc\s+sĩ\s*/\s*người\s+chuyển\s+soạn|music21|unknown|lyricist|subtitle|none|n\s*/\s*a)$",
    re.IGNORECASE,
)


def sanitize_score_title(raw_title: str | None) -> str:
    """Return a clean score title or empty string if the XML metadata is a default placeholder."""
    cleaned = " ".join((raw_title or "").split()).strip()
    if not cleaned or _PLACEHOLDER_TITLE_RE.match(cleaned):
        return ""
    return cleaned


def sanitize_score_composer(raw_composer: str | None) -> str:
    """Return a clean composer/arranger label or empty string if it is a default placeholder."""
    cleaned = " ".join((raw_composer or "").split()).strip()
    if not cleaned or _PLACEHOLDER_CREATOR_RE.match(cleaned):
        return ""
    return cleaned


def _find_benchmark_folder_files(folder_path: str) -> tuple[str | None, str | None]:
    """Return (ground_truth_score_path, pdf_path_or_none) inside a benchmark song folder."""
    if not os.path.isdir(folder_path):
        return None, None

    entries = sorted(os.listdir(folder_path))
    score_candidates: list[str] = []
    pdf_path: str | None = None

    for fname in entries:
        full = os.path.join(folder_path, fname)
        if not os.path.isfile(full):
            continue
        low = fname.lower()
        stem, ext = os.path.splitext(low)
        if ext == ".pdf" and pdf_path is None:
            pdf_path = full
        elif ext in (".mxl", ".musicxml", ".xml"):
            if any(stem.endswith(sfx) for sfx in _GENERATED_XML_SUFFIXES):
                continue
            score_candidates.append(full)

    if not score_candidates:
        return None, pdf_path

    # Prefer .mxl first, then .musicxml / .xml
    score_candidates.sort(key=lambda p: (0 if p.lower().endswith(".mxl") else 1, len(os.path.basename(p))))
    return score_candidates[0], pdf_path


def analyze_score_xml_fast(score_path: str, song_id: str) -> dict[str, Any]:
    """
    Pure-XML fast musical feature & Left-Hand accompaniment style extractor.
    Computes key, time signature, BPM, measure count, note count, difficulty (1-10),
    and accompaniment style without slow music21 startup overhead.
    """
    root = _load_xml_root(score_path)
    xml_title = (
        sanitize_score_title(root.findtext(".//work/work-title"))
        or sanitize_score_title(root.findtext(".//movement-title"))
    )
    if not xml_title:
        for credit_el in root.findall(".//credit"):
            if (credit_el.attrib.get("credit-type") or "").strip().lower() == "title":
                credit_txt = " ".join((w.text or "") for w in credit_el.findall(".//credit-words"))
                xml_title = sanitize_score_title(credit_txt)
                if xml_title:
                    break
    xml_composer = ""
    for creator in root.findall(".//identification/creator"):
        if (creator.attrib.get("type") or "composer").lower() in ("composer", "lyricist", "arranger", ""):
            candidate = sanitize_score_composer(creator.text)
            if candidate:
                xml_composer = candidate
                break

    parts = root.findall(".//part")
    multi_part = len(parts) >= 2
    parsed_parts = parts[:2] if multi_part else parts[:1]

    fifths = 0
    seen_fifths = False
    mode_hint = ""
    time_sig = "4/4"
    beats_per_measure = 4.0
    tempo_bpm: int | None = None
    total_measures = 0

    rh_notes: list[tuple[float, float, int, int]] = []  # (start_beat, dur, midi, measure)
    lh_notes: list[tuple[float, float, int, int]] = []

    for p_idx, part_el in enumerate(parsed_parts):
        divisions = 1
        b_per_m = 4.0
        beat_base = 0.0
        measures = part_el.findall("measure")
        if p_idx == 0:
            total_measures = len(measures)

        for m_idx, m_el in enumerate(measures, start=1):
            if tempo_bpm is None:
                for sound_el in m_el.findall(".//sound"):
                    t_attr = sound_el.attrib.get("tempo")
                    if t_attr:
                        try:
                            tempo_bpm = max(30, min(260, int(round(float(t_attr)))))
                            break
                        except ValueError:
                            pass
                if tempo_bpm is None:
                    pm_txt = m_el.findtext(".//per-minute")
                    if pm_txt:
                        try:
                            tempo_bpm = max(30, min(260, int(round(float(pm_txt)))))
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
                    if not seen_fifths:
                        f_txt = child.findtext("key/fifths")
                        if f_txt is not None:
                            try:
                                fifths = max(-7, min(7, int(f_txt)))
                                seen_fifths = True
                                mode_hint = (child.findtext("key/mode") or "").strip().lower()
                            except ValueError:
                                pass
                    b_txt = child.findtext("time/beats")
                    bt_txt = child.findtext("time/beat-type")
                    if b_txt and bt_txt:
                        try:
                            bn, bd = int(b_txt), int(bt_txt)
                            if bn > 0 and bd > 0:
                                b_per_m = bn * (4.0 / bd)
                                if p_idx == 0 and m_idx <= 2:
                                    time_sig = f"{bn}/{bd}"
                                    beats_per_measure = b_per_m
                        except ValueError:
                            pass
                elif child.tag == "backup":
                    dt = child.findtext("duration")
                    if dt:
                        cursor -= float(dt) / divisions
                elif child.tag == "forward":
                    dt = child.findtext("duration")
                    if dt:
                        cursor += float(dt) / divisions
                elif child.tag == "note":
                    dt = child.findtext("duration")
                    dur_b = (float(dt) / divisions) if dt else 0.5
                    if dur_b <= 0:
                        continue
                    is_chord = child.find("chord") is not None
                    sb = last_start if is_chord else cursor
                    if not is_chord:
                        last_start = sb
                        cursor += dur_b
                    if child.find("rest") is not None:
                        continue
                    midi = _note_midi(child)
                    if midi is None:
                        continue
                    staff_txt = child.findtext("staff")
                    is_lh = (p_idx == 1) if multi_part else (staff_txt == "2")
                    rec = (round(max(0.0, sb), 3), round(dur_b, 3), int(midi), m_idx)
                    if is_lh:
                        lh_notes.append(rec)
                    else:
                        rh_notes.append(rec)
            beat_base += b_per_m

    all_notes = rh_notes + lh_notes
    note_count = len(all_notes)
    eff_bpm = tempo_bpm or 92

    # Infer Major vs Relative Minor from bass root & final cadence
    maj_name, maj_pc = _FIFTHS_MAJOR.get(fifths, ("C", 0))
    min_name, min_pc = _FIFTHS_MINOR.get(fifths, ("A", 9))
    if mode_hint == "minor":
        key_label = f"{min_name} minor"
    elif mode_hint == "major":
        key_label = f"{maj_name} major"
    else:
        bass_pool = lh_notes if lh_notes else all_notes
        maj_score = 0
        min_score = 0
        for sb, dur, midi, m_idx in bass_pool:
            pc = midi % 12
            w = 3 if m_idx in (1, 2, total_measures, max(1, total_measures - 1)) else 1
            if pc == maj_pc:
                maj_score += w
            elif pc == min_pc:
                min_score += w
        key_label = f"{min_name} minor" if min_score > maj_score * 1.15 else f"{maj_name} major"

    # Group onsets to measure chord density, rhythm density, and LH accompaniment pattern
    def _group_onsets(n_list: list[tuple[float, float, int, int]]) -> list[list[int]]:
        by_t: dict[int, list[int]] = {}
        for sb, _, midi, _ in n_list:
            bucket = int(round(sb * 12))
            by_t.setdefault(bucket, []).append(midi)
        return [ sorted(v) for _, v in sorted(by_t.items()) ]

    rh_groups = _group_onsets(rh_notes)
    lh_groups = _group_onsets(lh_notes)

    lh_chord_ratio = (
        sum(1 for g in lh_groups if len(g) >= 2) / max(len(lh_groups), 1)
    )
    rh_chord_ratio = (
        sum(1 for g in rh_groups if len(g) >= 2) / max(len(rh_groups), 1)
    )

    lh_by_m: dict[int, list[int]] = {}
    for _, _, midi, m_idx in lh_notes:
        lh_by_m.setdefault(m_idx, []).append(midi)
    avg_lh_span = (
        sum((max(v) - min(v)) for v in lh_by_m.values() if len(v) >= 2)
        / max(sum(1 for v in lh_by_m.values() if len(v) >= 2), 1)
    )

    total_beats = max(total_measures * beats_per_measure, 4.0)
    notes_per_sec = (note_count / total_beats) * (eff_bpm / 60.0)
    fast_subdiv_ratio = (
        sum(1 for _, dur, _, _ in all_notes if dur <= 0.26) / max(note_count, 1)
    )

    # Calibrated 1.0 - 10.0 difficulty score matching DifficultyScorer scale
    key_diff = min(10.0, 1.5 + abs(fifths) * 1.1)
    density_diff = min(10.0, notes_per_sec * 1.45)
    chord_diff = min(10.0, (rh_chord_ratio * 0.6 + lh_chord_ratio * 0.4) * 13.5 + 1.5)
    span_diff = min(10.0, max(1.5, avg_lh_span / 1.9))
    rhythm_diff = min(10.0, 2.2 + fast_subdiv_ratio * 14.0 + (1.2 if time_sig not in ("4/4", "2/4") else 0.0))
    overall = round(
        max(
            1.2,
            min(
                9.8,
                0.28 * density_diff
                + 0.24 * rhythm_diff
                + 0.18 * span_diff
                + 0.16 * chord_diff
                + 0.14 * key_diff,
            ),
        ),
        1,
    )
    level = "Cơ bản" if overall <= 4.7 else ("Trung bình" if overall <= 6.7 else "Nâng cao")

    # Classify Left-Hand Accompaniment Style for Market filters & AI Tutor matching
    if notes_per_sec >= 5.0 or (eff_bpm >= 125 and fast_subdiv_ratio >= 0.20):
        lh_style = "Tiết tấu nhanh & dồn dập (Driving / Virtuosic)"
        lh_style_short = "Tiết tấu nhanh"
    elif time_sig in ("3/4", "6/8", "9/8", "12/8"):
        lh_style = "Rải nhịp 3/4 – 6/8 du dương (Flowing Triple/Compound)"
        lh_style_short = "Rải 3/4 · 6/8"
    elif lh_chord_ratio >= 0.30:
        lh_style = "Đập hợp âm khối & nhịp Pop (Block Chords / Pop Groove)"
        lh_style_short = "Hợp âm nhịp Pop"
    elif avg_lh_span >= 9.5 or len(lh_notes) >= total_measures * 3.2:
        lh_style = "Rải hợp âm Arpeggio trải rộng (Ballad Arpeggio)"
        lh_style_short = "Rải Arpeggio"
    else:
        lh_style = "Đệm Bass & hợp âm nhẹ nhàng (Gentle Accompaniment)"
        lh_style_short = "Đệm nhẹ nhàng"

    curated = _CURATED_SONG_META.get(song_id, {})

    return {
        "song_id": song_id,
        "title": curated.get("title") or xml_title or _humanize_slug(song_id),
        "artist": curated.get("artist") or xml_composer or "Piano Arrangement",
        "genre": curated.get("genre") or "Piano Solo",
        "mood": curated.get("mood") or "Giai điệu piano truyền cảm, phù hợp luyện tập",
        "key": key_label,
        "time_signature": time_sig,
        "tempo_bpm": eff_bpm,
        "total_measures": total_measures,
        "note_count": note_count,
        "difficulty": overall,
        "level": level,
        "lh_style": lh_style,
        "lh_style_short": lh_style_short,
    }


def sync_library_catalog(
    benchmark_dir: str = BENCHMARK_DIR,
    catalog_path: str = CATALOG_JSON_PATH,
    force_rescan: bool = False,
) -> dict[str, Any]:
    """
    Scan `benchmark_dir` subdirectories, reuse cached entries in `catalog_path` when unchanged,
    analyze any newly added folders, and persist the sorted catalog JSON.
    """
    existing_by_id: dict[str, dict[str, Any]] = {}
    if not force_rescan and os.path.isfile(catalog_path):
        try:
            with open(catalog_path, encoding="utf-8") as fh:
                raw = json.load(fh)
            for item in raw.get("songs", []):
                if item.get("song_id"):
                    existing_by_id[str(item["song_id"])] = item
        except Exception:
            existing_by_id = {}

    if not os.path.isdir(benchmark_dir):
        return {"songs": [], "added": 0, "total": 0}

    songs: list[dict[str, Any]] = []
    added_count = 0

    for folder_name in sorted(os.listdir(benchmark_dir)):
        folder_path = os.path.join(benchmark_dir, folder_name)
        if not os.path.isdir(folder_path) or folder_name.startswith("."):
            continue

        score_path, pdf_path = _find_benchmark_folder_files(folder_path)
        if not score_path:
            continue

        score_mtime = round(os.path.getmtime(score_path), 2)
        rel_score = _safe_relpath(score_path)
        rel_pdf = _safe_relpath(pdf_path) if pdf_path else None

        cached = existing_by_id.get(folder_name)
        if (
            cached
            and cached.get("score_relpath") == rel_score
            and cached.get("score_mtime") == score_mtime
            and sanitize_score_title(cached.get("title"))
            and sanitize_score_composer(cached.get("artist"))
        ):
            cached["pdf_relpath"] = rel_pdf
            cached["has_pdf"] = bool(rel_pdf)
            songs.append(cached)
            continue

        try:
            meta = analyze_score_xml_fast(score_path, song_id=folder_name)
        except Exception:
            continue

        meta["score_relpath"] = rel_score
        meta["pdf_relpath"] = rel_pdf
        meta["has_pdf"] = bool(rel_pdf)
        meta["score_mtime"] = score_mtime
        songs.append(meta)
        if folder_name not in existing_by_id:
            added_count += 1

    songs.sort(key=lambda s: (s.get("difficulty", 5.0), s.get("title", "")))
    payload = {
        "version": 1,
        "total": len(songs),
        "songs": songs,
    }
    os.makedirs(os.path.dirname(os.path.abspath(catalog_path)), exist_ok=True)
    with open(catalog_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)

    return {
        "songs": songs,
        "added": added_count,
        "total": len(songs),
    }


def load_library_catalog(
    benchmark_dir: str = BENCHMARK_DIR,
    catalog_path: str = CATALOG_JSON_PATH,
) -> list[dict[str, Any]]:
    """Load cached catalog JSON immediately, or run initial scan if catalog does not exist yet."""
    if os.path.isfile(catalog_path):
        try:
            with open(catalog_path, encoding="utf-8") as fh:
                data = json.load(fh)
            songs = data.get("songs")
            if isinstance(songs, list) and songs:
                has_stale = any(
                    not sanitize_score_title(s.get("title"))
                    or not sanitize_score_composer(s.get("artist"))
                    for s in songs
                )
                if not has_stale or not os.path.isdir(benchmark_dir):
                    return songs
        except Exception:
            pass
    res = sync_library_catalog(benchmark_dir=benchmark_dir, catalog_path=catalog_path, force_rescan=False)
    return res["songs"]


def get_library_song(
    song_id: str,
    benchmark_dir: str = BENCHMARK_DIR,
    catalog_path: str = CATALOG_JSON_PATH,
) -> dict[str, Any] | None:
    for item in load_library_catalog(benchmark_dir=benchmark_dir, catalog_path=catalog_path):
        if item.get("song_id") == song_id:
            return item
    return None


def _draw_placeholder_sheet_thumbnail(dst_path: str) -> str:
    """Clean minimalist staff-paper thumbnail fallback when PDF rasterizer is unavailable."""
    w, h = 420, 540
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([18, 18, w - 19, h - 19], outline=(232, 232, 238), width=1)
    # Header title placeholder bars
    draw.rounded_rectangle([120, 44, 300, 56], radius=4, fill=(39, 39, 42))
    draw.rounded_rectangle([165, 66, 255, 73], radius=3, fill=(161, 161, 170))

    for sys_idx in range(4):
        base_y = 112 + sys_idx * 102
        for s_off in (0, 36):
            for line_i in range(5):
                y = base_y + s_off + line_i * 5
                draw.line([(40, y), (w - 40, y)], fill=(190, 190, 198), width=1)
        draw.line([(40, base_y), (40, base_y + 56)], fill=(120, 120, 130), width=2)
        draw.line([(w - 40, base_y), (w - 40, base_y + 56)], fill=(150, 150, 160), width=1)
        draw.line([(w // 2, base_y), (w // 2, base_y + 56)], fill=(180, 180, 190), width=1)
        # Decorative noteheads
        for nx, ny in ((78, 14), (110, 9), (146, 19), (182, 12), (242, 16), (282, 8), (324, 14), (354, 21)):
            draw.ellipse([nx - 4, base_y + ny - 3, nx + 4, base_y + ny + 3], fill=(63, 63, 70))

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    img.save(dst_path, format="PNG")
    return dst_path


_GENERATED_PNG_MARKERS = (
    "oemer",
    "teaser",
    "audiveris",
    "homr",
    "debug",
    "mask",
    "binar",
    "preprocess",
    "enhanced",
)


def _is_clean_page1_png(filename: str) -> bool:
    """Return True only for raw page-1 PNG renders, excluding OMR/post-processed artifacts."""
    low = filename.lower()
    if not low.endswith(".png"):
        return False
    stem = os.path.splitext(low)[0]
    if any(marker in stem for marker in _GENERATED_PNG_MARKERS):
        return False
    return bool(re.search(r"(?:^|[_-])(p0*1|page[_-]?0*1|page[_-]?0)$", stem))


def ensure_song_thumbnail(
    song: dict[str, Any],
    thumb_dir: str = THUMBNAIL_DIR,
) -> str:
    """
    Return path to a cached PNG cover thumbnail for `song` (rendered from page 1 of its PDF,
    falling back to clean raw page-1 PNGs in its folder, or a clean staff-paper fallback).
    """
    song_id = str(song["song_id"])
    os.makedirs(thumb_dir, exist_ok=True)
    dst_thumb = os.path.join(thumb_dir, f"{song_id}.png")

    pdf_rel = song.get("pdf_relpath")
    abs_pdf = os.path.join(PROJECT_ROOT, pdf_rel) if pdf_rel else ""
    has_pdf_file = bool(abs_pdf and os.path.isfile(abs_pdf))

    if os.path.isfile(dst_thumb) and os.path.getsize(dst_thumb) > 200:
        if not has_pdf_file or os.path.getmtime(dst_thumb) >= os.path.getmtime(abs_pdf):
            return dst_thumb

    if has_pdf_file:
        try:
            from src.omr.pdf_utils import render_pdf_to_pngs
            import tempfile

            with tempfile.TemporaryDirectory() as tmp_d:
                rendered = render_pdf_to_pngs(abs_pdf, tmp_d, song_id, dpi=105, max_pages=1)
                if rendered and os.path.isfile(rendered[0]):
                    with Image.open(rendered[0]) as im:
                        rgb = im.convert("RGB")
                        rgb.save(dst_thumb, format="PNG")
                    return dst_thumb
        except Exception:
            pass

    fallback_folder = ""
    if has_pdf_file:
        fallback_folder = os.path.dirname(abs_pdf)
    elif song.get("score_relpath"):
        fallback_folder = os.path.dirname(os.path.join(PROJECT_ROOT, str(song["score_relpath"])))

    if fallback_folder and os.path.isdir(fallback_folder):
        for fname in sorted(os.listdir(fallback_folder)):
            if _is_clean_page1_png(fname):
                src_png = os.path.join(fallback_folder, fname)
                with Image.open(src_png) as im:
                    rgb = im.convert("RGB")
                    rgb.thumbnail((900, 1280))
                    rgb.save(dst_thumb, format="PNG")
                return dst_thumb

    return _draw_placeholder_sheet_thumbnail(dst_thumb)


def format_song_catalog_document(song: dict[str, Any]) -> str:
    """Format a single library song into a rich semantic passage for Qdrant & LLM prompts."""
    return (
        f"[ID: {song['song_id']}] {song['title']} — {song.get('artist', '')} | "
        f"Thể loại: {song.get('genre', '')} | Độ khó: {song.get('difficulty', '?')}/10 ({song.get('level', '')}) | "
        f"Giọng: {song.get('key', '')} | Nhịp: {song.get('time_signature', '4/4')} | Tempo: {song.get('tempo_bpm', 90)} BPM | "
        f"Kiểu đánh tay trái: {song.get('lh_style', '')} | Cảm xúc: {song.get('mood', '')}"
    )


class LibraryCatalogRetriever:
    """
    Dedicated Retriever for the Built-in Song Library (`song_library_catalog` Qdrant collection).
    Combines semantic Qdrant search (when embedder is initialized) with musical-feature similarity
    scoring (matching Left-Hand style, genre, meter, and difficulty).
    """

    def __init__(self):
        self._vector_store: Any = None
        self._indexed_signature: tuple[str, ...] = ()

    def invalidate(self) -> None:
        self._vector_store = None
        self._indexed_signature = ()

    def _ensure_qdrant_index(self, songs: list[dict[str, Any]], embedder: Any | None) -> Any | None:
        if embedder is None or not songs:
            return None
        sig = tuple(sorted(f"{s['song_id']}:{s.get('score_mtime', 0)}" for s in songs))
        if self._vector_store is not None and self._indexed_signature == sig:
            return self._vector_store
        try:
            docs = [
                {
                    "text": format_song_catalog_document(s),
                    "metadata": {
                        "song_id": s["song_id"],
                        "title": s["title"],
                        "genre": s.get("genre", ""),
                        "level": s.get("level", ""),
                        "lh_style_short": s.get("lh_style_short", ""),
                    },
                }
                for s in songs
            ]
            self._vector_store = embedder.embed_documents(
                docs,
                collection_name=LIBRARY_QDRANT_COLLECTION,
            )
            self._indexed_signature = sig
            return self._vector_store
        except Exception:
            return None

    def retrieve_relevant_songs(
        self,
        query: str,
        songs: list[dict[str, Any]],
        active_score_info: dict[str, Any] | None = None,
        embedder: Any | None = None,
        top_k: int = 8,
    ) -> str:
        if not songs:
            return "No songs currently registered in the Pianora Library."

        q_low = (query or "").lower()

        # Detect if the user explicitly mentions a song in the library (e.g. "giống bài Vết mưa")
        anchor_song: dict[str, Any] | None = None
        for s in songs:
            t_low = str(s.get("title", "")).lower()
            sid_space = str(s.get("song_id", "")).replace("_", " ").lower()
            if (t_low and t_low in q_low) or (len(sid_space) >= 4 and sid_space in q_low):
                anchor_song = s
                break

        scores_by_id: dict[str, float] = {s["song_id"]: 0.0 for s in songs}

        # 1. Dedicated Qdrant `song_library_catalog` vector search
        vs = self._ensure_qdrant_index(songs, embedder)
        if vs is not None and query.strip():
            try:
                hits = vs.similarity_search(query, k=min(len(songs), max(top_k, 8)))
                for rank, doc in enumerate(hits):
                    sid = (getattr(doc, "metadata", None) or {}).get("song_id")
                    if sid in scores_by_id:
                        scores_by_id[sid] += max(0.5, 4.0 - rank * 0.42)
            except Exception:
                pass

        # 2. Musical feature similarity (against mentioned anchor song or currently open score)
        ref_genre = anchor_song.get("genre") if anchor_song else None
        ref_lh = anchor_song.get("lh_style_short") if anchor_song else None
        ref_time = (
            anchor_song.get("time_signature")
            if anchor_song
            else (active_score_info or {}).get("time_signature")
        )
        ref_diff = (
            float(anchor_song.get("difficulty", 5.0))
            if anchor_song
            else float((active_score_info or {}).get("overall", 5.0) or 5.0)
        )

        # Keyword boosts for common Vietnamese/English style & level queries
        wants_easy = any(k in q_low for k in ("dễ", "mới tập", "cơ bản", "nhập môn", "beginner", "easy"))
        wants_hard = any(k in q_low for k in ("khó", "nâng cao", "nhanh", "kịch tính", "advanced", "hard"))
        wants_ballad = any(k in q_low for k in ("buồn", "ballad", "nhẹ", "tình cảm", "rải", "arpeggio", "êm"))
        wants_vpop = any(k in q_low for k in ("nhạc việt", "v-pop", "vpop", "việt nam"))
        wants_ost = any(k in q_low for k in ("nhạc phim", "anime", "ost"))

        for s in songs:
            sid = s["song_id"]
            if anchor_song and sid == anchor_song["song_id"]:
                scores_by_id[sid] += 3.5  # Include the anchor itself for accurate reference context
                continue
            if ref_lh and s.get("lh_style_short") == ref_lh:
                scores_by_id[sid] += 2.6
            if ref_genre and s.get("genre") == ref_genre:
                scores_by_id[sid] += 1.8
            if ref_time and s.get("time_signature") == ref_time:
                scores_by_id[sid] += 0.9
            diff_gap = abs(float(s.get("difficulty", 5.0)) - ref_diff)
            scores_by_id[sid] += max(0.0, 1.5 - 0.35 * diff_gap)

            if wants_easy and s.get("level") == "Cơ bản":
                scores_by_id[sid] += 2.5
            if wants_hard and s.get("level") == "Nâng cao":
                scores_by_id[sid] += 2.5
            if wants_ballad and ("Ballad" in s.get("genre", "") or "Arpeggio" in s.get("lh_style", "")):
                scores_by_id[sid] += 2.0
            if wants_vpop and "V-Pop" in s.get("genre", ""):
                scores_by_id[sid] += 2.2
            if wants_ost and "OST" in s.get("genre", ""):
                scores_by_id[sid] += 2.2

        ranked = [
            s for s in sorted(songs, key=lambda s: (-scores_by_id.get(s["song_id"], 0.0), s.get("difficulty", 5.0)))
            if not (anchor_song and s["song_id"] == anchor_song["song_id"])
        ]
        selected = ranked[: max(1, top_k - (1 if anchor_song else 0))]
        lines: list[str] = []
        if anchor_song:
            lines.append(f"[Bài người dùng nhắc tới] {format_song_catalog_document(anchor_song)}")
        lines.extend(format_song_catalog_document(s) for s in selected)
        return "\n".join(lines)
