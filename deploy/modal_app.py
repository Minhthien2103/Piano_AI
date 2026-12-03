"""
Modal Serverless Deployment for Pianora Studio (True Scale-to-Zero: $0 when idle).

Architecture optimized for Modal's $30/month free Starter credits:
- `web_app` (CPU container, min_containers=0): Serves UI, Kho ban nhac (Song Library),
  SQLite + Volume history persistence, Piano Roll, MusicXML parsing, e5 embeddings,
  and ONNX `basic-pitch` acoustic grading (~$0.03-$0.05/hr only while open).
- `HomrGpuWorker` (NVIDIA T4 16GB, min_containers=0, scaledown_window=30s):
  Wakes ONLY when processing uploaded PDF/sheet images with HOMR (~$0.01/score).
- `OllamaTutorWorker` (NVIDIA T4 16GB, min_containers=0, scaledown_window=90s):
  Wakes ONLY when sending AI Tutor chat messages, caching weights in `modal.Volume`.

Deploy:
    pip install modal
    modal setup
    modal deploy deploy/modal_app.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from typing import Any, Callable

import modal

APP_NAME = os.getenv("PIANORA_MODAL_APP_NAME", "pianora-studio")
OMR_GPU = os.getenv("PIANORA_MODAL_OMR_GPU", "T4")
LLM_GPU = os.getenv("PIANORA_MODAL_LLM_GPU", "T4")
DEFAULT_OLLAMA_MODEL = os.getenv("PIANO_AI_OLLAMA_MODEL", "qwen2.5:7b")

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("pianora-data", create_if_missing=True)

PROJECT_ROOT_LOCAL = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REMOTE_APP_ROOT = "/root/app"
VOL_MOUNT = "/vol"

_IGNORE_PATTERNS = [
    ".git/**",
    "**/__pycache__/**",
    "**/*.pyc",
    "data/audio/**",
    "data/piano_sheet/image/**",
    "data/piano_sheet/raw_musicxml/**",
    "data/piano_sheet/sessions/**",
    "data/sessions/**",
    ".venv/**",
    "venv/**",
]

web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1", "poppler-utils", "libgl1")
    .pip_install(
        "fastapi>=0.111.0",
        "uvicorn[standard]>=0.30.0",
        "python-multipart>=0.0.9",
        "music21==9.1.0",
        "qdrant-client==1.9.0",
        "langchain==0.2.6",
        "langchain-community==0.2.6",
        "sentence-transformers==3.0.1",
        "Pillow>=10.0.0",
        "pypdfium2>=4.30.0",
        "pdf2image>=1.17.0",
        "opencv-python-headless<5.0.0",
        "basic-pitch>=0.3.0",
        "onnxruntime>=1.17.0",
        "librosa==0.10.2",
        "soundfile>=0.12.1",
        "pydub>=0.25.1",
        "numpy<2.0.0",
        "scipy==1.13.1",
    )
    .env(
        {
            "USE_TF": "0",
            "HF_HOME": f"{VOL_MOUNT}/hf_cache",
            "TORCH_HOME": f"{VOL_MOUNT}/torch_cache",
            "PIANO_AI_DATA_DIR": f"{VOL_MOUNT}/pianora_data",
            "PIANO_AI_EMBEDDING_DEVICE": "cpu",
            "PYTHONPATH": REMOTE_APP_ROOT,
        }
    )
    .add_local_dir(PROJECT_ROOT_LOCAL, remote_path=REMOTE_APP_ROOT, ignore=_IGNORE_PATTERNS)
)

homr_gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install("homr[cuda]")
    .run_commands("homr --init")
)

ollama_gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "ca-certificates", "zstd", "pciutils")
    .env(
        {
            "OLLAMA_HOST": "127.0.0.1:11434",
            "OLLAMA_MODELS": "/root/.ollama/models",
            "OLLAMA_KEEP_ALIVE": "2m",
        }
    )
    .run_commands(
        "curl -fsSL https://ollama.com/install.sh | sh",
        "ollama serve >/tmp/ollama_build.log 2>&1 & pid=$!; "
        "for i in $(seq 1 30); do curl -sf http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 1; done; "
        "ollama pull qwen2.5:7b; "
        "kill $pid || true; sleep 1",
    )
    .pip_install("requests>=2.31.0")
)


@app.cls(
    image=homr_gpu_image,
    gpu=OMR_GPU,
    min_containers=0,
    scaledown_window=30,
    timeout=300,
)
class HomrGpuWorker:
    """Serverless CUDA T4 worker for HOMR optical music recognition."""

    @modal.method()
    def transcribe_page(self, page_png_bytes: bytes, page_filename: str = "page_1.png") -> str:
        import glob
        import subprocess

        with tempfile.TemporaryDirectory() as work_dir:
            safe_name = os.path.basename(page_filename) or "page.png"
            in_path = os.path.join(work_dir, safe_name)
            with open(in_path, "wb") as f:
                f.write(page_png_bytes)

            cmd = ["homr", "--gpu", "force", "--no-title", in_path]
            proc = subprocess.run(
                cmd,
                cwd=work_dir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "")[-600:]
                raise RuntimeError(f"HOMR GPU failed on {safe_name}: {tail}")

            stem = os.path.splitext(safe_name)[0]
            exact_xml = os.path.join(work_dir, f"{stem}.musicxml")
            target_xml = exact_xml if os.path.isfile(exact_xml) else None
            if not target_xml:
                cands = sorted(glob.glob(os.path.join(work_dir, "*.musicxml")))
                if cands:
                    target_xml = cands[0]
            if not target_xml:
                raise FileNotFoundError(f"HOMR GPU completed without MusicXML output for {safe_name}.")

            with open(target_xml, "r", encoding="utf-8") as f:
                return f.read()


@app.cls(
    image=ollama_gpu_image,
    gpu=LLM_GPU,
    min_containers=0,
    max_containers=1,
    scaledown_window=90,
    timeout=300,
)
@modal.concurrent(max_inputs=4)
class OllamaTutorWorker:
    """Serverless GPU worker running local Ollama with image-cached weights for fast cold start."""

    @modal.enter()
    def start_ollama(self) -> None:
        import subprocess
        import time
        import requests

        self._proc = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        deadline = time.time() + 45
        while time.time() < deadline:
            try:
                r = requests.get("http://127.0.0.1:11434/api/tags", timeout=2)
                if r.status_code == 200:
                    tags = [m.get("name", "") for m in r.json().get("models", [])]
                    if DEFAULT_OLLAMA_MODEL not in tags:
                        subprocess.run(["ollama", "pull", DEFAULT_OLLAMA_MODEL], check=True)
                    return
            except Exception:
                time.sleep(0.4)
        raise RuntimeError("Ollama server failed to start inside Modal GPU worker.")

    def _ensure_model(self, model_name: str) -> None:
        import subprocess
        import requests

        r = requests.get("http://127.0.0.1:11434/api/tags", timeout=5)
        tags = [m.get("name", "") for m in r.json().get("models", [])] if r.ok else []
        if model_name not in tags:
            subprocess.run(["ollama", "pull", model_name], check=True)

    @modal.method()
    def stream_chat(
        self,
        system_msg: str,
        user_msg: str,
        model_name: str = DEFAULT_OLLAMA_MODEL,
        temperature: float = 0.2,
    ):
        import json
        import requests

        target_model = model_name or DEFAULT_OLLAMA_MODEL
        self._ensure_model(target_model)

        resp = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": target_model,
                "stream": True,
                "options": {"temperature": temperature},
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
            },
            stream=True,
            timeout=180,
        )
        resp.raise_for_status()
        for raw_line in resp.iter_lines(chunk_size=1, decode_unicode=True):
            if not raw_line:
                continue
            evt = json.loads(raw_line)
            delta = (evt.get("message") or {}).get("content", "")
            if delta:
                yield delta
            if evt.get("done"):
                break

    @modal.method()
    def complete_chat(
        self,
        system_msg: str,
        user_msg: str,
        model_name: str = DEFAULT_OLLAMA_MODEL,
        temperature: float = 0.2,
    ) -> str:
        return "".join(self.stream_chat.local(system_msg, user_msg, model_name, temperature))


@app.function(
    image=web_image,
    cpu=1.0,
    memory=2048,
    volumes={VOL_MOUNT: volume},
    min_containers=0,
    max_containers=1,
    scaledown_window=120,
    timeout=600,
)
@modal.concurrent(max_inputs=24)
@modal.asgi_app(label="pianora")
def fastapi_app():
    if REMOTE_APP_ROOT not in sys.path:
        sys.path.insert(0, REMOTE_APP_ROOT)
    os.chdir(REMOTE_APP_ROOT)

    os.makedirs(f"{VOL_MOUNT}/pianora_data/piano_sheet/raw_musicxml", exist_ok=True)
    os.makedirs(f"{VOL_MOUNT}/hf_cache", exist_ok=True)

    from src.app.main import app as web_app, register_remote_homr_handler, register_remote_llm_adapter
    from src.omr.mxml_merge import merge_musicxml_files
    from src.omr.postprocessor import postprocess_musicxml

    class _RemoteChunk:
        def __init__(self, content: str):
            self.content = content

    class _ModalOllamaAdapter:
        def __init__(self, model_name: str = DEFAULT_OLLAMA_MODEL, temperature: float = 0.2):
            self.model_name = model_name
            self.temperature = temperature
            self.worker = OllamaTutorWorker()

        def invoke_locked(self, system_msg: str, user_msg: str) -> _RemoteChunk:
            text = self.worker.complete_chat.remote(system_msg, user_msg, self.model_name, self.temperature)
            return _RemoteChunk(text)

        def stream_locked(self, system_msg: str, user_msg: str):
            for delta in self.worker.stream_chat.remote_gen(
                system_msg, user_msg, self.model_name, self.temperature
            ):
                yield _RemoteChunk(delta)

    def _remote_homr_handler(
        image_paths: list[str],
        base_name: str,
        out_dir: str,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[str, list[str]]:
        worker = HomrGpuWorker()
        page_xml_paths: list[str] = []
        warnings: list[str] = []
        total = len(image_paths)

        with tempfile.TemporaryDirectory() as tmp_d:
            for idx, img_p in enumerate(image_paths, start=1):
                if on_progress is not None:
                    on_progress(idx, total)
                with open(img_p, "rb") as f:
                    img_bytes = f.read()
                try:
                    xml_str = worker.transcribe_page.remote(img_bytes, os.path.basename(img_p))
                    xml_out = os.path.join(tmp_d, f"{base_name}_p{idx}.musicxml")
                    with open(xml_out, "w", encoding="utf-8") as xf:
                        xf.write(xml_str)
                    page_xml_paths.append(xml_out)
                except Exception as exc:
                    if total == 1:
                        raise
                    warnings.append(f"Trang {idx}/{total} lỗi nhận diện HOMR ({exc}) và đã được bỏ qua.")

            if not page_xml_paths:
                raise RuntimeError("Không có trang nào nhận diện thành công bằng HOMR GPU.")

            os.makedirs(out_dir, exist_ok=True)
            final_path = os.path.join(out_dir, f"{base_name}_homr.musicxml")
            if len(page_xml_paths) == 1:
                with open(page_xml_paths[0], "r", encoding="utf-8") as src_f, open(
                    final_path, "w", encoding="utf-8"
                ) as dst_f:
                    dst_f.write(src_f.read())
            else:
                merge_musicxml_files(page_xml_paths, final_path)

        postprocess_musicxml(final_path, fix_lh_guard=False, sync_keys=True, filter_outliers=True)
        return final_path, warnings

    register_remote_homr_handler(_remote_homr_handler)
    register_remote_llm_adapter(_ModalOllamaAdapter())
    return web_app
