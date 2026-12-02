# Application Runbook: Pianora Studio (FastAPI + Web UI)

## Scope

Local Windows development and execution for the FastAPI web server (`src/app/main.py`), minimalist HTML/CSS/JS frontend (`src/ui/`), and standalone OMR / pitch-tracking evaluation scripts.

## Prerequisites

1. **Main Conda Environment (`project`):**
   - Launcher in [`../Piano_AI.bat`](../Piano_AI.bat): `C:\Users\Lenovo\anaconda3\envs\project\python.exe`.
   - Install/update dependencies from [`../requirements.txt`](../requirements.txt):
     ```powershell
     conda activate project
     pip install -r requirements.txt
     ```
   - **System multimedia helpers on `PATH`:**
     - `ffmpeg`: required by `pydub.AudioSegment` when converting `.mp3`/`.m4a`/`.mp4`/`.ogg`/`.flac`/`.webm` browser mic recordings to `.wav`.

2. **Isolated OMR Conda Environment (`homr_env`) — Default AI GPU Mode:**
   - Configured in [`../src/config.py`](../src/config.py) (`PIANO_AI_HOMR_ENV_DIR`, default `C:\Users\Lenovo\anaconda3\envs\homr_env`).
   - Stack: Python 3.11, `homr[cuda]`, `onnxruntime-gpu`, `pypdfium2` (see [`../setup_homr.bat`](../setup_homr.bat)).

3. **Audiveris CLI — Fast CPU Mode:**
   - Configured via `PIANO_AI_AUDIVERIS_BIN` (defaults to `C:\Program Files\Audiveris\Audiveris.exe` or `Audiveris` on `PATH`).

4. **Ollama Local LLM Server — RAG Tutor:**
   - Configured via `PIANO_AI_OLLAMA_MODEL` (default `qwen2.5:7b` in `src/config.py`).

## Start

- **Via Conda shell (chọn nhanh model SLM với `--slm`):**
  ```powershell
  conda activate project
  python src/app/main.py --slm 7b          # mặc định (qwen2.5:7b)
  python src/app/main.py --slm 14b         # dùng qwen2.5:14b (hoặc truyền tên model Ollama bất kỳ)
  python src/app/main.py --embed-device cpu # mặc định cpu; đổi sang cuda nếu muốn chạy embedding trên GPU
  ```
- **Via Windows launcher:**
  ```cmd
  Piano_AI.bat
  ```
- **Deploy Serverless lên Modal GPU (Scale-to-Zero — 0đ khi không có truy cập):**
  ```powershell
  pip install modal
  modal setup
  modal deploy deploy/modal_app.py
  ```
  *(Kiến trúc tách Web CPU + `HOMR` T4 GPU 16GB + `Ollama qwen2.5:7b` T4 GPU 16GB đều đặt `min_containers=0`, dùng `modal.Volume` `pianora-data` để lưu lịch sử SQLite + model weights. Có thể đổi GPU qua env `PIANORA_MODAL_OMR_GPU` / `PIANORA_MODAL_LLM_GPU`.)*
- **Default Endpoint:** `http://127.0.0.1:8000` (configurable via `PIANO_AI_HOST` and `PIANO_AI_PORT`).
- **Writable State During Operation:**
  - `data/piano_sheet/benchmark/`: Benchmark suites (`<song>/` containing Ground Truth `.musicxml`/`.mxl`, source PDF/images, and cached OMR predictions).
  - `data/piano_sheet/raw_musicxml/`: MusicXML files uploaded directly or exported by `AudiverisRunner` / `OemerRunner`.
  - OS temp directory (`tempfile`): intermediate page PNGs, merged PDFs, and converted `.wav` clips (deleted on request completion).
  - Qdrant vector store runs in `:memory:` per score session (`src/rag/embeddings.py`).

## Readiness

- `GET http://127.0.0.1:8000/api/health` returns `{"status": "ok", "active_sessions": 0}`.
- Browser loads the minimalist **Pianora** workspace at `http://127.0.0.1:8000`.

## Deterministic State & Offline Component Checks

- **API & session lifecycle unit tests:** `python -m unittest discover -s tests -v`
- **Basic-Pitch batch report:** `python src/audio/pitch_tracker.py` (processes `data/audio/test/*.wav` → `basic_pitch_report.txt`).
- **Audiveris smoke test:** `python src/omr/audiveris_runner.py` (expects `data/piano_sheet/benchmark/river_flows_in_you/River-flows-in-you.pdf`).
- **OMR F1 benchmark suite:** `python src/omr/compare_omr.py` (or `--run-omr all` inside `project` Conda env to compare HOMR GPU vs Audiveris under `data/piano_sheet/benchmark/`).

## Interface

- **Workspace Stage (Left):** Upload PDF / Images / MusicXML → inspect Summary Metrics, HiDPI 88-key Piano Roll (`Play`, `Reset`, `BPM`, scrubber), and Practice Verification (`Record Mic` via Web `MediaRecorder` or upload audio/video; click detected measure to seek Piano Roll and highlight keys).
- **Side Panel (Right, collapsible):** Switch between `Gia sư AI` (multi-turn RAG chat) and `Phân tích & Lịch tập` (6-metric breakdown, clickable hardest measures, multi-day practice plan).
- **Topbar Actions:** Active Score Pill with `×` reset (`DELETE /api/score/{session_id}`), `Đổi bản nhạc`, `MusicXML` download, `Models` registry modal (`GET /api/models`), Light/Dark toggle, and Side Panel toggle.

## Ownership And Cleanup

- Stop the server with `Ctrl+C` in the terminal.
- Closing a score (`×`) deletes its in-memory session (`DELETE /api/score/{session_id}`). Temporary media files are cleaned in `finally:` blocks; `HomrRunner` and `AudiverisRunner` isolate and clean up intermediate per-page/temp files automatically.

## Validation

- **Harness integrity:** `.\scripts\bin\harness.exe status` and `.\scripts\bin\harness.exe doctor`.
- **Automated unit tests:** `python -m unittest discover -s tests -v`.

## Unknowns

- Exact package versions currently installed inside the local `project` Conda environment until `pip install -r requirements.txt` is run inside `project`.
