# Application Runbook: Piano AI Studio (FastAPI + Web UI)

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
     - `poppler`: required by `pdf2image.convert_from_path` when feeding a `.pdf` to Oemer Pro mode.

2. **Isolated OMR Conda Environment (`oemer_env`) — Pro Mode only:**
   - Configured in [`../src/config.py`](../src/config.py) (`PIANO_AI_OEMER_ENV_DIR`, default `C:\Users\Lenovo\anaconda3\envs\oemer_env`).
   - Stack: Python 3.10, `oemer`, `onnxruntime-gpu==1.15.1`, `numpy<2` (see [`../setup_oemer.bat`](../setup_oemer.bat)).

3. **Audiveris CLI — Fast OMR Mode:**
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
- **Default Endpoint:** `http://127.0.0.1:8000` (configurable via `PIANO_AI_HOST` and `PIANO_AI_PORT`).
- **Writable State During Operation:**
  - `data/piano_sheet/raw_musicxml/`: MusicXML files uploaded directly or exported by `AudiverisRunner` / `OemerRunner`.
  - OS temp directory (`tempfile`): intermediate page PNGs, merged PDFs, and converted `.wav` clips (deleted on request completion).
  - Qdrant vector store runs in `:memory:` per score session (`src/rag/embeddings.py`).

## Readiness

- `GET http://127.0.0.1:8000/api/health` returns `{"status": "ok", "active_sessions": 0}`.
- Browser loads the minimalist **Piano AI** workspace at `http://127.0.0.1:8000`.

## Deterministic State & Offline Component Checks

- **API & session lifecycle unit tests:** `python -m unittest discover -s tests -v`
- **Basic-Pitch batch report:** `python src/audio/pitch_tracker.py` (processes `data/audio/test/*.wav` → `basic_pitch_report.txt`).
- **Audiveris smoke test:** `python src/omr/audiveris_runner.py` (expects `data/piano_sheet/pdf/River-flows-in-you.pdf`).
- **Oemer smoke test:** `python src/omr/oemer_runner.py` (expects `data/piano_sheet/image/Mo_1.jpg`..`Mo_3.jpg`).
- **OMR F1 comparison:** `python src/omr/compare_omr.py`.

## Interface

- **Workspace Stage (Left):** Upload PDF / Images / MusicXML → inspect Summary Metrics, HiDPI 88-key Piano Roll (`Play`, `Reset`, `BPM`, scrubber), and Practice Verification (`Record Mic` via Web `MediaRecorder` or upload audio/video; click detected measure to seek Piano Roll and highlight keys).
- **Side Panel (Right, collapsible):** Switch between `Gia sư AI` (multi-turn RAG chat) and `Phân tích & Lịch tập` (6-metric breakdown, clickable hardest measures, multi-day practice plan).
- **Topbar Actions:** Active Score Pill with `×` reset (`DELETE /api/score/{session_id}`), `Đổi bản nhạc`, `MusicXML` download, `Models` registry modal (`GET /api/models`), Light/Dark toggle, and Side Panel toggle.

## Ownership And Cleanup

- Stop the server with `Ctrl+C` in the terminal.
- Closing a score (`×`) deletes its in-memory session (`DELETE /api/score/{session_id}`). Temporary media files are cleaned in `finally:` blocks; `OemerRunner` and `AudiverisRunner` clean up intermediate per-page/temp files automatically.

## Validation

- **Harness integrity:** `.\scripts\bin\harness.exe status` and `.\scripts\bin\harness.exe doctor`.
- **Automated unit tests:** `python -m unittest discover -s tests -v`.

## Unknowns

- Exact package versions currently installed inside the local `project` Conda environment until `pip install -r requirements.txt` is run inside `project`.
