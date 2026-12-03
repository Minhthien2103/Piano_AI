# Application Runbook: Pianora Studio (FastAPI + Web UI)

## Scope

Local Windows development and execution for the FastAPI web server (`src/app/main.py`), minimalist HTML/CSS/JS frontend (`src/ui/`), and standalone OMR / pitch-tracking evaluation scripts.

## Prerequisites

1. **Main Conda Environment (`project`):**
   - Portable launcher in [`../Piano_AI.bat`](../Piano_AI.bat) (auto-detects Conda `project` env or `PIANO_AI_PYTHON`).
   - Install/update dependencies from [`../requirements.txt`](../requirements.txt) (`Python 3.11` recommended):
     ```powershell
     conda create -n project python=3.11 -y
     conda activate project
     pip install -r requirements.txt
     ```
   - **System multimedia helpers on `PATH`:**
     - `ffmpeg`: required by `pydub.AudioSegment` when converting `.mp3`/`.m4a`/`.mp4`/`.ogg`/`.flac`/`.webm` browser mic recordings to `.wav`.

2. **Isolated OMR Conda Environment (`homr_env`) — Default AI GPU Mode:**
   - Configured in [`../src/config.py`](../src/config.py) (auto-detected sibling `homr_env`, overridable via `PIANO_AI_HOMR_ENV_DIR` / `PIANO_AI_HOMR_EXE`).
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
  - `data/piano_sheet/raw_musicxml/`: MusicXML files uploaded directly or exported by `HomrRunner` / `AudiverisRunner`.
  - OS temp directory (`tempfile`): intermediate page PNGs, merged PDFs, and converted `.wav` clips (deleted on request completion).
  - Qdrant vector store runs in `:memory:` per score session (`src/rag/embeddings.py`) and for `song_library_catalog` (`src/library/catalog.py`).

## Readiness

- `GET http://127.0.0.1:8000/api/health` returns `{"status": "ok", "active_sessions": 0}`.
- Browser loads the minimalist **Pianora** workspace at `http://127.0.0.1:8000`.

## Deterministic State & Offline Component Checks

- **API & session lifecycle unit tests:** `python -m unittest discover -s tests -v`
- **Basic-Pitch batch report:** `python src/audio/pitch_tracker.py` (processes `data/audio/test/*.wav` → `basic_pitch_report.txt`).
- **Audiveris smoke test:** `python src/omr/audiveris_runner.py` (expects `data/piano_sheet/benchmark/river_flows_in_you/River-flows-in-you.pdf`).
- **OMR F1 benchmark suite:** `python src/omr/compare_omr.py` (or `--run-omr all` inside `project` Conda env to compare HOMR GPU vs Audiveris under `data/piano_sheet/benchmark/`).

## Interface

- **Workspace Stage:** Switch between `Kho bản nhạc` (Song Library storefront with incremental `Cập nhật kho` scanner) and active Studio (Metrics strip, HiDPI 88-key Piano Roll with `Play`/`Reset`/`BPM`/Volume, and Practice Verification via `Record Mic` or audio upload with `Cả 2 tay`, `Đệm tự do · Cover`, `Tay phải`, `Tay trái`).
- **Right Side Panel (collapsible & resizable):** Switch via the vertical icon rail between `Gia sư AI` (multi-turn score RAG + library suggestions), `Bản nhạc` (60fps beat-synced `Ảnh gốc` + OSMD `Khuông nhạc số` with click-to-seek), and `Phân tích & Lịch tập`.
- **Left Sidebar & Topbar Actions:** SQLite-backed session history (`Lịch sử`, rename/pin/restore), header `Sound` + GT demo selector, `Models` registry modal (`GET /api/models`), Light/Dark toggle, and MusicXML export.

## Ownership And Cleanup

- Stop the server with `Ctrl+C` in the terminal.
- Closing a score (`×`) deletes its in-memory session (`DELETE /api/score/{session_id}`). Temporary media files are cleaned in `finally:` blocks; `HomrRunner` and `AudiverisRunner` isolate and clean up intermediate per-page/temp files automatically.

## Validation

- **Harness integrity:** `.\scripts\bin\harness.exe status` and `.\scripts\bin\harness.exe doctor`.
- **Automated unit tests:** `python -m unittest discover -s tests -v`.

## Unknowns

- Exact package versions currently installed inside the local `project` Conda environment until `pip install -r requirements.txt` is run inside `project`.
