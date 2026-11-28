# Application Runbook: Piano AI Web App & Offline Tools

## Scope

Local Windows development and execution for the Streamlit application (`src/app/main.py`) and standalone OMR / pitch-tracking evaluation scripts.

## Prerequisites

1. **Main Conda Environment (`project`):**
   - Observed launcher in [`../Piano_AI.bat`](../Piano_AI.bat): `C:\Users\Lenovo\anaconda3\envs\project\python.exe` (README specifies Python 3.10+ / 3.13).
   - Base dependencies listed in [`../requirements.txt`](../requirements.txt): `streamlit`, `music21`, `qdrant-client`, `langchain`, `langchain-community`, `sentence-transformers`, `librosa`, `numpy<2.0.0`, `scipy`, `opencv-python<5.0.0`.
   - **Observed additional packages imported in `src/` (not yet pinned in `requirements.txt`):** `basic-pitch`, `soundfile`, `streamlit-mic-recorder`, `pydub`, `pdf2image`, `Pillow`.
   - **System multimedia helpers required by those wrappers:**
     - `ffmpeg` on `PATH` (required by `pydub.AudioSegment.from_file` when converting `.mp3`/`.m4a`/`.mp4`/`.ogg`/`.flac` or browser mic recordings).
     - `poppler` on `PATH` (required by `pdf2image.convert_from_path` when feeding a `.pdf` to Oemer Pro mode).

2. **Isolated OMR Conda Environment (`oemer_env`) — Pro Mode only:**
   - Invoked by [`../src/omr/oemer_runner.py`](../src/omr/oemer_runner.py) at hardcoded path `C:\Users\Lenovo\anaconda3\envs\oemer_env\Scripts\oemer.exe` with `C:\Users\Lenovo\anaconda3\envs\oemer_env\Library\bin` prepended to `PATH` for CuDNN DLL loading.
   - Required stack for Oemer isolation: Python 3.10, `oemer`, `onnxruntime-gpu==1.15.1`, `numpy<2`.
   - *Warning:* [`../setup_oemer.bat`](../setup_oemer.bat) line 5 currently has a broken quote / literal `\n` (`" numpy<2\n`) and omits `oemer`; fix before running it on a new machine.

3. **Audiveris CLI — Fast OMR Mode:**
   - Checked at `C:\Program Files\Audiveris\Audiveris.exe`, falling back to `Audiveris` on `PATH` (`src/omr/audiveris_runner.py:25-27`).

4. **Ollama Local LLM Server — RAG Chat:**
   - `MusicTutorChatbot` (`src/rag/chatbot.py:7` and `src/app/main.py:216`) connects to local Ollama with `model_name="qwen2.5:7b"` by default. *(Note: `README.md:49` still mentions `ollama run llama3` — ensure `qwen2.5:7b` is pulled in Ollama or align the model name).*

## Start

- **Via Conda shell (documented in `README.md`):**
  ```powershell
  conda activate project
  streamlit run src/app/main.py
  ```
- **Via Windows batch launcher (`Piano_AI.bat`):**
  ```cmd
  Piano_AI.bat
  ```
- **Ports:** Default Streamlit local HTTP port (`8501` unless overridden via `--server.port` or occupied).
- **Writable State During Operation:**
  - `data/piano_sheet/raw_musicxml/`: MusicXML files uploaded directly or exported by `AudiverisRunner` / `OemerRunner`.
  - OS temp directory (`tempfile.TemporaryDirectory` / `NamedTemporaryFile`): intermediate page PNGs, merged PDFs, and converted `.wav` clips.
  - Qdrant vector store runs in `:memory:` (`src/rag/embeddings.py:22`), though `data/vector_db` is still created as an empty/legacy directory in `DocumentEmbedder.__init__`.

## Readiness

- Streamlit prints the local URL (`http://localhost:8501`) in the terminal and renders the **🎹 Piano RAG Web** page with sidebar navigation (`Final Pipeline` and `Phase 3: Real-Time Pitch (Beta)`).

## Deterministic State & Offline Component Checks

To test individual subsystems without full UI interaction:

- **Synthetic audio generation:** `python notebooks/generate_test_audio.py` *(note: currently still targets `data/test_audio/`, whereas local test audio files were moved under `data/audio/test/`)*.
- **Basic-Pitch batch report:** `python src/audio/pitch_tracker.py` *(currently targets `data/test_audio/`; local files reside in `data/audio/test/`)*.
- **Legacy CQT+NMF benchmark:** `python notebooks/pitch_tracking_prototype.py` *(currently targets `data/test_audio/` and `data/figures/`)*.
- **Audiveris smoke test:** `python src/omr/audiveris_runner.py` (expects `data/piano_sheet/pdf/River-flows-in-you.pdf`).
- **Oemer smoke test:** `python src/omr/oemer_runner.py` (expects `data/piano_sheet/image/Mo_1.jpg`..`Mo_3.jpg`).
- **OMR F1 comparison:** `python src/omr/compare_omr.py` (compares generated MusicXML against `data/piano_sheet/raw_musicxml/River-flows-in-you.musicxml`).

## Interface

1. **Final Pipeline:** Upload sheet music → choose `Fast (Audiveris)` or `Pro (Oemer)` → click `Submit ➡️` → inspect Score Analysis, Interactive Piano Roll, Practice Mode (upload audio/video or click `🔴 Record`), and RAG Chat.
2. **Phase 3: Real-Time Pitch (Beta):** Standalone WAV/mic pitch detection view with optional manual measure comparison when a score is already in `st.session_state`.

## Runtime Evidence

- Terminal stdout/stderr from `streamlit run src/app/main.py` shows OMR subprocess errors, `basic-pitch` inference logs, and uncaught tracebacks.
- `AudiverisRunner._cleanup_temp_files` deletes `.omr`, `.log`, and `.mxl` intermediates in `data/raw_musicxml/` on both success and `CalledProcessError`.

## Ownership And Cleanup

- Stop the Streamlit server with `Ctrl+C` in the terminal that started it.
- Temporary audio/image files are removed via `with tempfile.TemporaryDirectory()` and `finally:` blocks in `src/app/main.py` and `src/audio/pitch_tracker.py`.
- Generated `*_audiveris.musicxml` and per-page/merged `*_oemer.musicxml` files persist in `data/piano_sheet/raw_musicxml/` (gitignored).

## Validation

- **Harness integrity:** `.\scripts\bin\harness.exe status` and `.\scripts\bin\harness.exe doctor`.
- **Automated unit tests:** `tests/` is currently empty (no pytest suite checked in yet).

## Unknowns

- Exact Conda package versions currently installed inside local `project` and `oemer_env` environments beyond `requirements.txt` (`basic-pitch`, `pydub`, `streamlit-mic-recorder`, `pdf2image`, `torch`/`onnxruntime` builds).
- Whether `qwen2.5:7b` or `llama3` should be the canonical default Ollama model in documentation vs code.
