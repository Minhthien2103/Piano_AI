# 🎹 Pianora

> **Live Web Workspace (Modal Serverless GPU):** [https://minhthien210306--pianora.us-east.modal.run](https://minhthien210306--pianora.us-east.modal.run)

Pianora is a **local-first, acoustic-only** full-stack piano learning studio that converts sheet music into playable scores, displays synchronized sheet music alongside a 88-key Piano Roll, teaches music theory via local RAG, and grades acoustic microphone recordings without requiring MIDI hardware or paid cloud LLM APIs.

![Pianora Web Workspace Preview](docs/assets/pianora_preview.png)

---

## Features

### 1. Dual-Engine Optical Music Recognition (OMR) & Repair
Upload sheet music as **Images**, **PDF**, or **MusicXML / MXL** (`.xml`, `.musicxml`, `.mxl`):
- **HOMR · Pro (Default — [`src/omr/homr_runner.py`](src/omr/homr_runner.py)):** Transformer + SegNet FP16 OMR executed in an isolated Conda CUDA environment (`homr_env`), preserving clean RGB input for high accuracy on dense chords and mid-system clef changes.
- **Audiveris · Free (Fast — [`src/omr/audiveris_runner.py`](src/omr/audiveris_runner.py)):** Fast rule-based Java CLI path paired with soft luma image preprocessing ([`src/omr/preprocessor.py`](src/omr/preprocessor.py)) to clean pastel highlights/watermarks and upscale low-resolution scans.
- **Deterministic Post-Processing ([`src/omr/postprocessor.py`](src/omr/postprocessor.py), [`src/omr/mxml_merge.py`](src/omr/mxml_merge.py)):** Multi-page measure merging and renumbering, cross-page key signature synchronization, pitch outlier filtering, and Left-Hand clef guard.

### 2. Score Parsing, Difficulty Breakdown & Practice Plan
- Parses polyphonic `<voice>` streams into unified Right-Hand / Left-Hand timeline chunks via `music21` ([`src/parser/mxml_parser.py`](src/parser/mxml_parser.py)).
- Evaluates overall difficulty (`0–10`) across 6 dimensions ([`src/analyzer/difficulty_scorer.py`](src/analyzer/difficulty_scorer.py)): *Key Complexity, Rhythmic Complexity, Chord Density, Hand Span, Note Density,* and *Pitch Range*.
- Highlights the top **Hardest Measures** (click any measure to jump directly in the Piano Roll) and builds a structured multi-day **Practice Plan** ([`src/analyzer/practice_advisor.py`](src/analyzer/practice_advisor.py)).

### 3. Interactive 88-Key Piano Roll, Synced Sheet Drawer & Selectable Voices
- HiDPI Synthesia-style 88-key Canvas renderer ([`src/ui/js/piano_roll.js`](src/ui/js/piano_roll.js)) with **hand-aware color coding** — blue for Right Hand, purple for Left Hand.
- **Synchronized Dual-Mode Sheet Drawer ([`src/ui/js/sheet_view.js`](src/ui/js/sheet_view.js), [`src/omr/sheet_layout.py`](src/omr/sheet_layout.py)):** Inspect the original uploaded sheet pages (`Ảnh gốc`) or rendered vector MusicXML (`Khuông nhạc số` via OpenSheetMusicDisplay) alongside the Piano Roll, with a 60fps beat-synced playhead bar and click-to-seek navigation.
- Interactive timeline scrubber, measure readout, adjustable BPM, collapsible SQLite-backed session history sidebar ([`src/app/session_store.py`](src/app/session_store.py)), and Light/Dark workspace themes ([`src/ui/`](src/ui/index.html)).
- **Header Piano Sound Dropdown + Live GT Demo:** Switch voices directly from the topbar using [`smplr`](https://github.com/danigb/smplr) (`SplendidGrandPiano`, `bright_acoustic_piano`, and `ElectricPiano` CP80), with a per-voice **Demo**.

### 4. Song Library Storefront & Repertoire-Aware AI Tutor (RAG)
- **Built-in Song Library (`Kho bản nhạc` — [`src/library/catalog.py`](src/library/catalog.py)):** Scans local benchmark folders (`data/piano_sheet/benchmark/<song>/`) incrementally, extracts Page-1 sheet thumbnails, classifies difficulty and Left-Hand accompaniment patterns, and lets learners open any song with one click.
- **Hybrid Score + Catalog Tutor ([`src/rag/embeddings.py`](src/rag/embeddings.py), [`src/rag/chatbot.py`](src/rag/chatbot.py)):** Indexes measure chunks + global score summary + library catalog inside in-memory **Qdrant** stores using **`intfloat/multilingual-e5-small`**, combining semantic retrieval with exact measure-number lookup for Vietnamese and English queries.
- Streams grounded explanations live from local **Ollama** models (`qwen2.5:7b` default via `--slm 7b`, `14b`, `llama3`, or any installed Ollama tag), including interactive `[[song:...]]` recommendation pills even when no sheet is currently open.

### 5. Neural Pitch Tracking & 4 Practice Verification Modes
- Record directly via browser microphone (`MediaRecorder`) or upload audio/video clips (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`, `.webm`).
- Detects polyphonic played pitches with **Spotify `basic-pitch`** ONNX ([`src/audio/pitch_tracker.py`](src/audio/pitch_tracker.py)) with sustained note cleanup and harmonic overtone filtering, then aligns to the score via iterative **`librosa.sequence.dtw`** ([`src/audio/score_follower.py`](src/audio/score_follower.py)) or evaluates a target measure.
- Supports 4 practice modes: **Cả 2 tay (Strict)**, **Đệm tự do (Cover)** *(strict RH melody + harmonic LH chord pitch-class evaluation)*, **Tay phải (RH)**, and **Tay trái (LH)**, grading strictly by integer MIDI note numbers and highlighting **Correct**, **Missing**, and **Extra** keys directly on the Piano Roll.

---

## Demo

*End-to-end walkthrough (fast-forwarded): uploading sheet music / opening a piece from the Song Library, running OMR & score parsing, and playing the synchronized 88-key Piano Roll.*

![Pianora End-to-End Walkthrough Demo](docs/assets/pianora_demo.gif)

---

## Architecture & Tech Stack

- **Web Server & UI:** FastAPI + Uvicorn + SQLite history store ([`src/app/main.py`](src/app/main.py), [`src/app/session_store.py`](src/app/session_store.py)) serving Vanilla ES Module HTML/CSS/JS ([`src/ui/`](src/ui/index.html))
- **OMR Engines:** HOMR (`homr[cuda]` ONNX Runtime GPU in isolated `homr_env`) & Audiveris CLI (CPU) + Pillow / OpenCV / `pypdfium2` preprocessing & MusicXML post-processing
- **Score Parsing & Analysis:** `music21`
- **RAG Pipeline:** LangChain, Qdrant (`:memory:`), HuggingFace `intfloat/multilingual-e5-small`, Ollama (`qwen2.5:7b` / `qwen2.5:14b`)
- **Audio Analysis:** Spotify `basic-pitch`, `onnxruntime`, `librosa` (`librosa.sequence.dtw`), NumPy, SciPy, SoundFile, Pydub (`ffmpeg`)
- **Browser Playback & Sheet Engraving:** `smplr`, `Tone.js`, `OpenSheetMusicDisplay` (loaded from CDNs in browser)
- **Serverless GPU Option:** Scale-to-zero deployment on Modal ([`deploy/modal_app.py`](deploy/modal_app.py))

For detailed model versions, parameters, and environment overrides, see [`docs/models.md`](docs/models.md) and [`src/config.py`](src/config.py).

---

## Getting Started

### Prerequisites
- **Python 3.11 + Conda (Miniconda/Anaconda):** main `project` environment (`Python 3.11` is recommended for `basic-pitch` and `music21==9.1.0` compatibility) + isolated `homr_env` for GPU OMR
- **`ffmpeg`** available on `PATH` (for converting browser/mobile recordings to `.wav` via `pydub`)
- **[Audiveris](https://github.com/Audiveris/audiveris)** installed (defaults to `C:\Program Files\Audiveris\Audiveris.exe` on Windows or `Audiveris` on `PATH` / `PIANO_AI_AUDIVERIS_BIN`) for fast CPU OMR mode
- **[Ollama](https://ollama.com/)** running locally with a model pulled (e.g. `ollama pull qwen2.5:7b`)
- **Internet access in the browser** on first sound playback / OSMD sheet view (to load `Tone.js`, `smplr`, and `OpenSheetMusicDisplay` CDN scripts)

### Installation

1. **Clone the repository and populate the main Conda environment (`project`):**
   ```bash
   git clone https://github.com/Minhthien2103/Piano_AI.git
   cd Piano_AI
   conda create -n project python=3.11 -y
   conda activate project
   pip install -r requirements.txt
   ```

2. **Set up the isolated CUDA GPU OMR environment (`homr_env`):**
   - **Windows:** run [`setup_homr.bat`](setup_homr.bat) (auto-detects your Conda installation, creates `homr_env`, installs `homr[cuda]`, and runs `homr --init`).
   - **Linux / macOS / manual Conda:** create a Python 3.11 Conda env named `homr_env` under your Conda `envs/` folder, run `pip install "homr[cuda]"` (or `"homr"` on CPU), and run `homr --init`. Override location anytime with `PIANO_AI_HOMR_ENV_DIR` or `PIANO_AI_HOMR_EXE`.
   - Do not merge `homr_env` dependencies into `project`.

### Running the Application

- **Windows one-click launcher:**
  ```cmd
  Piano_AI.bat
  ```
- **Or run directly via Conda CLI:**
  ```powershell
  conda activate project
  python src/app/main.py --slm 7b           # default: qwen2.5:7b
  python src/app/main.py --slm 14b          # use qwen2.5:14b (or any Ollama tag)
  python src/app/main.py --embed-device cpu # set 'cuda' if running embeddings on GPU
  ```

Open **`http://127.0.0.1:8000`** in your browser (`GET /api/health` confirms server readiness).

- **Deploy serverless to Modal (Scale-to-Zero — $0 idle):**
  ```powershell
  pip install modal
  modal setup
  modal deploy deploy/modal_app.py
  ```
  Reference deployment: [https://minhthien210306--pianora.us-east.modal.run](https://minhthien210306--pianora.us-east.modal.run) ([`deploy/modal_app.py`](deploy/modal_app.py)). Note: public demo runs on shared Modal Starter credits with cold starts when waking GPU workers (`HomrGpuWorker`, `OllamaTutorWorker`).

---

## Tests & Benchmarks

> **Note on `data/`:** Local runtime uploads, benchmark sheets/PDFs, and test audio under `data/` are intentionally excluded via `.gitignore` to keep the repository lightweight and free of copyrighted sheet assets. You can upload any Image, PDF, or MusicXML directly in the UI, or place paired ground-truth `.musicxml`/`.mxl` + `.pdf` folders inside `data/piano_sheet/benchmark/<song>/` to populate `Kho bản nhạc` and run offline OMR benchmarks.

- **Run automated unit & UI verification suite (inside `project` env):**
  ```powershell
  python -m unittest discover -s tests -v
  ```
- **Evaluate OMR accuracy (Precision / Recall / F1 + DP measure alignment) on local benchmarks:**
  ```powershell
  python src/omr/compare_omr.py
  python src/omr/compare_omr.py --run-omr all
  ```

---

## Project Structure

```text
Piano_AI/
├── deploy/
│   └── modal_app.py  # Scale-to-zero Modal serverless deployment (Web CPU + HOMR T4 + Ollama T4)
├── src/
│   ├── app/          # FastAPI server, SQLite session history, NDJSON/SSE streaming & CLI entry
│   ├── analyzer/     # Difficulty scoring & practice plan generation
│   ├── audio/        # Spotify basic-pitch ONNX tracker, librosa DTW follower & audio benchmark
│   ├── library/      # Song library scanner, thumbnail extractor & Qdrant catalog retriever
│   ├── omr/          # HOMR/Audiveris runners, preprocessing, XML merge/guard, sheet layout & benchmark
│   ├── parser/       # music21 MusicXML parser (RH/LH + polyphonic voice flattening)
│   ├── rag/          # E5 Qdrant vector store & Ollama streaming chatbot
│   ├── ui/           # Minimalist HTML/CSS/JS studio, HiDPI Piano Roll & synced Sheet Music view
│   └── config.py     # Centralized model names, paths, and thresholds
├── docs/             # Architecture map (docs/README.md), models.md, runbook.md, plans, ADRs & assets/
├── tests/            # Unit & integration test suites
├── Piano_AI.bat      # Portable Windows Uvicorn launcher
├── setup_homr.bat    # Isolated CUDA environment installer for HOMR
└── requirements.txt  # Main 'project' Python environment dependencies
```

<!-- ---

## Roadmap

- **Wait-to-Play Learning Mode:** Pause Piano Roll playback as notes reach the keyboard until the expected pitch/chord is heard via low-latency real-time microphone pitch detection, then continue advancing in sync with the sheet music playhead.
- **Interactive OMR Note Editing & Offline Assets:** Edit detected notes directly on the Piano Roll and optionally bundle WebAudio piano samples under `src/ui/assets/` for 100% offline playback. -->
