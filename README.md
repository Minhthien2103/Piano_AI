# 🎹 Pianora

> **Live Web Workspace (Modal Serverless GPU):** [https://minhthien210306--pianora.us-east.modal.run](https://minhthien210306--pianora.us-east.modal.run)

Pianora is a **local-first, acoustic-only** full-stack practice studio that helps piano players convert sheet music into playable scores, understand music theory, hear realistic multi-instrument previews, and verify acoustic practice recordings without requiring MIDI keyboards or paid cloud LLM APIs.
---

## Features

### 1. Dual-Engine Optical Music Recognition (OMR) & Repair
Upload sheet music as **Images**, **PDF**, or **MusicXML / MXL** (`.xml`, `.musicxml`, `.mxl`):
- **HOMR · Pro (Default — [`src/omr/homr_runner.py`](src/omr/homr_runner.py)):** Transformer + SegNet FP16 OMR executed in an isolated Conda CUDA environment (`homr_env`), preserving clean RGB input for strong accuracy on dense chords and mid-system clef changes.
- **Audiveris · Free (Fast — [`src/omr/audiveris_runner.py`](src/omr/audiveris_runner.py)):** Fast rule-based Java CLI path paired with soft luma image preprocessing ([`src/omr/preprocessor.py`](src/omr/preprocessor.py)) to clean watermarks and upscale low-resolution scans.
- **Deterministic Post-Processing ([`src/omr/postprocessor.py`](src/omr/postprocessor.py), [`src/omr/mxml_merge.py`](src/omr/mxml_merge.py)):** Multi-page measure merging and renumbering, cross-page key signature synchronization, pitch outlier filtering, and Left-Hand clef guard.

### 2. Score Parsing, Difficulty Breakdown & Practice Plan
- Parses polyphonic `<voice>` streams into unified Right-Hand / Left-Hand timeline chunks via `music21` ([`src/parser/mxml_parser.py`](src/parser/mxml_parser.py)).
- Evaluates overall difficulty (`0–10`) across 6 dimensions ([`src/analyzer/difficulty_scorer.py`](src/analyzer/difficulty_scorer.py)): *Key Complexity, Rhythmic Complexity, Chord Density, Hand Span, Note Density,* and *Pitch Range*.
- Highlights the top **Hardest Measures** (click any measure to jump directly in the Piano Roll) and builds a structured multi-day **Practice Plan** ([`src/analyzer/practice_advisor.py`](src/analyzer/practice_advisor.py)).

### 3. Interactive 88-Key Piano Roll & Selectable Piano Voices
- HiDPI Synthesia-style 88-key Canvas renderer ([`src/ui/js/piano_roll.js`](src/ui/js/piano_roll.js)) with **hand-aware color coding** — blue for Right Hand, purple for Left Hand.
- Interactive timeline scrubber, measure readout, adjustable BPM, and Light/Dark workspace themes ([`src/ui/`](src/ui/index.html)).
- **Header Piano Sound Dropdown + Live GT Demo:** Switch voices directly from the topbar using [`smplr`](https://github.com/danigb/smplr) (`SplendidGrandPiano`, `bright_acoustic_piano`, and `ElectricPiano` CP80), with a per-voice **Demo**.

### 4. Hybrid Local AI Music Theory Tutor (RAG)
- Indexes measure chunks + global score summary using **`intfloat/multilingual-e5-small`** inside an in-memory **Qdrant** vector store ([`src/rag/embeddings.py`](src/rag/embeddings.py)), combining semantic top-K retrieval with exact measure-number lookup for Vietnamese and English queries.
- Streams grounded explanations live from local **Ollama** models ([`src/rag/chatbot.py`](src/rag/chatbot.py)), defaulting to `qwen2.5:7b` (`--slm 7b`, `14b`, `llama3`, or any installed Ollama tag).

### 5. Neural Pitch Tracking & Practice Verification
- Record directly via browser microphone (`MediaRecorder`) or upload audio/video clips (`.wav`, `.mp3`, `.m4a`, `.ogg`).
- Detects polyphonic played pitches with **Spotify `basic-pitch`** ([`src/audio/pitch_tracker.py`](src/audio/pitch_tracker.py)), aligns recordings to the score using iterative **`librosa.sequence.dtw`** ([`src/audio/score_follower.py`](src/audio/score_follower.py)) or evaluates a chosen target measure.
- Grades strictly using integer MIDI note numbers (avoiding enharmonic flat/sharp string mismatches) and highlights **Correct**, **Missing**, and **Extra** keys directly on the 88-key keyboard.

---

## Architecture & Tech Stack

- **Web Server & UI:** FastAPI + Uvicorn ([`src/app/main.py`](src/app/main.py)) serving Vanilla ES Module HTML/CSS/JS ([`src/ui/`](src/ui/index.html))
- **OMR Engines:** HOMR (`homr[cuda]` ONNX Runtime GPU in isolated `homr_env`) & Audiveris CLI (CPU) + Pillow / OpenCV preprocessing & MusicXML post-processing
- **Score Parsing & Analysis:** `music21`
- **RAG Pipeline:** LangChain, Qdrant (`:memory:`), HuggingFace `intfloat/multilingual-e5-small`, Ollama (`qwen2.5:7b` / `qwen2.5:14b`)
- **Audio Analysis:** Spotify `basic-pitch`, `librosa` (`librosa.sequence.dtw`), NumPy, SciPy, SoundFile, Pydub (`ffmpeg`)
- **Browser Playback:** `smplr` (`SplendidGrandPiano`, `Soundfont`, `ElectricPiano`) + `Tone.js` (`Tone.Transport` / `Tone.Sampler`)

For detailed model versions, parameters, and environment overrides, see [`docs/models.md`](docs/models.md) and [`src/config.py`](src/config.py).

---

## Getting Started

### Prerequisites
- **Python & Conda:** Miniconda/Anaconda (`project` env for FastAPI/RAG/audio, isolated `homr_env` for GPU OMR)
- **`ffmpeg`** available on `PATH` (for converting browser/mobile recordings to `.wav` via `pydub`)
- **[Audiveris](https://github.com/Audiveris/audiveris)** installed (`C:\Program Files\Audiveris\Audiveris.exe` or `PIANO_AI_AUDIVERIS_BIN`) for fast CPU OMR mode
- **[Ollama](https://ollama.com/)** running locally with a model pulled (e.g. `ollama pull qwen2.5:7b`)
- **Internet access in the browser** on first sound playback / demo click (to fetch `Tone.js` and `smplr` WebAudio samples from CDNs)

### Installation

1. **Create and populate the main Conda environment (`project`):**
   ```bash
   git clone <your-repo-url>
   pip install -r requirements.txt
   ```

2. **Set up the isolated CUDA GPU OMR environment (`homr_env`):**
   On Windows, run [`setup_homr.bat`](setup_homr.bat) (or create a Python 3.11 Conda env, run `pip install "homr[cuda]"`, and `homr --init` to download FP16 checkpoints). Do not merge `homr_env` dependencies into `project`.

### Running the Application

- **Windows one-click launcher:**
  ```cmd
  Piano_AI.bat
  ```
- **Or run directly via Conda CLI:**
  ```powershell
  python src/app/main.py --slm 7b           # default: qwen2.5:7b
  python src/app/main.py --slm 14b          # use qwen2.5:14b (or any Ollama tag)
  python src/app/main.py --embed-device cpu # set 'cuda' if running embeddings on GPU
  ```

Open **`http://127.0.0.1:8000`** in your browser (`GET /api/health` confirms server readiness).

- **Deploy serverless lên Modal (Scale-to-Zero — 0đ khi idle):**
  ```powershell
  pip install modal
  modal setup
  modal deploy deploy/modal_app.py
  ```
  Live URL: [https://minhthien210306--pianora.us-east.modal.run](https://minhthien210306--pianora.us-east.modal.run) (`deploy/modal_app.py`).

---

## Tests & Benchmarks

- **Run automated unit & UI verification suite:**
  ```powershell
  python -m unittest discover -s tests -v
  ```
- **Evaluate OMR accuracy (Precision / Recall / F1 + DP measure alignment) across [`data/piano_sheet/benchmark/`](data/piano_sheet/benchmark/README.md):**
  ```powershell
  python src/omr/compare_omr.py
  ```

---

## Project Structure

```text
Piano_AI/
├── src/
│   ├── app/          # FastAPI server, score sessions, NDJSON streaming & CLI entry
│   ├── analyzer/     # Difficulty scoring & practice plan generation
│   ├── audio/        # Spotify basic-pitch tracker & librosa DTW score follower
│   ├── omr/          # HOMR/Audiveris runners, preprocessing, XML merge/guard & OMR benchmark
│   ├── parser/       # music21 MusicXML parser (RH/LH + polyphonic voice flattening)
│   ├── rag/          # E5 Qdrant vector store & Ollama streaming chatbot
│   ├── ui/           # Minimalist HTML/CSS/JS frontend & HiDPI 88-key Canvas Piano Roll
│   └── config.py     # Centralized model names, paths, and thresholds
├── data/             # Benchmark Ground Truth scores, test/demo audio & OMR outputs
├── docs/             # Architecture map (docs/README.md), models.md, runbook.md, plans & ADRs
├── tests/            # Unit & integration test suites
├── Piano_AI.bat      # Windows Uvicorn launcher
└── setup_homr.bat    # Isolated CUDA environment installer for HOMR
```

<!-- ---

## Roadmap

- **Milestone 2 (In Progress):** Refine polyphonic onset-grouped `ScoreFollower` alignment accuracy against real acoustic piano recordings in `data/audio/demo/`.
- **Milestone 3:** Live chunked microphone streaming, interactive OMR note editing directly on the Piano Roll, and optional local WebAudio sample bundling under `src/ui/assets/` for 100% offline playback. -->
