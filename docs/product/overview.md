# Product Overview: Pianora Tutor (Piano RAG Web)

## Purpose

Pianora Tutor helps acoustic piano players go from raw sheet music (photo, PDF, or MusicXML) to a structured, AI-assisted practice session without requiring MIDI hardware or paid cloud AI APIs.

Primary reference: [`../../README.md`](../../README.md).

## Core Capabilities & Current Status

1. **Dual-Engine Sheet Music Digitization (OMR) — Implemented**
   - Users upload sheet music as single/multiple images (`.png`, `.jpg`, `.jpeg`), `.pdf`, or pre-existing `.xml`/`.musicxml`/`.mxl` files in the web studio (`src/ui/` + `src/app/main.py`).
   - **AI GPU Mode (`HOMR`, Default):** UNet + Vision Transformer (`segnet_fp16` + `TrOMR`) running via ONNX CUDA in an isolated Conda environment (`homr_env`).
   - **Fast CPU Mode (`Audiveris`):** Rule-based Java CLI engine paired with soft highlight/watermark image cleanup (`src/omr/preprocessor.py`).
   - Both paths feed MusicXML through deterministic post-processing (`src/omr/postprocessor.py`) before parsing, and users can download the resulting MusicXML file directly from the UI.

2. **Score Difficulty Analysis & Practice Planning — Implemented**
   - `DifficultyScorer` computes a 1–10 overall difficulty score across 6 metrics: Key Complexity, Rhythmic Complexity, Chord Density, Hand Span, Note Density, and Pitch Range.
   - `PracticeAdvisor` highlights the top 5 hardest measures and builds a multi-day practice schedule with technique tips.

3. **Interactive Falling-Notes Piano Roll & Synced Sheet View — Implemented**
   - Synthesia-style HiDPI 88-key HTML5 Canvas visualization (`src/ui/js/piano_roll.js`) with right/left-hand color coding, timeline scrubbing, measure seeking, practice key highlights, adjustable BPM, and multi-voice browser audio playback via `smplr` (`SplendidGrandPiano`, `bright_acoustic_piano`, `ElectricPiano`) + `Tone.js`.
   - Synchronized `"Bản nhạc"` drawer (`src/ui/js/sheet_view.js`, `src/omr/sheet_layout.py`) displaying original uploaded pages alongside OpenSheetMusicDisplay vector notation with a 60fps beat-synced playhead and click-to-seek.

4. **Built-in Song Library & Repertoire-Aware AI Tutor — Implemented**
   - `src/library/catalog.py` scans local benchmark songs into `library_catalog.json`, extracts Page-1 thumbnails, and powers the `Kho bản nhạc` Market View plus `[[song:...]]` recommendation pills in no-sheet chat.
   - `MusicXMLParser` + `HybridScoreSessionChain` embeds unified RH+LH chunks locally with `intfloat/multilingual-e5-small` into an in-memory Qdrant store, and streams multi-turn answers token-by-token through a local Ollama LLM (`qwen2.5:7b` default via `src/config.py`).
   - Answers in the same language as the user's question and distinguishes score-grounded facts from general music theory.

5. **Acoustic Pitch Tracking & Practice Mode (4 Modes) — Implemented**
   - Users upload an audio/video clip (`.wav`, `.mp3`, `.m4a`, `.mp4`, `.ogg`, `.flac`, `.webm`) or record directly in the browser via `MediaRecorder`.
   - `PitchTracker` uses Spotify's `basic-pitch` ONNX model (`clean_detected_notes`) to detect polyphonic notes with timestamps; `ScoreFollower` uses iterative `librosa.sequence.dtw` across 4 hand modes (`both`, `cover`, `rh`, `lh`) and grades notes strictly by integer MIDI number.

## Explicit Non-Goals

- **No external paid LLM/cloud APIs:** All AI inference (OMR, embeddings, vector DB, LLM, pitch detection) runs on local/self-hosted open-source models (including optional scale-to-zero Modal GPU workers via `deploy/modal_app.py`). *(Note: the UI loads `Tone.js`, `smplr`, and `OpenSheetMusicDisplay` assets from public CDNs in the browser unless bundled locally later.)*
- **No MIDI hardware dependency:** Designed specifically for acoustic pianos recorded via microphone or audio/video files.
- **No custom OMR training on small datasets** without a clean paired `(image, MusicXML)` corpus; focus prioritizes post-processing and UX rather than custom model pretraining.
- **No claim of perfect real-time polyphonic grading** on heavily reverberant recordings (low-latency Wait-to-Play mode is planned next).
