# Product Overview: Piano AI Tutor (Piano RAG Web)

## Purpose

Piano AI Tutor helps acoustic piano players go from raw sheet music (photo, PDF, or MusicXML) to a structured, AI-assisted practice session without requiring MIDI hardware or paid cloud AI APIs.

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

3. **Interactive Falling-Notes Piano Roll — Implemented**
   - Synthesia-style HiDPI 88-key HTML5 Canvas visualization (`src/ui/js/piano_roll.js`) with right/left-hand color coding, timeline scrubbing, measure seeking, practice key highlights, adjustable BPM, and browser audio playback via `Tone.js` (Salamander Grand Piano samples).

4. **RAG Music Theory & Fingering Tutor — Implemented**
   - Parses the uploaded score measure-by-measure via `music21`, embeds unified RH+LH chunks locally with `intfloat/multilingual-e5-small` into an in-memory Qdrant store, and streams multi-turn answers token-by-token through a local Ollama LLM (`qwen2.5:7b` default via `src/config.py`).
   - Answers in the same language as the user's question and distinguishes score-grounded facts from general music theory.

5. **Acoustic Pitch Tracking & Practice Mode (Beta) — In Progress**
   - Users upload an audio/video clip (`.wav`, `.mp3`, `.m4a`, `.mp4`, `.ogg`, `.flac`, `.webm`) or record directly in the browser via `MediaRecorder`.
   - `PitchTracker` uses Spotify's `basic-pitch` neural model to detect polyphonic notes with timestamps; `ScoreFollower` uses Dynamic Time Warping (`librosa.sequence.dtw`) to auto-detect which measure was played and grade notes by integer MIDI number.
   - Presented as an experimental practice aid rather than an authoritative real-time grader.

## Explicit Non-Goals

- **No external paid LLM/cloud APIs:** All AI inference (OMR, embeddings, vector DB, LLM, pitch detection) runs locally on open-source models. *(Note: `piano_roll.html` currently loads `Tone.js` and Salamander piano MP3 samples over HTTPS in the browser.)*
- **No MIDI hardware dependency:** Designed specifically for acoustic pianos recorded via microphone or audio/video files.
- **No custom OMR model training from scratch** unless a clean dataset of 30–50+ paired `(image, MusicXML)` sheets is prepared first (see [`../plans/oemer-finetuning-backlog.md`](../plans/oemer-finetuning-backlog.md)).
- **No claim of production-grade real-time polyphonic grading accuracy** on reverberant acoustic recordings.
