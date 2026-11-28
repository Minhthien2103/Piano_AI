# Piano RAG Web

A phased, locally-hosted AI system for acoustic piano players, combining sheet music digitization, music theory tutoring, and experimental real-time pitch feedback — built with local open-source models rather than external APIs.

## Overview

Piano RAG Web helps acoustic piano players go from a photo of sheet music to a structured, AI-assisted practice session — without any MIDI hardware. The system extracts musical structure from scores, explains music theory and fingering through a retrieval-augmented chatbot, and (as an experimental, later-stage feature) attempts to track played notes from raw microphone audio.

The project is scoped in three sequential phases, ordered from lowest to highest technical risk, so that a working, demoable product exists at every stage.

## Phase 1 — AI Music Theory Tutor (RAG)

**Goal:** Ship the lowest-risk, highest-confidence piece first.

- Accepts a pre-existing MusicXML file (skip OMR for this phase).
- A vector database (Qdrant) stores music theory concepts, chord structures, and ergonomic fingering guidance.
- A locally hosted LLM parses the MusicXML and answers natural-language questions ("explain this inverted chord in measure 12," "suggest relaxed left-hand fingering here").
- Deliverable: a working chatbot tutor grounded in real score data, deployable as an MVP.

**Stack:** Qdrant, local open-source LLM, Streamlit for rapid UI.

## Phase 2 — Optical Music Recognition (OMR) Integration

**Goal:** Let users upload their own sheet music instead of pre-made MusicXML.

- Integrate an existing open-source OMR model (e.g. Audiveris or oemer) rather than training one from scratch — this problem is largely solved already, and reinventing it wastes effort relative to the value gained.
- Pipeline: photo/PDF upload → OMR → MusicXML → feeds directly into the Phase 1 tutor.
- Focus engineering effort on error handling and correction UX (e.g. flagging low-confidence staff/note detections, letting the user manually fix misreads) rather than on the recognition model itself.
- Difficulty scoring and a personalized daily practice schedule can be layered on top of the parsed score once this phase is stable.

## Phase 3 — Experimental Real-Time Pitch Tracking

**Goal:** Explore acoustic polyphonic pitch tracking as a research-flavored, clearly-labeled beta feature — not a production guarantee.

**Problem framing:** Detecting 3–4 note chords from acoustic piano resonance via a plain microphone is an open, unsolved problem even in academic research. Reverb, pedal sustain, and overlapping harmonics make reliable real-time right/wrong feedback unrealistic as a v1 goal. This phase is treated as the highest-risk, lowest-certainty part of the project and is built last.

**Technical approach:**
- Constant-Q Transform (CQT) to map raw audio to musical pitch space logarithmically.
- Non-Negative Matrix Factorization (NMF) to decompose overlapping harmonics and isolate individual notes within a chord.
- Prototype and validate matrix decomposition in Jupyter (VS Code-integrated) before any real-time deployment work.
- Performance-critical matrix operations may later be ported to C++ to reduce latency, but only after the accuracy of the Python/NMF prototype is validated.

**De-risking plan (do before building UI):**
1. Record real audio from an actual acoustic piano (not synthetic/MIDI-rendered audio).
2. Measure F1-score of the CQT+NMF pipeline on isolated notes, then 2-note intervals, then 3–4 note chords.
3. Only build the real-time scrolling/feedback UI once F1 on the target chord complexity is high enough to be useful — if not, scope down to single-note or 2-note detection, or reframe the feature as "trend guidance" rather than binary correct/incorrect feedback.

**UX reframing:** Present this feature as a practice aid with visible confidence/latency caveats, not an authoritative grader — avoid overpromising accuracy the underlying method can't reliably deliver on acoustic input.

## Web Deployment

- **MVP framework:** Streamlit, for fast integration of the LLM chat interface, OMR upload/image pipeline, and (later) audio input handling without heavy separate frontend work.
- **Models:** Local, open-source models throughout (no reliance on external APIs like GPT-4o or Gemini), consistent with a research/academic deployment context.

## Explicit Non-Goals (for now)

- No custom-trained OMR model — use existing open-source tools.
- No claim of high-precision, low-latency, production-grade real-time chord grading in the initial release of Phase 3.
- No MIDI hardware dependency at any phase — acoustic-only by design.