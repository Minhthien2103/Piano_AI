# Piano RAG Web — Full Project Implementation Plan

This document outlines the precise, end-to-end technical implementation plan for the Piano AI project, divided into sequential phases based on technical risk and value delivery.

---

## Architecture Overview

| Layer | Technology |
|---|---|
| Frontend / App | Streamlit (`main.py`) + Custom HTML/JS components |
| LLM Orchestration | LangChain + Local Llama3 (Ollama) |
| Vector Database | Qdrant (local, file-based) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Score Parsing | `music21` |
| OMR Engine (Fast) | Audiveris (rule-based Java CLI) |
| OMR Engine (Pro) | Oemer (deep learning U-Net, isolated `oemer_env`) |
| Audio Processing | Librosa / basic-pitch (Spotify) |

---

## Phase 1: AI Music Theory Tutor (RAG)
**Status:** ✅ COMPLETED

### Goal
Build a foundational RAG pipeline that can read a `MusicXML` file, chunk it into semantically meaningful musical measures, embed it, and allow a user to ask an LLM questions about the theory and fingering of the piece.

### Implementation Details
1. **Parser (`src/parser/mxml_parser.py`):**
   - Uses `music21` to parse `.mxl` files.
   - Chunks the score by Measure, extracting Note, Pitch, Duration, Chord, and Articulation data.
   - Formats chunks into human-readable text blocks for the LLM context window.
2. **Embeddings & Vector DB (`src/rag/embeddings.py`):**
   - Initializes a local Qdrant vector store.
   - Embeds chunks using a lightweight HuggingFace model (`all-MiniLM-L6-v2`).
3. **Chatbot (`src/rag/chatbot.py`):**
   - Uses LangChain's `RetrievalQA` chain.
   - Prompts the local LLM to act as an expert piano tutor, grounding its answers *only* in the retrieved MusicXML context.
4. **UI (`src/app/main.py`):**
   - Streamlit interface allowing `.musicxml` upload and a chat window.

---

## Phase 2: Optical Music Recognition (OMR) Integration
**Status:** ✅ COMPLETED

### Goal
Allow users to upload raw PDFs or images of sheet music, digitize them into `MusicXML` automatically, and feed them into the Phase 1 RAG pipeline, along with difficulty analysis.

### Implementation Details

1. **Dual-Engine OMR (`src/omr/`):**
   - **Fast — Audiveris (`audiveris_runner.py`):** Wraps the open-source Audiveris CLI. Handles `.pdf`, `.png`, `.jpg`. Preprocesses images with contrast boost + adaptive binarization (threshold=140) to help the rule-based engine on dense sheets. Manages `.omr` / `.log` cleanup automatically.
   - **Pro — Oemer (`oemer_runner.py`):** Isolated in a dedicated `oemer_env` conda environment (Python 3.10, `onnxruntime-gpu==1.15.1`, `numpy<2`). Runs the deep-learning U-Net via direct `.exe` subprocess. Injects `Library\bin` into PATH so CuDNN DLLs load correctly on Windows. Supports GPU acceleration via `CUDAExecutionProvider`. Multi-page results are merged using `music21`.
   - **UI Toggle:** A radio button in the Streamlit UI lets the user choose `Fast (Audiveris)` or `Pro (Oemer)` before submitting. PDF input to Oemer is automatically converted to per-page PNGs via `pdf2image` since Oemer only accepts images.

2. **Image Preprocessing Strategy:**
   - **Audiveris path:** Contrast × 1.5 → Sharpness × 1.5 → Binarize (global threshold 140) → cap to 18MP max / 4MP min
   - **Oemer path:** Clean RGB only — no contrast hacking, no binarization (neural networks work best on natural images)

3. **Analysis Enhancements (`src/analyzer/difficulty_scorer.py` & `practice_advisor.py`):**
   - **Difficulty Scorer:** Calculates a 1–10 difficulty rating based on 6 metrics: Key Complexity, Rhythmic Complexity, Chord Density, Hand Span, Note Density, and Pitch Range.
   - **Practice Advisor:** Identifies the top 5 hardest measures and generates a multi-day practice schedule with technique tips.

4. **UI Integration:**
   - Score Analysis dashboard (badges, progress bars, hardest measures) rendered after processing.
   - MusicXML download button.

---

## Phase 3: Real-Time Pitch Tracking
**Status:** 🔄 IN PROGRESS

### Goal
An acoustic practice assistant that detects which notes/chords the user plays on their piano, compares them to the loaded score, and provides instant feedback.

### Current State

| Feature | Status |
|---|---|
| CQT-based offline WAV detection | ✅ Done (`pitch_tracker.py`) |
| Harmonic overtone filtering | ✅ Done |
| Polyphonic chord detection | ✅ Done |
| Upload WAV → compare to measure | ✅ Done (main.py Practice Mode) |
| Cross-phase score comparison | ✅ Done |
| High-accuracy neural detection | ❌ To build (Phase 3A) |
| Live microphone input | ❌ To build (Phase 3B) |
| Auto measure score-following | ❌ To build (Phase 3C) |

### Pitch Detection Method Comparison

| Method | Accuracy | Polyphony | Speed |
|---|---|---|---|
| **CQT + peak detection** *(current)* | ~70% | ✅ chords | Fast (CPU) |
| **basic-pitch (Spotify)** | ~90% | ✅ chords | Medium (CPU/GPU) |
| **CREPE** | ~95% | ❌ mono only | Slow |
| **piano-transcription (Kong 2021)** | ~95% | ✅ chords | Slow (GPU required) |

**Chosen approach:** Spotify's `basic-pitch` — best balance of accuracy, polyphony, and ease of integration.

---

### Step 3A — Replace CQT with basic-pitch (1–2 days) 🔴 High Impact
**Status:** ❌ TO BUILD — **Recommended next action**

Replace the CQT peak-picking core in `pitch_tracker.py` with Spotify's `basic-pitch` neural network. This is the single highest-ROI change: accuracy jumps from ~70% to ~90%, and note timestamps become available (required for 3B/3C).

```bash
conda activate project
pip install basic-pitch
```

**Key change in `pitch_tracker.py`:**
```python
from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022_MODEL_PATH

def detect_from_file(self, file_path):
    _, _, note_events = predict(file_path, ICASSP_2022_MODEL_PATH,
                                onset_threshold=0.5, minimum_note_length=58)
    return [{'note': ..., 'midi': e[2], 'start_time': e[0],
             'end_time': e[1], 'confidence': e[3]} for e in note_events]
```

No Streamlit UI changes needed — the interface already works with the returned dict format.

---

### Step 3B — Live Microphone Streaming (3–5 days) 🟡 Medium
**Status:** ❌ TO BUILD

Two sub-approaches in order of complexity:

**Approach 1 (Simpler, build first):** JavaScript `MediaRecorder` button → 5–10 second blob → Streamlit → basic-pitch analysis. No new Python packages required.

**Approach 2 (Full streaming):** `streamlit-webrtc` with `AudioProcessorBase` subclass. Buffers 0.5s audio chunks from the browser WebRTC stream and runs basic-pitch on each chunk.

```bash
pip install streamlit-webrtc av  # Approach 2 only
```

**New file:** `src/audio/realtime_processor.py`

---

### Step 3C — Score Following / Measure Alignment (2–4 weeks) 🟢 Advanced
**Status:** ❌ TO BUILD — *Stretch goal*

Uses Dynamic Time Warping (DTW) to automatically detect which measure the user is currently playing, even with tempo variations or mistakes.

```bash
pip install dtaidistance
```

**New file:** `src/audio/score_follower.py`

**What this enables:**
- Piano Roll auto-scrolls to current measure
- Real-time per-key correct/wrong highlights
- Timing feedback ("you were 20% too slow")

---

### UI Target (Practice Mode)

```
┌─────────────────────────────────────────────┐
│  🎤 Practice Mode                            │
│  Measure: [< 3 >]    [🔴 Record]            │
│                                              │
│  Expected:  C4  E4  G4  B4                  │
│             ✅   ✅   ❌   ✅                 │
│  You played: C4  E4  A4  B4                 │
│  ❌ G4 missing — you played A4 instead      │
└─────────────────────────────────────────────┘
```

**New components needed:**
- `src/ui/practice_mode.py` — practice session UI
- `src/audio/realtime_processor.py` — WebRTC audio processor (Step 3B)
- `src/audio/score_follower.py` — DTW alignment (Step 3C)

---

## Phase 4: Interactive Piano Roll + Practice Mode
**Status:** ✅ COMPLETED

### Features Implemented
- `parse_to_roll()` in `mxml_parser.py` — serializes score to flat JSON note list
- Canvas-based Piano Roll HTML component (`piano_roll_renderer.py`) — falling notes + 88-key keyboard
- Notes color-coded by pitch class; Play/Pause/Restart controls
- Practice Mode: upload WAV of a measure, compare detected notes vs. expected, show correct/missing/extra counts
- Cross-phase: Phase 3 pitch detection wired to compare against the loaded score

---

## Phase 5: Oemer Fine-Tuning (Future)
**Status:** 📋 PLANNED — Prerequisite: annotated dataset

### Goal
Fine-tune Oemer's two U-Net models (`seg_net`, `symbol_net`) on Vietnamese/complex piano sheet styles to push note accuracy from ~70% to ~85%+ on sheets like Mo and Vết Mưa.

### Accuracy Expectations

| Scenario | Note Accuracy |
|---|---|
| Current Oemer (pre-trained) | ~65–75% on complex sheets |
| After fine-tuning (50+ pages) | ~80–88% |
| Theoretical ceiling | ~92% |

### What Fine-Tuning Can Fix

| Problem | Example |
|---|---|
| Stacked 4-voice chord confusion | Mơ: chords mislabelled |
| Dense accidental clusters | Mơ: chromatic runs with 3 sharps |
| Compound time (6/8) segmentation | Vết Mưa: notes grouped wrong |
| Two-treble-staff layouts | Vết Mưa: unusual grand staff |
| Vietnamese publisher print styles | Ink weight differences |

### What It Cannot Fix
- ConvTranspose CUDA limitation (architectural, not learned)
- Processing speed (U-Net is inherently sequential)
- Cross-staff beaming (out of scope for Oemer's design)

### Implementation Phases

| Phase | Task | Time |
|---|---|---|
| 1 | Data collection — 30–50 (image, MusicXML) pairs | 2–3 weeks |
| 2 | `oemer_train` conda env (PyTorch + CUDA) | 2 hours |
| 3 | Data pipeline: MusicXML → PNG + pixel masks | 3–4 days |
| 4 | Fine-tune decoder layers only (freeze encoder) | 1–2 days GPU |
| 5 | Export fine-tuned weights back to ONNX | 4 hours |
| 6 | Evaluate with note-level F1 score | 1 day |
| **Total** | | **~4–5 weeks** |

### Data Sources
- [IMSLP](https://imslp.org) — public domain scores with PDF + MIDI
- [OpenScore](https://musescore.com/openscore) — MuseScore files for classical pieces
- MuseScore exports of your own sheets (best match for your print style)

> [!IMPORTANT]
> **Data annotation is 80% of the work.** If you don't have 30+ clean (image, MusicXML) pairs, fine-tuning will overfit to noise. The practical alternative right now is letting users manually correct notes in the Piano Roll UI — faster path to a usable product.

---

## Dependencies Reference

```
# Phase 1–2 (already installed in `project` env)
music21, langchain, qdrant-client, sentence-transformers, librosa

# Phase 2 — Oemer (installed in `oemer_env`)
oemer, onnxruntime-gpu==1.15.1, numpy<2

# Phase 3A
basic-pitch

# Phase 3B
streamlit-webrtc, av

# Phase 3C
dtaidistance

# Phase 5 (new `oemer_train` env)
torch, torchvision, albumentations, tensorboard
```

---

## Non-Goals

- No cloud API dependency (all local models)
- No MIDI hardware (acoustic piano only)
- No claim of production-grade real-time grading accuracy
- No custom OMR training without an annotated dataset

