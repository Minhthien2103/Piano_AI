# Phase 3: Real-Time Pitch Tracking — Implementation Plan

## Current State vs. Goal

### What you have now
The existing `PitchTracker` in [pitch_tracker.py](file:///d:/STUDY/BIN/CS/PROJECT/Piano_AI/src/audio/pitch_tracker.py):
- ✅ CQT-based offline detection — works on uploaded `.wav` files
- ✅ Harmonic overtone filtering
- ✅ Polyphonic chord detection (multiple notes simultaneously)
- ❌ **No real-time microphone input** — user must record → save → upload
- ❌ **No time-alignment** — detects which notes exist, not *when* they're played
- ❌ **No measure-by-measure tracking** — can't follow the user through the piece
- ❌ **No feedback on rhythm/timing** — only pitch correctness

### What "Real-Time Pitch Tracking" actually means
There are two meaningfully different interpretations:

| Mode | What it does | Difficulty |
|---|---|---|
| **A. Upload-and-Compare** *(current)* | Upload WAV → detect notes → compare to score measure | Already works |
| **B. Live Microphone Streaming** | Stream audio from mic → detect notes in real-time → highlight Piano Roll as you play | Medium |
| **C. Full Practice Alignment** | Stream mic + track which measure you're in + score-follow → show live feedback on Piano Roll | Hard |

---

## Option Comparison: Which Pitch Detection Method?

| Method | Accuracy | Polyphony | Speed | Your GPU? |
|---|---|---|---|---|
| **CQT + peak detection** *(current)* | ~70% | ✅ chords | Fast | ❌ CPU |
| **basic-pitch (Spotify)** | ~90% | ✅ chords | Medium | ✅ GPU-optional |
| **CREPE** | ~95% | ❌ monophonic only | Slow | ✅ GPU |
| **piano-transcription (Kong 2021)** | ~95% | ✅ chords | Slow | ✅ GPU required |

**Recommendation:** **Spotify's `basic-pitch`** — best balance of accuracy, polyphony support, and ease of integration. It's a small neural network that runs well on CPU too.

---

## Implementation Plan

### Phase 3A — Replace CQT with basic-pitch (1–2 days) 🔴 High Impact

> [!IMPORTANT]
> This is the single biggest accuracy improvement you can make right now, with minimal code changes.

The current CQT approach has ~70% accuracy. basic-pitch will get you to ~88-90% on clean piano recordings.

**Install:**
```bash
conda activate project
pip install basic-pitch
```

**New `pitch_tracker.py`** — replace the CQT core with basic-pitch:
```python
from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022_MODEL_PATH

class PitchTracker:
    def detect_from_file(self, file_path: str) -> list[dict]:
        model_output, midi_data, note_events = predict(
            file_path,
            ICASSP_2022_MODEL_PATH,
            onset_threshold=0.5,
            frame_threshold=0.3,
            minimum_note_length=58,   # ms — ignore very short ghost notes
        )
        results = []
        for note in note_events:
            pitch_midi = note[2]  # MIDI note number
            results.append({
                'note': midi_to_note_name(pitch_midi),
                'midi': pitch_midi,
                'start_time': note[0],  # seconds — NEW: we now have timing!
                'end_time': note[1],
                'confidence': note[3],
            })
        return results
```

**What this unlocks for free:**
- Note start/end timestamps (crucial for Phase 3B/3C)
- Velocity (how hard notes are pressed)
- Much better chord separation
- Works the same from the UI — no Streamlit changes needed

---

### Phase 3B — Live Microphone Streaming (3–5 days) 🟡 Medium Complexity

This is the jump from "upload a WAV" to "play directly and see feedback live."

**The challenge with Streamlit:** Streamlit reruns the whole script on every interaction, making true streaming difficult. Two approaches:

#### Approach 1: Browser-side recording (Recommended)
Use `streamlit-webrtc` to capture microphone audio directly in the browser, stream it to the backend Python process in chunks, and display results live.

```bash
pip install streamlit-webrtc av
```

**Architecture:**
```
Browser mic → WebRTC → streamlit-webrtc AudioProcessorBase
    → buffer 0.5s chunks → basic-pitch inference
    → detected notes → Streamlit live update → Piano Roll highlight
```

```python
# src/audio/realtime_processor.py
from streamlit_webrtc import webrtc_streamer, AudioProcessorBase
import av, numpy as np

class PianoAudioProcessor(AudioProcessorBase):
    def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
        audio = frame.to_ndarray().flatten().astype(np.float32)
        # Buffer 0.5 seconds, then run basic-pitch on the chunk
        self._buffer.extend(audio)
        if len(self._buffer) >= self.chunk_size:
            notes = self.tracker.detect_notes(np.array(self._buffer))
            st.session_state.live_notes = notes
            self._buffer = []
        return frame
```

#### Approach 2: Record-then-analyse (Simpler)
A "Record" button that captures 5–10 seconds of audio via the browser's MediaRecorder API (JavaScript), sends it to Streamlit as a blob, and analyses it. Less "real-time" but much simpler to build.

---

### Phase 3C — Score Following / Measure Alignment (1–2 weeks) 🟢 Advanced

This is the most impressive feature: the app automatically knows *which measure* you're currently playing, even if you play slowly or make mistakes.

**Technique: Dynamic Time Warping (DTW) score following**

```python
# Match detected note sequence against expected score sequence
from scipy.spatial.distance import cdist

def align_to_score(detected_notes, score_notes_by_measure):
    """
    Uses DTW to find which measure in the score best matches
    the currently detected notes, even with timing variations.
    """
    detected_pitches = [n['midi'] for n in detected_notes]
    
    best_measure = 1
    best_score = float('inf')
    
    for measure_num, expected in score_notes_by_measure.items():
        expected_pitches = [n['midi'] for n in expected]
        # Cost matrix: how different are the pitch sequences?
        cost = dtw_cost(detected_pitches, expected_pitches)
        if cost < best_score:
            best_score = cost
            best_measure = measure_num
    
    return best_measure
```

**What this enables:**
- Piano Roll auto-scrolls to the measure you're playing
- Real-time "correct / wrong" highlights appear on the piano keys
- Timing feedback: "You played measure 3 but it was 20% too fast"

---

## UI Upgrade Plan

Current Phase 3 UI is very bare. Here's what to build:

```
┌─────────────────────────────────────────────┐
│  🎤 Practice Mode                            │
│                                              │
│  Measure: [< 3 >]    [🔴 Record]            │
│                                              │
│  Expected:  C4  E4  G4  B4                  │
│             ✅   ✅   ❌   ✅                 │
│                                              │
│  You played: C4  E4  A4  B4                 │
│                                              │
│  ❌ G4 is missing — you played A4 instead   │
│  Hint: G is the 5th fret of the D string    │
└─────────────────────────────────────────────┘
```

**New components needed:**
- `src/ui/practice_mode.py` — the practice session UI component
- `src/audio/realtime_processor.py` — WebRTC audio processor
- Update `src/audio/pitch_tracker.py` — replace CQT with basic-pitch

---

## What's Already Done vs. What to Build

| Feature | Status | Where |
|---|---|---|
| Upload WAV → detect notes | ✅ Done | `pitch_tracker.py` + Phase 3 sidebar |
| Compare notes to score measure | ✅ Done | `main.py` Phase 3 section |
| Better accuracy (basic-pitch) | ❌ To build | Replace `pitch_tracker.py` |
| Live microphone input | ❌ To build | `realtime_processor.py` |
| Auto measure alignment | ❌ To build | New `score_follower.py` |
| Per-note visual feedback | ❌ To build | Update `piano_roll_renderer.js` |
| Timing/rhythm feedback | ❌ To build | `practice_advisor.py` extension |

---

## Recommended Build Order

```
Week 1: Phase 3A — Swap CQT → basic-pitch (2 days)
         + improve the existing upload-and-compare UI (1 day)

Week 2: Phase 3B — Live mic recording button (not full streaming)
         Approach 2 is fast: JS MediaRecorder → Streamlit blob → basic-pitch

Week 3-4: Phase 3B full streaming with streamlit-webrtc (if needed)

Month 2: Phase 3C — DTW score following (complex, skip if time is short)
```

> [!TIP]
> **Start with Phase 3A (basic-pitch swap).** It's a 2-day change that immediately makes the existing upload feature much more accurate, and it gives you note timestamps that everything else depends on.

---

## Dependencies to Install

```bash
conda activate project
pip install basic-pitch          # Phase 3A
pip install streamlit-webrtc av  # Phase 3B  
pip install dtaidistance         # Phase 3C (fast DTW)
```
