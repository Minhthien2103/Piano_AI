# 0003 Neural Pitch Tracking (`basic-pitch`) And Iterative DTW Alignment

Date: 2026-11-28

## Status

Accepted

## Context

The initial CQT + peak-picking / NMF prototype (`notebooks/pitch_tracking_prototype.py`) lacked note onset/offset timestamps and had limited polyphonic chord accuracy (~70%). When Dynamic Time Warping score following was introduced (`src/audio/score_follower.py`), `fastdtw` also triggered Python `RecursionError` on longer note sequences.

Sources: [`../../src/audio/pitch_tracker.py`](../../src/audio/pitch_tracker.py), [`../../src/audio/score_follower.py`](../../src/audio/score_follower.py), [`../../data/audio/test/basic_pitch_report.txt`](../../data/audio/test/basic_pitch_report.txt).

## Decision

1. Use Spotify's `basic-pitch` (`ICASSP_2022_MODEL_PATH`) in `PitchTracker` (`src/audio/pitch_tracker.py`) to extract polyphonic note events (`midi`, `note`, `freq`, `confidence`, `start_time`, `end_time`).
2. Accept multi-format audio/video uploads (`.wav`, `.mp3`, `.m4a`, `.mp4`, `.ogg`, `.flac`) and browser recordings (`streamlit-mic-recorder`), converting inputs to temporary `.wav` via `pydub.AudioSegment` before inference (`src/app/main.py:267-305`).
3. Use `librosa.sequence.dtw` (iterative C/NumPy implementation) instead of `fastdtw` in `ScoreFollower.find_target_measure` (`src/audio/score_follower.py:51-62`), normalizing cumulative distance by warp-path length.

## Alternatives Considered

1. **CQT + peak detection / NMF (`notebooks/pitch_tracking_prototype.py`):** Kept as a research benchmark only; superseded in the app by `basic-pitch`.
2. **CREPE:** Rejected because it is monophonic only (cannot detect piano chords).
3. **`fastdtw`:** Replaced due to `RecursionError` on longer sequences.

## Consequences

Positive:

- Accurate polyphonic chord and sequential note detection with timestamps on synthetic audio tests (`data/audio/test/`) without requiring a dedicated GPU.
- Iterative `librosa.sequence.dtw` avoids recursion crashes and requires no extra dependency beyond `librosa`.

Tradeoffs:

- **Important invariant for comparisons:** `music21` formats flats with `-` (e.g. `B-3`) while `librosa.midi_to_note` outputs sharps with Unicode `♯` by default (e.g. `C♯4`). Any pitch comparison between score and audio must compare integer `midi` numbers, not raw note strings.
- Flattening simultaneous chord notes into a 1D MIDI pitch vector makes `ScoreFollower` sensitive to onset jitter within chords and octave jumps.

## Follow-Up

- Switch Practice Mode grading in `src/app/main.py` from string note names to integer `midi` numbers.
- Upgrade `ScoreFollower` from 1D pitch DTW to onset-grouped / chroma / multi-pitch frame alignment and benchmark on real recordings in `data/audio/demo/`.
