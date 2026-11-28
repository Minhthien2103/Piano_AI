# Execution Plan: Pipeline Stabilization & Phase 3 Practice Mode Completion

Date: 2026-11-28

## Status

Active

## Outcome

Stabilize known correctness/state bugs across OMR, parsing, grading, and Streamlit session handling, establish baseline automated tests in `tests/`, and improve acoustic Practice Mode score-following and feedback on real piano recordings.

## Context

- Product overview: [`../../product/overview.md`](../../product/overview.md)
- Runbook & environment boundaries: [`../../runbook.md`](../../runbook.md)
- Decisions: [`../../decisions/0001-local-first-acoustic-architecture.md`](../../decisions/0001-local-first-acoustic-architecture.md), [`../../decisions/0002-dual-engine-omr-isolation.md`](../../decisions/0002-dual-engine-omr-isolation.md), [`../../decisions/0003-neural-pitch-tracking-and-dtw-alignment.md`](../../decisions/0003-neural-pitch-tracking-and-dtw-alignment.md)
- Backlog reference: [`../oemer-finetuning-backlog.md`](../oemer-finetuning-backlog.md)

### Baseline Already Completed Before Resuming

- [x] Phase 1: `MusicXMLParser` + HuggingFace embeddings + in-memory `Qdrant` + local Ollama RAG tutor (`src/parser/`, `src/rag/`).
- [x] Phase 2: Dual-engine OMR (`AudiverisRunner` + isolated `OemerRunner`) + `DifficultyScorer` & `PracticeAdvisor` (`src/omr/`, `src/analyzer/`).
- [x] Phase 4: Interactive 88-key Canvas + `Tone.js` Piano Roll (`src/ui/`).
- [x] Phase 3A & initial 3C: Replaced CQT detector with Spotify `basic-pitch` (`src/audio/pitch_tracker.py`), added `streamlit-mic-recorder` + multi-format `pydub` conversion (`src/app/main.py`), and added initial iterative DTW `ScoreFollower` (`src/audio/score_follower.py`).

## Scope

In scope:

- Milestone 1 — Bugfixes, repo hygiene, dependency sync, and unit tests.
- Milestone 2 — Polyphonic score-following accuracy (tested on `data/audio/Haru_haru_*`) + visual Practice Mode feedback.
- Milestone 3 — Chosen next feature track (live mic streaming, UI OMR note correction, or multi-turn RAG improvements).

Out of scope:

- Oemer U-Net fine-tuning ([`../oemer-finetuning-backlog.md`](../oemer-finetuning-backlog.md)) until 30–50+ paired `(image, MusicXML)` ground-truth pages are collected.
- Cloud APIs or MIDI hardware dependencies.

## Approach

### Milestone 1: Stabilize Current Pipeline & Repo Hygiene
1. **Pitch comparison fix (`src/app/main.py`):** Compare expected vs. detected notes by integer `midi` (mapping back to readable note names only for display) instead of string `note` names (`music21` `-` flats vs `librosa` Unicode `♯`).
2. **Streamlit state & error handling (`src/app/main.py`):**
   - Replace `practice_audio.read()` with `.getvalue()` and deduplicate audio runs by file/recording ID so chatting in RAG does not re-trigger or crash Practice Mode with empty bytes.
   - Stop displaying `Auto-detected Measure 1` / grading metrics when audio conversion or pitch detection throws an exception.
   - Include `omr_engine` in `final_processed_file` cache key so switching between `Fast (Audiveris)` and `Pro (Oemer)` re-runs OMR on submit.
   - Align or merge the standalone `Phase 3: Real-Time Pitch (Beta)` view with `Final Pipeline` (`pydub` conversion + cap column count instead of `st.columns(len(detected))`).
3. **OMR & Parser correctness (`src/omr/`, `src/parser/`, `src/analyzer/`):**
   - Renumber `measure.number` sequentially when merging multi-page Oemer or multi-movement Audiveris scores, and clean up per-page `*_oemer.musicxml` intermediates.
   - Handle polyphonic `<voice>` streams inside measures in `MusicXMLParser` (`measure.flatten().notesAndRests`).
   - Fix `DifficultyScorer._note_density` returning after the first part only (ignoring Left Hand) and avoid parsing the same MusicXML 4 times in `display_score_analysis`.
4. **Performance caching & config hygiene:**
   - Cache `DocumentEmbedder` / `PitchTracker` model loads with `@st.cache_resource`.
   - Sync `requirements.txt`, fix syntax error in `setup_oemer.bat`, configurable env paths, reconcile `qwen2.5:7b` vs `llama3` in docs, and update `data/test_audio` references to `data/audio/test` in `pitch_tracker.py` & `notebooks/`.
5. **Baseline automated tests (`tests/`):** Add unit tests covering `MusicXMLParser`, `DifficultyScorer`, `ScoreFollower`, and MIDI-based note comparison.

### Milestone 2: Upgrade Score Following & Practice Feedback
1. Benchmark `PitchTracker` + `ScoreFollower` against real acoustic piano clips in `data/audio/demo/` (`Haru_haru_1.m4a`..`4.m4a`, `Haru_Haru_m1.mp4`) paired with `data/piano_sheet/raw_musicxml/haru_haru_1_*.musicxml`.
2. Replace 1D flattened MIDI sequence DTW in `ScoreFollower` with onset-grouped / frame-level multi-pitch or chroma alignment + a minimum confidence threshold for unmatched clips.
3. Connect Practice Mode results to the Piano Roll UI (jump/highlight target measure and color-code correct/missing/extra notes).

### Milestone 3: Next Feature Track (Requires User Selection)
- **Option A:** Continuous/chunked microphone streaming (`streamlit-webrtc` or lightweight WebSocket backend).
- **Option B:** Interactive OMR error correction (octave toggle / note edit before practice).
- **Option C:** Multi-turn conversational memory and measure-metadata filtering in RAG Tutor.

## Risks And Recovery

- **Environment drift:** `requirements.txt` currently omits several active imports; test changes inside the existing `project` Conda environment before modifying package pins.
- **Recovery:** Each milestone should land as focused commits on `real-time-pitch-tracking` (or feature branches) so regressions can be reverted cleanly without affecting Harness docs.

## Progress

- [x] Install `repository-harness` core (`0.1.10`) and verify with `harness.exe doctor`.
- [x] Backfill `AGENTS.md`, `CLAUDE.md`, `docs/README.md`, `docs/product/overview.md`, `docs/runbook.md`, `docs/decisions/0001..0003`, and this active plan.
- [x] Remove untracked `src/omr/Clarity-OMR/` clone, archive/remove legacy root `.md` files (preserving Phase 5 fine-tuning plan in `docs/plans/oemer-finetuning-backlog.md`), and move `raw_musicxml` under `data/piano_sheet/raw_musicxml/`.
- [ ] Complete Milestone 1 bugfixes and `tests/` suite.
- [ ] Complete Milestone 2 score-following upgrade & real-audio benchmark.
- [ ] Choose and execute Milestone 3 track.

## Decisions

- 2026-11-28: Removed untracked `src/omr/Clarity-OMR/` and redundant root planning `.md` files after migrating Phase 5 notes into `docs/plans/oemer-finetuning-backlog.md`; moved `data/raw_musicxml/` under `data/piano_sheet/raw_musicxml/` and updated `src/` references.

## Validation

- Focused proof: `pytest tests/` (to be added in Milestone 1) + offline evaluation scripts in `docs/runbook.md`.
- Integration or end-to-end proof: Run `streamlit run src/app/main.py` in `project` env and exercise upload → Piano Roll → Practice Mode → RAG chat.
- Repository-required checks: `.\scripts\bin\harness.exe status` and `.\scripts\bin\harness.exe doctor`.

## Result

Pending implementation.
