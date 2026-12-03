# Execution Plan: UI Modernization, Pipeline Stabilization & Model Upgrades

Date: 2026-11-28

## Status

Active

## Outcome

Replace Streamlit with a minimalist 2026 SaaS HTML/CSS/JS + FastAPI workspace (fixing stale cross-sheet state and MIDI pitch grading), document and centralize all pipeline models (`src/config.py`, `docs/models.md`), and iteratively refine parser, OMR, RAG, and score-following models.

## Context

- Product overview: [`../../product/overview.md`](../../product/overview.md)
- Model registry: [`../../models.md`](../../models.md)
- Runbook: [`../../runbook.md`](../../runbook.md)
- Decisions: [`../../decisions/0001-local-first-acoustic-architecture.md`](../../decisions/0001-local-first-acoustic-architecture.md), [`../../decisions/0002-dual-engine-omr-isolation.md`](../../decisions/0002-dual-engine-omr-isolation.md), [`../../decisions/0003-neural-pitch-tracking-and-dtw-alignment.md`](../../decisions/0003-neural-pitch-tracking-and-dtw-alignment.md), [`../../decisions/0004-fastapi-minimalist-web-ui.md`](../../decisions/0004-fastapi-minimalist-web-ui.md)

## Scope

In scope:

- **Milestone 1 (Completed):** Replace Streamlit with FastAPI + minimalist Light/Dark HTML/CSS/JS workspace, explicit `session_id` reset on sheet close/replace, integer MIDI grading, multi-page OMR measure renumbering, full-score note density fix, centralized `src/config.py` + `docs/models.md`, and API/session unit tests.
- **Milestone 2 (Completed):** Parser `<voice>` flattening + iterative model upgrades (E5 RAG + Song Library catalog, polyphonic onset-grouped `ScoreFollower`, Cover harmonic LH grading, synced Sheet Music drawer, Modal scale-to-zero deployment).
- **Milestone 3 (Next):** Wait-to-Play Learning Mode (low-latency real-time note detection pausing Piano Roll playback until expected pitch/chord is heard) or interactive OMR note editing on the Piano Roll.

Out of scope:

- Oemer U-Net fine-tuning ([`../oemer-finetuning-backlog.md`](../oemer-finetuning-backlog.md)) until 30–50+ paired `(image, MusicXML)` ground-truth pages exist.

## Risks And Recovery

- **Conda environment sync:** Run `pip install -r requirements.txt` inside the `project` Conda environment so `fastapi`, `uvicorn`, and `python-multipart` are available alongside `music21`, `langchain`, and `basic-pitch`.

## Progress

- [x] Install `repository-harness` core (`0.1.10`) and move `raw_musicxml` under `data/piano_sheet/raw_musicxml/`.
- [x] Centralize pipeline model configuration in `src/config.py` and document full model inventory in `docs/models.md`.
- [x] Replace Streamlit with FastAPI (`src/app/main.py`) + minimalist Light/Dark HTML/CSS/JS workspace (`src/ui/`), eliminating stale Sheet 1 -> Sheet 2 state bugs and switching Practice grading to integer MIDI numbers.
- [x] Fix multi-page OMR measure renumbering (lossless pure-XML merger `mxml_merge.py`), `DifficultyScorer._note_density` multi-part aggregation, `setup_oemer.bat` syntax, and add unit tests in `tests/`.
- [x] Phase 1 Upgrade: Flatten polyphonic `<voice>` streams in `MusicXMLParser`, unify RH/LH measure chunks with rhythmic durations and Global Score Summary, add Hybrid Measure+Semantic retrieval, switch embeddings to `intfloat/multilingual-e5-small`, and add live token streaming for Ollama chat.
- [x] Phase 2 Upgrade (Steps 2.1–2.5): Multi-metric OMR benchmark with DP measure alignment & Global Bag F1 (`src/omr/compare_omr.py`), soft Audiveris image preprocessing (`src/omr/preprocessor.py`), MusicXML post-processing with opening G-clef guard (`src/omr/postprocessor.py`), Transformer CUDA GPU OMR (`src/omr/homr_runner.py`, default in UI via Gemini-style model picker + live ETA countdown), and removal of deprecated slow Oemer runner.
- [x] UI Hand Colors & Multi-Voice Synth: Preserve LH purple across falling bars and keyboard keys (`src/ui/js/piano_roll.js`), add header sound dropdown (`SplendidGrandPiano`, `bright_acoustic_piano`, `ElectricPiano` CP80) with live 2-system *Cause I Love You* GT demo (`/api/demo/piano-sample`).
- [x] Phase 3 Stage 1 (Pitch Cleanup + Polyphonic Score Alignment): Sustained buffer-split merge & harmonic overtone filter (`src/audio/pitch_tracker.py`), 1–32 measure adaptive onset-cluster DTW with `<60ms` fast-run tolerance, rejection threshold, and boundary pickup/carry-over downbeat absorption (`src/audio/score_follower.py`), visual Piano Roll grading overlay + RH/LH/Both Gemini-style practice dropdown & dry non-pedal tip (`src/app/main.py`, `src/ui/`), and automated audio benchmark (`src/audio/benchmark_audio.py`, `tests/test_phase3_audio.py`).
- [x] Synchronized Dual-Mode Sheet Music Tab & Vertical Icon Rail: Added `"Bản nhạc"` drawer (`src/omr/sheet_layout.py`, `src/ui/js/sheet_view.js`, `src/app/main.py`, `src/ui/`) with original uploaded sheet pages (`Ảnh gốc`) + OSMD vector MusicXML engraving (`Khuông nhạc số`), 60fps beat-synced playhead bar, click-to-seek, horizontal drag-to-resize drawer, and smooth Gemini-style vertical icon rail.
- [x] Cover / Free-Accompaniment Practice Grading (`Đệm tự do · Cover`): Added harmonic pitch-class chord evaluation for Left-Hand accompaniment alongside strict MIDI Right-Hand melody grading (`ScoreFollower.grade_region(..., accompaniment_mode="harmonic")`), melody-anchored 1–160 measure window detection, and automatic opposite-hand register filtering when practicing RH/LH individually on two-hand recordings.
- [x] Phase 3 Stage 2 (Song Library Storefront + Repertoire-Aware AI Tutor): Added automatic benchmark scanner & incremental catalog (`src/library/catalog.py`, `data/piano_sheet/library_catalog.json`), Page-1 PDF sheet cover thumbnails, dedicated Qdrant `song_library_catalog` retriever, e-commerce Storefront Market window (`#market-view` with hover `▶ Tập ngay` CTA & `Cập nhật kho`), and unlocked no-sheet AI Tutor chat with inline one-click song pills (`tests/test_library_and_tutor.py`).
- [x] Stage 1 Serverless Deployment: Deployed scale-to-zero architecture (`deploy/modal_app.py`: Web CPU + `HomrGpuWorker` T4 + `OllamaTutorWorker` T4 + SQLite `modal.Volume`).
- [ ] Verify `pip install -r requirements.txt` inside `project` Conda env and benchmark `data/audio/demo/Haru_haru*` + fresh real-piano clips end-to-end (`python src/audio/benchmark_audio.py --live-wav --demo-haru`).

## Decisions

- 2026-11-28: Adopted single-server FastAPI + Vanilla ES Module HTML/CSS/JS (`0004-fastapi-minimalist-web-ui.md`) with Light/Dark neutral Zinc theme and 2-region layout (Stage + Collapsible Side Panel).

## Validation

- Focused proof: `python -m unittest discover -s tests -v` + live FastAPI HTTP probe against `/`, `/api/health`, `/api/models`, and `/api/score/{id}`.
- Repository-required checks: `.\scripts\bin\harness.exe status` and `.\scripts\bin\harness.exe doctor`.

## Result

Phase 1 (Hybrid RAG), Phase 2 (HOMR GPU + Preprocessor/Postprocessor + 12-song Benchmark), UI Multi-Voice Synth (`smplr`), and Phase 3 Stage 1 (Pitch Cleanup + Polyphonic 1–4 Measure ScoreFollower + Hand Selector) are implemented and unit-tested; ready for Stage 2 (Built-in Score Library + Library-Aware Tutor Suggestions).
