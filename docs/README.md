# Documentation Map

Start with the smallest authoritative surface.

## Governance & Workflow

- `../AGENTS.md` (and `../CLAUDE.md`): agent entrypoint, authority boundaries, and cross-tool guardrails.
- `WORKFLOW.md`: request shape, planning, judgment, operation, validation, and completion.
- [`patterns/encoding-invariants.md`](patterns/encoding-invariants.md): turn accepted architecture, reliability, security, and quality rules into native mechanical validation.
- `templates/`: decision, execution-plan, runbook, and Harness-improvement templates.

## Pianora Product & Operations

- [`product/overview.md`](product/overview.md): product scope, user journey, implemented capabilities, and explicit non-goals.
- [`models.md`](models.md): complete inventory of AI models & engines across the pipeline, config overrides (`src/config.py`), and upgrade candidates.
- [`runbook.md`](runbook.md): Windows setup, Conda environments (`project` vs isolated `homr_env`), local services (`Audiveris`, `Ollama`), FastAPI & Modal startup commands, standalone scripts, and known operational gaps.
- [`decisions/README.md`](decisions/README.md): accepted architecture and technical decisions (`0001`–`0004`).
- [`plans/README.md`](plans/README.md): active and backlog execution plans for cross-session and cross-agent handoff.

## Codebase Map (`src/` & `deploy/`)

- `src/config.py`: centralized model names, thresholds, and portable binary/env resolution (`_resolve_default_homr_env_dir`).
- `src/app/`: `main.py` (FastAPI backend server, NDJSON/SSE streaming, practice API) and `session_store.py` (SQLite session history persistence).
- `src/ui/`: Minimalist SaaS web frontend (`index.html`, `styles.css`, `js/app.js`, `js/piano_roll.js`, `js/sheet_view.js`, `assets/app_icon.png`).
- `src/library/`: `catalog.py` (benchmark song library scanner, Page-1 thumbnail generator, Qdrant catalog retriever).
- `src/omr/`: Sheet music digitization & layout (`homr_runner.py` for Pro GPU mode, `audiveris_runner.py` for Fast CPU mode, `preprocessor.py`, `postprocessor.py`, `mxml_merge.py`, `pdf_utils.py`, `sheet_layout.py`, `compare_omr.py`, `clarity_runner.py`).
- `src/parser/mxml_parser.py`: `music21` parsing into unified RH/LH measure RAG chunks (`parse_to_rag_documents`) and flat Piano Roll note JSON (`parse_to_roll`).
- `src/analyzer/`: `difficulty_scorer.py` (6-metric 0–10 difficulty rating) and `practice_advisor.py` (hardest measures + multi-day practice schedule).
- `src/rag/`: `embeddings.py` (`intfloat/multilingual-e5-small` + in-memory Qdrant) and `chatbot.py` (LangChain hybrid RAG + repertoire suggestions over local Ollama).
- `src/audio/`: `pitch_tracker.py` (Spotify `basic-pitch` ONNX polyphonic detection + cleanup), `score_follower.py` (onset-clustered `librosa.sequence.dtw` & Cover harmonic grading), and `benchmark_audio.py`.
- `deploy/modal_app.py`: Modal scale-to-zero serverless deployment (`web_app` CPU + `HomrGpuWorker` T4 + `OllamaTutorWorker` T4).
- `notebooks/`: `generate_test_audio.py` (synthetic WAV generator) and `pitch_tracking_prototype.py` (earlier CQT + NMF research prototype).
- `data/`: Ignored local test/runtime/benchmark artifacts (`.gitignore`).
- `tests/`: Automated test suites (`test_app_and_helpers.py`, `test_history_and_modal.py`, `test_library_and_tutor.py`, `test_phase1_parser_rag.py`, `test_phase2_omr.py`, `test_phase3_audio.py`).
