# Documentation Map

Start with the smallest authoritative surface.

## Governance & Workflow

- `../AGENTS.md` (and `../CLAUDE.md`): agent entrypoint, authority boundaries, and cross-tool guardrails.
- `WORKFLOW.md`: request shape, planning, judgment, operation, validation, and completion.
- [`patterns/encoding-invariants.md`](patterns/encoding-invariants.md): turn accepted architecture, reliability, security, and quality rules into native mechanical validation.
- `templates/`: decision, execution-plan, runbook, and Harness-improvement templates.

## Piano AI Product & Operations

- [`product/overview.md`](product/overview.md): product scope, user journey, implemented capabilities, and explicit non-goals.
- [`models.md`](models.md): complete inventory of AI models & engines across the pipeline, config overrides (`src/config.py`), and upgrade candidates.
- [`runbook.md`](runbook.md): Windows setup, Conda environments (`project` vs `oemer_env`), local services (`Audiveris`, `Ollama`), FastAPI startup commands, standalone scripts, and known operational gaps.
- [`decisions/README.md`](decisions/README.md): accepted architecture and technical decisions (`0001`–`0004`).
- [`plans/README.md`](plans/README.md): active and completed execution plans for cross-session and cross-agent handoff.

## Codebase Map (`src/`)

- `src/config.py`: centralized model names, thresholds, and external binary paths.
- `src/app/main.py`: FastAPI backend server & session API serving the static web UI.
- `src/ui/`: Minimalist SaaS web frontend (`index.html`, `styles.css`, `js/app.js`, `js/piano_roll.js`, `assets/app_icon.png`).
- `src/omr/`: Sheet music digitization (`audiveris_runner.py` for Fast mode, `oemer_runner.py` for Pro mode, `compare_omr.py` & `clarity_runner.py` for offline OMR benchmarking).
- `src/parser/mxml_parser.py`: `music21` parsing into measure-level RAG text chunks (`parse_to_chunks`) and flat Piano Roll note JSON (`parse_to_roll`).
- `src/analyzer/`: `difficulty_scorer.py` (6-metric 1–10 difficulty rating) and `practice_advisor.py` (hardest measures + multi-day practice schedule).
- `src/rag/`: `embeddings.py` (`all-MiniLM-L6-v2` + in-memory Qdrant) and `chatbot.py` (LangChain retrieval chain over local Ollama).
- `src/audio/`: `pitch_tracker.py` (Spotify `basic-pitch` polyphonic note + timestamp detection) and `score_follower.py` (`librosa.sequence.dtw` measure alignment).
- `notebooks/`: `generate_test_audio.py` (synthetic WAV generator) and `pitch_tracking_prototype.py` (earlier CQT + NMF research prototype and F1 benchmark).
- `data/`: Ignored local test/runtime artifacts (`piano_sheet/image/`, `piano_sheet/pdf/`, `piano_sheet/raw_musicxml/`, `audio/demo/`, `audio/test/`, `figures/`, `processed_abc/`, `vector_db/`).
- `tests/`: Automated test directory (currently empty — see active plan).

