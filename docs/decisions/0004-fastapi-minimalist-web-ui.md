# 0004 Replace Streamlit With FastAPI And Minimalist Vanilla Web UI

Date: 2026-11-28

## Status

Accepted

## Context

The initial Streamlit prototype (`src/app/main.py` + `components.html` iframe) suffered from full-script reruns and leaky `st.session_state` lifecycles:
- Clearing Sheet 1 (`×`) and selecting Sheet 2 rendered stale Piano Roll, Score Analysis, and RAG state from Sheet 1 because render blocks sat outside the submit branch and nothing purged `st.session_state`.
- Embedding `piano_roll.html` inside a sandboxed Streamlit iframe prevented clean two-way interaction (such as jumping the Piano Roll to a hardest/detected measure or highlighting Practice Mode notes directly on the keyboard).
- The visual layout relied on default Streamlit widgets and heavy emoji decoration rather than a clean, focused studio workspace.

## Decision

1. Replace Streamlit with a single-process **FastAPI + Uvicorn** backend (`src/app/main.py`) serving a static **HTML / CSS / Vanilla ES Module JavaScript** frontend (`src/ui/index.html`, `src/ui/styles.css`, `src/ui/js/`).
2. Centralize model/binary settings in `src/config.py` and expose `/api/models` alongside explicit score-session endpoints (`POST /api/score/process`, `GET /api/score/{session_id}/musicxml`, `DELETE /api/score/{session_id}`, `POST /api/practice/evaluate`, `POST /api/chat`).
3. Bind all UI state to an explicit `session_id`: clearing the current score (`×`) or starting a new upload immediately purges client state and deletes the previous backend session so stale data from an earlier sheet can never render.
4. Adopt a restrained 2026 minimalist SaaS design system with instant **Light / Dark** theme switching, monochrome Zinc/Slate surfaces, `1px` hairline borders, inline SVG icons, and a unified 2-region workspace (Primary Stage: Upload / Metrics / HiDPI Piano Roll / Practice Verification; Collapsible Right Panel: AI Tutor Chat & Score Analysis).

## Alternatives Considered

1. **Patching Streamlit `session_state`:** Fixes the immediate stale-sheet bug but retains full-page rerun overhead, iframe isolation around the Piano Roll, and constrained layout customization.
2. **FastAPI + React/Vite toolchain:** Strong component model, but introduces Node.js/`npm` build steps unnecessary for a focused single-page local studio.

## Consequences

Positive:

- Single Python command (`python src/app/main.py` or `Piano_AI.bat`) serves both API and UI with zero Node.js build step.
- Deterministic score lifecycle eliminates stale cross-sheet UI bugs.
- Direct JS integration between Score Analysis, Practice Verification, and the 88-key Piano Roll Canvas (seek to measure, keyboard note highlights, native `MediaRecorder` microphone capture).

Tradeoffs:

- Frontend DOM updates are managed explicitly in modular Vanilla JS (`src/ui/js/app.js`, `src/ui/js/piano_roll.js`) — keep state transitions centralized in one store object.
