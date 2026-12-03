# 0001 Local-First, Acoustic-Only Architecture

Date: 2026-07-28

## Status

Accepted

## Context

Acoustic piano learners often practice from printed/PDF sheet music without digital MIDI keyboards, and academic/personal local deployments benefit from running without paid external LLM APIs or persistent database lock issues on Windows.

Sources: [`../../README.md`](../../README.md), [`../../src/rag/embeddings.py`](../../src/rag/embeddings.py).

## Decision

1. Build the application as a local web workspace (`src/app/main.py` FastAPI server + `src/ui/` static frontend, see Decision `0004`) backed strictly by local open-source models:
   - Score parsing: `music21`
   - Embeddings: HuggingFace `all-MiniLM-L6-v2`
   - Vector store: `Qdrant` running in `:memory:` mode recreated per score upload (`src/rag/embeddings.py:19-25`)
   - LLM tutor: local `Ollama` via LangChain (`ChatOllama`)
2. Require zero MIDI hardware at every phase; all practice verification operates on acoustic microphone or recorded audio/video input.

## Alternatives Considered

1. **Cloud LLM/Vision APIs (GPT-4o / Gemini):** Rejected by project scope to keep inference local and zero-cost.
2. **Disk-persisted Qdrant (`data/vector_db`):** Replaced with `location=":memory:"` because local SQLite file locks caused crashes on Windows when uploading a second song in the same Streamlit session (`src/rag/embeddings.py:18`).
3. **MIDI input requirement:** Excluded by design so acoustic upright/grand piano players can use a plain microphone.

## Consequences

Positive:

- Runs offline for AI inference with no API keys or per-token cost.
- Recreating Qdrant in `:memory:` avoids cross-song contamination and Windows file-lock crashes.

Tradeoffs:

- Requires significant local resources (Ollama 7B model, `sentence-transformers`, `basic-pitch`, Audiveris/Oemer).
- `piano_roll.html` still fetches `Tone.js` and Salamander piano samples from public CDNs in the browser unless bundled locally later.

## Follow-Up

- Cache `HuggingFaceEmbeddings` and `basic-pitch` model loading via `@st.cache_resource` so re-uploads do not reload weights into RAM repeatedly.
