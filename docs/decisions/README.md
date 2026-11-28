# Decisions

Decision records preserve lasting product, architecture, data ownership,
security, compatibility, and validation choices that future work must inherit.

Use `docs/templates/decision.md`. Task-local implementation choices remain in
the active execution plan and do not require a separate decision.

An installed consumer begins with no fabricated decisions. Add local decision
documents here as real choices are accepted, then index them in this file.

## Accepted Decisions

- [`0001-local-first-acoustic-architecture.md`](0001-local-first-acoustic-architecture.md): Local open-source stack, acoustic-only input, and in-memory Qdrant per upload.
- [`0002-dual-engine-omr-isolation.md`](0002-dual-engine-omr-isolation.md): Dual OMR engines (`Audiveris` Fast + isolated `Oemer` Pro) with engine-specific image preprocessing.
- [`0003-neural-pitch-tracking-and-dtw-alignment.md`](0003-neural-pitch-tracking-and-dtw-alignment.md): Spotify `basic-pitch` for polyphonic transcription and `librosa.sequence.dtw` for measure alignment.
- [`0004-fastapi-minimalist-web-ui.md`](0004-fastapi-minimalist-web-ui.md): Single-server FastAPI + Vanilla HTML/CSS/JS minimalist SaaS workspace replacing Streamlit.
