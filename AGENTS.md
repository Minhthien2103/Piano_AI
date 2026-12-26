# Agent Instructions

<!-- HARNESS:BEGIN -->
## Harness

Start with the requested outcome and use the repository as the system of record.
Read `docs/WORKFLOW.md` and only relevant product, design, plan, code, and
validation material.

- Answers, explanations, reviews, diagnoses, plans, and status reports are
  read-only. Inspect only what is needed; change nothing.
- For a bounded change, inspect affected behavior and proof, implement, and
  validate. No control-plane operation is required.
- Use one `docs/plans/active/` file when work spans sessions, coordinates
  contributors, has dependencies, or needs recovery. Move it to
  `docs/plans/completed/` only after validation.
- Before editing, identify repository authority for each new externally
  observable policy. If materially different choices remain open, stop before
  edits; configurable defaults are not authority.
- For architecture, reliability, security, or quality invariant work, read
  `docs/patterns/encoding-invariants.md` and enforce only accepted rules.
- Report reusable agent friction. Change guidance, tools, runbooks, or validation
  for that purpose only when explicitly asked to use `$improve-harness`.
- Also pause when product intent remains ambiguous, recovery is difficult,
  validation is weakened, or authority is insufficient.
- Claim completion only with executable or observable evidence. Report outcome,
  changes, validation, and unresolved risks.

Harness has no task database or orchestration lifecycle. Use repository plans
and behavior-level proof; do not create parallel control-plane state.
<!-- HARNESS:END -->

## Pianora — Repository Context

- **Navigation Map:** Start at `docs/README.md` for architecture, product docs, model registry (`docs/models.md`), decisions, and active plans.
- **Operations & Environments:** Read `docs/runbook.md` before running commands. This Windows workspace uses two separate Conda environments (`project` for the FastAPI web app, RAG, and audio; `oemer_env` isolated for Oemer ONNX/CuDNN inference) plus local binaries (`Audiveris`, `Ollama`). Do not merge `oemer_env` packages into `project`.
- **Active Work:** Check `docs/plans/active/phase3-pitch-tracking-and-stabilization.md` before starting multi-step feature or bugfix work, and update its progress/decisions before handing off to another coding tool.
- **Technical Guardrails (from `docs/decisions/`):**
  - Keep everything local-first and acoustic-only (no external paid LLM APIs, no MIDI hardware requirement).
  - Feed clean RGB images to Oemer (no binarization/contrast hacking); image enhancement applies only to the Audiveris path.
  - Compare pitches between `music21` scores and `basic-pitch` audio detections using integer MIDI note numbers (`midi`), not note-name strings (`music21` uses `-` for flats while `librosa.midi_to_note` outputs sharps with Unicode `♯` by default).
  - Use iterative `librosa.sequence.dtw` in `src/audio/score_follower.py` rather than `fastdtw` (which hits `RecursionError` on longer sequences).
- **Spec-Driven Workflow (GitHub Spec Kit):**
  - Spec Kit is initialized under `.specify/` with Antigravity skills in `.agents/skills/speckit-*` (`--script py`). Its constitution (`.specify/memory/constitution.md`) links back here and to `docs/decisions/` as the single source of truth.
  - Use Spec Kit (`/speckit-specify` → `/speckit-clarify` → `/speckit-plan` → `/speckit-tasks` → `/speckit-implement`) for new features or major contract changes, keeping `specs/<feature>/tasks.md` as the sole tracker (do not duplicate into `docs/plans/active/`). Small bugfixes/tweaks stay as Harness *Bounded Changes*.
