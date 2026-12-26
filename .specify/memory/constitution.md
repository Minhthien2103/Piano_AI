# Pianora Constitution (Spec Kit)

> **Single Source of Truth:** This file does **not** duplicate repository guardrails, architecture decisions, or environment runbooks. Always consult the authoritative files linked below.

## Authoritative References

- **Entrypoint & Technical Guardrails:** [`../../AGENTS.md`](../../AGENTS.md)
- **Repository Workflow & Invariants:** [`../../docs/WORKFLOW.md`](../../docs/WORKFLOW.md) and [`../../docs/patterns/encoding-invariants.md`](../../docs/patterns/encoding-invariants.md)
- **Product Scope & Non-Goals:** [`../../docs/product/overview.md`](../../docs/product/overview.md)
- **Architecture Decisions (ADRs):** [`../../docs/decisions/README.md`](../../docs/decisions/README.md) (`0001`–`0004`)
- **Models & Config Overrides:** [`../../docs/models.md`](../../docs/models.md) and [`../../src/config.py`](../../src/config.py)
- **Operations & Conda Environments:** [`../../docs/runbook.md`](../../docs/runbook.md)

## Core Spec Kit Principles (Aligned With Repository Guardrails)

### I. Local-First & Acoustic-Only
All features must stay local-first and acoustic-only (no external paid LLM APIs, no MIDI hardware requirement). See ADR `0001`.

### II. Isolated Environments & Clean Engine Boundaries
Preserve isolation between the main `project` Conda environment and the GPU OMR environment (`homr_env`), and keep clean RGB input for Transformer OMR (`Audiveris` preprocessing stays isolated). See ADR `0002` and `docs/runbook.md`.

### III. Integer MIDI Pitch Truth & Iterative DTW
Compare pitches between `music21` scores and `basic-pitch` detections using integer MIDI note numbers (`midi`), never formatted note strings, and keep iterative `librosa.sequence.dtw` in `src/audio/score_follower.py`. See ADR `0003`.

### IV. Mode Isolation & Backward Compatibility
New practice/learning modes must not silently alter behavior of existing batch audio grading or unrelated pipelines unless explicitly specified and approved.

### V. Executable Verification Before Completion
Every acceptance criterion (`AC`) in a feature spec must map to executable or observable proof (focused `unittest` suite, `src/audio/benchmark_audio.py`, `src/omr/compare_omr.py`, or real UI check). Do not mark tasks done without running the check.

## Coexistence Rules (Spec Kit × Repository Harness)

To prevent duplicate state and context dilution:

1. **Task Sizing / Routing:**
   - **Small bugfixes, copy/UI tweaks, bounded changes:** Follow *Bounded Change* in `docs/WORKFLOW.md` (no Spec Kit folder required).
   - **New features or breaking contract changes:** Run Spec Kit (`/speckit-specify` → `/speckit-clarify` → `/speckit-plan` → `/speckit-tasks` → `/speckit-implement`).
2. **One Task Tracker Per Feature:**
   - When a feature runs through Spec Kit, `specs/<feature>/tasks.md` is the **only** active task tracker for that feature. Do **not** create a duplicate plan file in `docs/plans/active/`.
   - Use `docs/plans/active/` only for cross-cutting maintenance, migrations, or multi-session work not managed by Spec Kit.
3. **Promote Lasting Decisions:**
   - Keep task-local design details in `specs/<feature>/plan.md`. Promote durable architecture or policy decisions into `docs/decisions/`.
4. **Harness Boundary:**
   - Never modify the `<!-- HARNESS:BEGIN --> ... <!-- HARNESS:END -->` block in `AGENTS.md` from Spec Kit workflows.

## Governance

- Changes to core principles above require updating the authoritative ADR/doc first, then amending this constitution if links or coexistence rules change.
- Run `/speckit-clarify` whenever product policy, thresholds, or UX tradeoffs are ambiguous before writing `plan.md` or editing `src/`.

**Version**: 1.0.0 | **Ratified**: 2026-12-26 | **Last Amended**: 2026-12-26
