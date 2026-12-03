# 0002 Dual-Engine OMR With Isolated Oemer Environment

Date: 2026-07-28

## Status

Accepted

## Context

Rule-based OMR (`Audiveris`) is fast on clean scores but struggles on complex layouts, whereas deep-learning OMR (`Oemer`) handles denser notation better at the cost of slower U-Net inference and strict Python/ONNX/NumPy version constraints (`Python 3.10`, `onnxruntime-gpu==1.15.1`, `numpy<2`) that conflict with the main `project` environment. In addition, neural networks degrade when fed aggressively binarized images that help rule-based OMR.

Sources: [`../../src/app/main.py`](../../src/app/main.py), [`../../src/omr/audiveris_runner.py`](../../src/omr/audiveris_runner.py), [`../../src/omr/oemer_runner.py`](../../src/omr/oemer_runner.py).

## Decision

1. Offer two isolated OMR engines in the UI (`HOMR · AI GPU` as default, and `Audiveris · Fast` as CPU fallback):
   - **HOMR (`src/omr/homr_runner.py`):** Runs in an isolated `homr_env` Conda environment (`python=3.11`, `homr[cuda]`, `onnxruntime-gpu`) with `--gpu force --no-title` in an isolated temp directory. Images are passed as clean RGB PNGs (with PDFs rasterized at 200 DPI via `src/omr/pdf_utils.py`). Evaluated at `0.972–1.000` Global F1 on 11/12 benchmark pieces (~10–15s/page on RTX 4060).
   - **Audiveris (`src/omr/audiveris_runner.py`):** Runs via Java CLI subprocess inside an isolated temp export directory (`-output aud_tmp`); images receive soft pastel highlight/watermark lifting and `LANCZOS` `8–18MP` normalization (`src/omr/preprocessor.py`).
2. Merge multi-page / multi-movement outputs sequentially via pure-XML [`mxml_merge.py`](../../src/omr/mxml_merge.py) and apply [`postprocessor.py`](../../src/omr/postprocessor.py) (replaces deprecated slower `OemerRunner`).

## Alternatives Considered

1. **Single Conda environment for everything:** Rejected due to `onnxruntime-gpu==1.15.1` / `numpy<2` conflicts with newer Python 3.13 packages in `project`.
2. **Clarity-OMR (`src/omr/clarity_runner.py`):** Evaluated offline via `src/omr/compare_omr.py`, not exposed in the production Streamlit pipeline.
3. **Training/fine-tuning OMR immediately:** Deferred until 30–50+ clean `(image, MusicXML)` ground-truth pairs exist ([`../plans/oemer-finetuning-backlog.md`](../plans/oemer-finetuning-backlog.md)).

## Consequences

Positive:

- Users can trade speed (`Audiveris`) for accuracy (`Oemer`) per score without dependency hell in the main app environment.

Tradeoffs:

- Requires maintaining two Conda environments and machine-specific binary paths (currently hardcoded in `oemer_runner.py`).
- Appending measures across pages with `combined_part.append(m)` currently leaves duplicate per-page `measure.number` values (`1, 2, ...` on page 2) that must be renumbered during merge.

## Follow-Up

- Resolve `homr_env` / Conda paths portably via environment variables and Conda prefix discovery in `src/config.py` (completed).
- Fix multi-page `measure.number` renumbering in `OemerRunner` and `AudiverisRunner`.
