# Backlog Plan: Fine-Tuning Oemer for Complex Piano Sheets

Status: Backlog (deferred until 30–50+ clean `(image, MusicXML)` ground-truth pairs are available)

## Goal

Fine-tune Oemer's two U-Net models (`seg_net` for pixel segmentation, `symbol_net` for symbol bounding-box detection) on complex/Vietnamese piano sheet print styles to improve accuracy on stacked chords, dense accidental clusters, compound time signatures (`6/8`), and unconventional grand-staff layouts.

## Expected Scope & Limits

- **Fixable via fine-tuning:** stacked chord confusion, dense accidental clustering, `6/8` segmentation, pedal mark vs staccato confusion, two-treble-staff layouts, print weight differences.
- **Not fixable via fine-tuning:** ONNX/CUDA `ConvTranspose` asymmetric padding warnings, sequential U-Net runtime (2–3 min/page), blurry low-res smartphone photos, cross-staff beaming.
- **Accuracy expectations:** ~65–75% pre-trained on complex sheets → ~80–88% estimated after fine-tuning on 50+ pages (architecture ceiling ~92%).

## High-Level Phases (When Dataset Is Ready)

1. **Data Collection (2–3 weeks, bottleneck):** Collect 30–50+ clean `(PNG, MusicXML)` pairs (e.g. MuseScore exports, IMSLP, OpenScore, ASAP dataset).
2. **Training Environment (`oemer_train`):** Isolated Python 3.10 Conda env with PyTorch + CUDA, `oemer`, `opencv-python`, `albumentations`, `tensorboard`.
3. **Data Pipeline:** Render MusicXML to training-resolution PNG + per-pixel segmentation masks and symbol bounding boxes with light rotation/brightness/JPEG augmentations.
4. **Fine-Tuning:** Freeze encoder layers and fine-tune decoder blocks with Dice + Cross-Entropy loss to avoid catastrophic forgetting.
5. **ONNX Export & Integration:** Export fine-tuned weights back to ONNX (`seg_net/model.onnx`, `symbol_net/model.onnx`) inside `oemer_env`.
6. **Evaluation:** Measure note-level F1 score against ground-truth MusicXML via `music21`.

> Until a clean annotated dataset exists, prioritize manual note-correction UX in the Piano Roll / MusicXML flow instead of fine-tuning.
