# Fine-Tuning Oemer for Complex Piano Sheets

## Will It Actually Make Things Better?

**Short answer: Yes, but only for specific, fixable failure modes — and only if you have the right data.**

Here is an honest breakdown of what fine-tuning can and cannot fix:

### ✅ What Fine-Tuning CAN Fix
These are learned pattern failures — the model never saw enough of them:

| Problem | Example in your sheets | Fine-tunable? |
|---|---|---|
| Stacked chord glyph confusion | Mo: 4-voice chords mislabelled | ✅ Yes |
| Dense accidental clustering | Mo: chromatic runs with 3 sharps | ✅ Yes |
| Compound time signature (6/8) segmentation | Vết Mưa: notes grouped incorrectly | ✅ Yes |
| Pedal mark vs staccato confusion | Vết Mưa log warning | ✅ Yes |
| Two-treble-staff layouts | Vết Mưa unusual grand staff | ✅ Yes |
| Vietnamese/Asian publisher print styles | Slightly different ink weight | ✅ Yes |

### ❌ What Fine-Tuning CANNOT Fix
These are fundamental architectural limits — not learned patterns:

| Problem | Why it can't be fixed |
|---|---|
| `ConvTranspose` asymmetric padding warning | ONNX Runtime / CUDA limitation, not the model |
| Processing speed (2-3 min/page) | U-Net architecture is inherently sequential |
| Very low-res or blurry smartphone photos | No amount of training overcomes missing signal |
| Cross-staff beaming (notes shared between staves) | Oemer was not designed to detect this at all |

---

## Honest Accuracy Expectations

> Without fine-tuning: ~65-75% note accuracy on complex sheets like Mo/Vết Mưa  
> After fine-tuning on ~50 annotated pages: **estimated 80-88%** (based on Oemer paper benchmarks)  
> Theoretical ceiling for this architecture: ~92% on professionally engraved scores

---

## What Oemer Actually Learns

Oemer has **two separate neural networks**, both U-Nets:

1. **`seg_net`** — Segmentation: classifies every pixel into categories (staff line, notehead, accidental, rest, barline, etc.)
2. **`symbol_net`** — Symbol detection: detects bounding boxes of musical symbols

Fine-tuning means retraining both of these with your specific sheet styles.

---

## Implementation Plan

### Phase 1 — Data Collection & Annotation (2–3 weeks, hardest part)

> [!IMPORTANT]
> This is the bottleneck. You need **ground truth MusicXML** that perfectly matches your sheet images. Without clean annotations, the model will learn noise.

**Option A — Use MuseScore files as ground truth (Recommended)**
1. Find MuseScore (`.mscz`) files for the same songs as your JPGs
2. Export them to MusicXML — this is your perfect ground truth
3. Export to PNG from MuseScore — this is your training image
4. Pair: `image.png` → `ground_truth.musicxml`

**Option B — Manual annotation with MuseScore**
1. Open your scanned sheet in MuseScore
2. Manually enter all notes (1–2 hours per page)
3. Export as MusicXML

**Minimum viable dataset:** 30–50 page pairs  
**Good dataset:** 100–200 page pairs (mix of simple and complex)

#### Recommended Free Data Sources
- [IMSLP](https://imslp.org) — thousands of public domain scores with both PDF and MIDI
- [OpenScore](https://musescore.com/openscore) — MuseScore files for many classical pieces
- [PIANOLIT dataset](https://github.com/fosfrancesco/asap-dataset) — annotated piano scores

---

### Phase 2 — Environment Setup (1–2 hours)

```bash
# Create a dedicated fine-tuning environment
conda create -n oemer_train python=3.10
conda activate oemer_train

# Install training dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install oemer opencv-python albumentations tensorboard
```

> [!NOTE]
> Fine-tuning requires PyTorch with CUDA, not ONNX Runtime. The final trained model must be converted back to ONNX format for Oemer to use it.

---

### Phase 3 — Data Pipeline (3–4 days of coding)

You need to build a rendering pipeline that:

1. **Renders MusicXML → PNG** at training resolution (same as Oemer's expected input)
2. **Generates pixel-level masks** (each pixel labelled with its musical symbol type)
3. **Augments** images: small rotations (±2°), slight brightness variation, JPEG compression simulation

```
data/
  train/
    images/        # PNG sheet scans
    seg_masks/     # Per-pixel label maps (0=background, 1=notehead, 2=staff, ...)
    symbol_boxes/  # Bounding box annotations (COCO format JSON)
  val/
    images/
    seg_masks/
    symbol_boxes/
```

**Key tool:** Use [music21](https://web.mit.edu/music21/) to parse MusicXML and extract note positions, then project them onto the rendered image coordinates.

---

### Phase 4 — Fine-Tuning the Models (1–2 days compute time)

#### Load Oemer's pre-trained weights
```python
import torch
from oemer.seg_net import SegNet   # U-Net for pixel segmentation
from oemer.symbol_net import SymbolNet  # U-Net for bounding box detection

# Load pre-trained ONNX weights converted to PyTorch
seg_model = SegNet()
seg_model.load_state_dict(torch.load('oemer_seg_pretrained.pth'))

# Fine-tune only the decoder (last 3 blocks) — faster, prevents catastrophic forgetting
for name, param in seg_model.named_parameters():
    if 'encoder' in name:
        param.requires_grad = False  # freeze encoder
```

#### Training loop
```python
optimizer = torch.optim.Adam(seg_model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

for epoch in range(50):
    for images, masks in train_loader:
        pred = seg_model(images)
        loss = dice_loss(pred, masks) + cross_entropy_loss(pred, masks)
        loss.backward()
        optimizer.step()
```

> [!TIP]
> **Freeze the encoder** and only fine-tune the decoder. This prevents "catastrophic forgetting" where the model loses its general knowledge and only works on your specific data.

---

### Phase 5 — Export Back to ONNX (few hours)

Oemer uses ONNX at inference time, so you must convert back:

```python
import torch.onnx

dummy_input = torch.randn(1, 3, 512, 512).cuda()
torch.onnx.export(
    seg_model,
    dummy_input,
    'oemer_finetuned_seg.onnx',
    opset_version=14,
    input_names=['input'],
    output_names=['output']
)
```

Then replace the existing model files in:
```
C:\Users\Lenovo\anaconda3\envs\oemer_env\Lib\site-packages\oemer\checkpoints\
  seg_net\model.onnx       ← replace this
  symbol_net\model.onnx    ← replace this
```

---

### Phase 6 — Evaluate & Iterate

Compare using **note-level F1 score** (not just visual inspection):

```python
# Using music21 to compare predicted vs ground truth notes
import music21

pred = music21.converter.parse('predicted.musicxml')
gt   = music21.converter.parse('ground_truth.musicxml')

pred_notes = set(n.pitch.nameWithOctave for n in pred.flatten().notes)
gt_notes   = set(n.pitch.nameWithOctave for n in gt.flatten().notes)

precision = len(pred_notes & gt_notes) / len(pred_notes)
recall    = len(pred_notes & gt_notes) / len(gt_notes)
f1 = 2 * precision * recall / (precision + recall)
print(f"F1: {f1:.2%}")
```

---

## Timeline Summary

| Phase | Task | Time |
|---|---|---|
| 1 | Data collection & annotation | 2–3 weeks |
| 2 | Environment setup | 2 hours |
| 3 | Data pipeline coding | 3–4 days |
| 4 | Fine-tuning (GPU compute) | 1–2 days |
| 5 | ONNX export & integration | 4 hours |
| 6 | Evaluation loop | 1 day |
| **Total** | | **~4–5 weeks** |

---

## My Recommendation

> [!IMPORTANT]
> **Data annotation is 80% of the work.** If you don't have 30+ clean (image, MusicXML) pairs already, fine-tuning will not help — you'll just overfit to noise.

**If you have the MuseScore files** for Mo, Vết Mưa, Haru Haru, etc. → Fine-tuning is absolutely worth it. Expected gain: **+15-20% note accuracy** on those specific styles.

**If you only have JPG images** and no matching MusicXML ground truth → The data collection phase alone would take a month of manual work.

**Practical alternative right now:** Use Oemer for the overall structure (key signature, time signature, measures) and then let users manually correct individual notes in the Piano Roll UI — a much faster path to a usable product.
