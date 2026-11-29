"""Targeted sheet-music image preprocessing for Audiveris OMR.

NOTE (per docs/decisions & AGENTS.md):
- Image cleanup / enhancement applies strictly to the Audiveris path.
- Oemer receives clean RGB PNG inputs without contrast/binarization manipulation.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance

MIN_PIXELS = 4_000_000
TARGET_UPSCALE_PIXELS = 8_000_000
MAX_PIXELS = 18_000_000


def strip_highlights_and_watermarks(image: Image.Image) -> Image.Image:
    """
    Gently removes pastel highlight boxes (e.g. MuseScore pink/blue/yellow selection frames
    like `Vet_mua_1.png` M6 and `Vet_mua_3.png` M78) and light-gray watermarks (e.g. phone/TikTok
    `@...` overlays) using a smooth tonal ramp so anti-aliased noteheads, stems, and tiny
    staccato dots are never harsh-clipped or split into artifact dots.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    luma = 0.299 * r + 0.587 * g + 0.114 * b
    c_min = np.minimum(np.minimum(r, g), b)
    c_max = np.maximum(np.maximum(r, g), b)
    chroma = c_max - c_min

    # Pastel selection boxes / highlighted measure frames have high brightness + color cast
    is_pastel_highlight = (c_min >= 192.0) & (chroma >= 6.0)

    # Mild black-point correction ONLY on genuinely faded/washed-out gray scans (where even the darkest 1% > 32)
    dark_p1 = float(np.percentile(luma, 1))
    cleaned_luma = luma.copy()
    if 32.0 < dark_p1 < 115.0:
        black_floor = min(dark_p1 * 0.45, 28.0)
        gain = min(215.0 / max(215.0 - black_floor, 1.0), 1.18)
        cleaned_luma = np.clip((cleaned_luma - black_floor) * gain, 0.0, 255.0)

    # Smooth soft-knee fade for light-gray watermarks/JPEG halos [204..224 -> 204..255]
    # Keeps ink <= 204 smoothly anti-aliased without a hard step cliff.
    fade = np.clip((cleaned_luma - 204.0) / 20.0, 0.0, 1.0)
    cleaned_luma = cleaned_luma + fade * (255.0 - cleaned_luma)
    cleaned_luma = np.where(is_pastel_highlight, 255.0, cleaned_luma)

    out_u8 = np.clip(cleaned_luma, 0.0, 255.0).astype(np.uint8)
    out_rgb = np.stack([out_u8, out_u8, out_u8], axis=-1)
    return Image.fromarray(out_rgb, mode="RGB")


def preprocess_for_audiveris(image: Image.Image) -> Image.Image:
    """
    Gentle preprocessing pipeline for Audiveris sheet images:
      1. Smoothly lift pastel highlights & light watermarks while preserving soft anti-aliased note/dot edges.
      2. Apply mild contrast (`1.06`) without artificial edge sharpening halos (which can split staccato dots).
      3. Normalize image resolution into Audiveris's sweet spot (8–18 MP, upscaling small PNGs with LANCZOS).
    """
    cleaned = strip_highlights_and_watermarks(image)
    cleaned = ImageEnhance.Contrast(cleaned).enhance(1.06)

    pixels = cleaned.width * cleaned.height
    if pixels > MAX_PIXELS:
        scale = (MAX_PIXELS / pixels) ** 0.5
        cleaned = cleaned.resize(
            (max(1, int(cleaned.width * scale)), max(1, int(cleaned.height * scale))),
            Image.Resampling.LANCZOS,
        )
    elif pixels < MIN_PIXELS:
        scale = (TARGET_UPSCALE_PIXELS / max(pixels, 1)) ** 0.5
        cleaned = cleaned.resize(
            (max(1, int(cleaned.width * scale)), max(1, int(cleaned.height * scale))),
            Image.Resampling.LANCZOS,
        )

    return cleaned
