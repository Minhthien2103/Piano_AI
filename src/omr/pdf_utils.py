"""PDF-to-PNG rasterization helper using available local backends without requiring Poppler.

Tries in order: PyMuPDF (`fitz`), `pypdfium2`, `pdf2image`, then isolated `homr_env` (`pypdfium2`).
"""

from __future__ import annotations

import os
import subprocess

from src.config import OMR_HOMR_ENV_DIR


def render_pdf_to_pngs(pdf_path: str, out_dir: str, stem: str, dpi: int = 200) -> list[str]:
    """Converts all pages of `pdf_path` to PNG files inside `out_dir` and returns ordered paths."""
    os.makedirs(out_dir, exist_ok=True)
    abs_pdf = os.path.abspath(pdf_path)

    # 1. PyMuPDF (`fitz` / `pymupdf`) — note PyPI has an unrelated `fitz` stub without `.open`
    try:
        import fitz  # type: ignore

        if hasattr(fitz, "open"):
            doc = fitz.open(abs_pdf)
            paths: list[str] = []
            try:
                for idx, page in enumerate(doc, start=1):
                    pix = page.get_pixmap(dpi=dpi)
                    out_p = os.path.join(out_dir, f"{stem}_p{idx}.png")
                    pix.save(out_p)
                    paths.append(out_p)
            finally:
                doc.close()
            if paths:
                return paths
    except Exception:
        pass

    # 2. pypdfium2 (in active Python environment)
    try:
        import pypdfium2 as pdfium  # type: ignore

        doc = pdfium.PdfDocument(abs_pdf)
        scale = dpi / 72.0
        paths = []
        try:
            for idx in range(len(doc)):
                pil_img = doc[idx].render(scale=scale).to_pil()
                out_p = os.path.join(out_dir, f"{stem}_p{idx + 1}.png")
                pil_img.save(out_p, format="PNG")
                paths.append(out_p)
        finally:
            doc.close()
        if paths:
            return paths
    except Exception:
        pass

    # 3. pdf2image (Poppler fallback)
    try:
        from pdf2image import convert_from_path  # type: ignore

        pages = convert_from_path(abs_pdf, dpi=dpi)
        paths = []
        for idx, page in enumerate(pages, start=1):
            out_p = os.path.join(out_dir, f"{stem}_p{idx}.png")
            page.save(out_p, format="PNG")
            paths.append(out_p)
        if paths:
            return paths
    except Exception:
        pass

    # 4. Isolated `homr_env` pypdfium2 subprocess fallback (useful from lightweight Python without fitz)
    homr_py = os.path.join(OMR_HOMR_ENV_DIR, "python.exe")
    if os.path.exists(homr_py):
        script = (
            "import sys, os, pypdfium2 as pdfium; "
            "pdf, out_d, stem, dpi = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); "
            "doc = pdfium.PdfDocument(pdf); "
            "[doc[i].render(scale=dpi/72.0).to_pil().save(os.path.join(out_d, f'{stem}_p{i+1}.png'), format='PNG') for i in range(len(doc))]; "
            "print(len(doc))"
        )
        res = subprocess.run(
            [homr_py, "-c", script, abs_pdf, os.path.abspath(out_dir), stem, str(dpi)],
            check=True,
            capture_output=True,
            text=True,
        )
        n_pages = int((res.stdout or "0").strip().splitlines()[-1])
        paths = [os.path.join(out_dir, f"{stem}_p{i}.png") for i in range(1, n_pages + 1)]
        if paths and all(os.path.exists(p) for p in paths):
            return paths

    raise RuntimeError(
        "Không tìm thấy thư viện tách PDF (cần PyMuPDF `fitz`, `pypdfium2`, hoặc `pdf2image` + Poppler)."
    )
