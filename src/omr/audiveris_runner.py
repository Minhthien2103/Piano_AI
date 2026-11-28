import glob
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from typing import Callable

from PIL import Image, ImageOps

from src.config import OMR_AUDIVERIS_BIN, RAW_MUSICXML_DIR
from src.omr.mxml_merge import merge_musicxml_files


class AudiverisInvalidSheetError(RuntimeError):
    """Raised when Audiveris flags one or more sheets as having no valid musical system."""

    def __init__(self, message: str, invalid_sheets: list[int] | None = None):
        super().__init__(message)
        self.invalid_sheets = invalid_sheets or []


def crop_narrow_staff_region(image_path: str, dst_path: str) -> bool:
    """
    Detects the primary musical staff region while ignoring faint watermarks and tiny footers.
    Saves a cropped image with clean white margins to `dst_path` when the music occupies
    only a fraction of the page (e.g. a final page with 1 short measure like Vet_mua_4).
    Returns True if a meaningful crop was written, False otherwise.
    """
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    if w < 200 or h < 200:
        return False

    # Downsample 4x for fast ink-band detection; threshold < 180 ignores light gray watermarks
    scale = 4
    sw, sh = max(w // scale, 1), max(h // scale, 1)
    gray_small = img.convert("L").resize((sw, sh), Image.Resampling.BILINEAR)
    px = gray_small.load()

    row_dark = [0] * sh
    for y in range(sh):
        cnt = 0
        for x in range(sw):
            if px[x, y] < 180:
                cnt += 1
        row_dark[y] = cnt

    # Bridge vertical gaps up to ~4.5% of page height (keeps brace + staves + pedal mark together)
    max_gap = max(6, sh // 22)
    min_band_height = max(8, sh // 32)  # Filters out single-line text footers like "Sonia Piano"

    bands: list[tuple[int, int]] = []
    in_band = False
    band_start = 0
    last_ink_y = 0

    for y, cnt in enumerate(row_dark):
        if cnt >= 3:
            if not in_band:
                in_band = True
                band_start = y
            last_ink_y = y
        elif in_band and (y - last_ink_y) > max_gap:
            if (last_ink_y - band_start) >= min_band_height:
                bands.append((band_start, last_ink_y))
            in_band = False

    if in_band and (last_ink_y - band_start) >= min_band_height:
        bands.append((band_start, last_ink_y))

    if not bands:
        return False

    by0 = min(b[0] for b in bands)
    by1 = max(b[1] for b in bands)

    # Find horizontal bounds strictly within the valid staff bands
    col_min, col_max = sw, 0
    for y in range(by0, by1 + 1):
        for x in range(sw):
            if px[x, y] < 180:
                if x < col_min:
                    col_min = x
                if x > col_max:
                    col_max = x

    if col_max <= col_min:
        return False

    x0 = max(0, col_min * scale - 12)
    y0 = max(0, by0 * scale - 12)
    x1 = min(w, (col_max + 1) * scale + 12)
    y1 = min(h, (by1 + 1) * scale + 12)

    crop_w, crop_h = x1 - x0, y1 - y0
    # Only useful if the musical region was significantly narrower/smaller than the full page
    if crop_w >= w * 0.82 and crop_h >= h * 0.82:
        return False

    core = img.crop((x0, y0, x1, y1))
    pad_x = max(70, int(crop_w * 0.18))
    pad_y = max(80, int(crop_h * 0.22))
    padded = ImageOps.expand(core, border=(pad_x, pad_y, pad_x, pad_y), fill=(255, 255, 255))
    padded.save(dst_path, format="PNG", dpi=(300, 300))
    return True


def _summarize_audiveris_failure(log_text: str) -> tuple[str, list[int]]:
    invalid_matches = re.findall(r"Sheet [^\s#]+#(\d+) flagged as invalid", log_text)
    invalid_sheets = sorted({int(s) for s in invalid_matches})
    if invalid_sheets:
        nums = ", ".join(str(n) for n in invalid_sheets)
        return (
            f"Audiveris không tìm thấy khuông nhạc hợp lệ ở trang #{nums} (No system found).",
            invalid_sheets,
        )

    # Extract concise WARN / ERROR lines rather than 200+ lines of INFO trace
    important = []
    for line in log_text.splitlines():
        if any(k in line for k in ("WARN", "ERROR", "Exception", "Failure", "Could not")):
            important.append(line.strip())
    tail = "\n".join(important[-6:]) if important else log_text[-500:]
    return f"Audiveris xử lý thất bại: {tail}", []


class AudiverisRunner:
    def __init__(self, output_dir=RAW_MUSICXML_DIR):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def process_image(
        self,
        image_path: str,
        on_progress: Callable[[int, int], None] | None = None,
        _allow_pdf_fallback: bool = True,
    ) -> str:
        """
        Runs Audiveris in batch mode on a single image or PDF path, streaming page progress
        via `on_progress(current_page, total_pages)` and returning the generated `.musicxml` path.
        """
        image_path = os.path.abspath(image_path)
        out_dir = os.path.abspath(self.output_dir)
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        audiveris_cmd = OMR_AUDIVERIS_BIN

        log_lines: list[str] = []
        total_sheets = 1

        try:
            proc = subprocess.Popen(
                [audiveris_cmd, "-batch", "-export", image_path, "-output", out_dir],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            assert proc.stdout is not None
            for line in proc.stdout:
                log_lines.append(line)
                m_total = re.search(r"Book\s+\d+\s*\|\s*(\d+)\s+sheets in", line)
                if m_total:
                    total_sheets = max(int(m_total.group(1)), 1)

                m_page = re.search(r"Loaded image #(\d+)", line)
                if m_page and on_progress is not None:
                    cur_page = int(m_page.group(1))
                    on_progress(cur_page, max(total_sheets, cur_page))

            return_code = proc.wait()
            full_log = "".join(log_lines)

            if return_code != 0:
                self._cleanup_temp_files(out_dir, base_name)
                msg, invalid_sheets = _summarize_audiveris_failure(full_log)

                # If a multi-page PDF failed because of an invalid tail/cover sheet, split and recover valid pages
                if (
                    _allow_pdf_fallback
                    and invalid_sheets
                    and image_path.lower().endswith(".pdf")
                ):
                    recovered = self._recover_pdf_page_by_page(image_path, base_name, on_progress)
                    if recovered:
                        return recovered

                if invalid_sheets:
                    raise AudiverisInvalidSheetError(msg, invalid_sheets=invalid_sheets)
                raise RuntimeError(msg)

            return self._collect_exported_musicxml(out_dir, base_name, full_log)

        except FileNotFoundError as e:
            self._cleanup_temp_files(out_dir, base_name)
            if getattr(e, "filename", None) == audiveris_cmd:
                raise RuntimeError(
                    f"Không tìm thấy phần mềm Audiveris tại '{audiveris_cmd}'. Hãy kiểm tra cài đặt hoặc biến PIANO_AI_AUDIVERIS_BIN."
                )
            raise

    def _recover_pdf_page_by_page(
        self,
        pdf_path: str,
        base_name: str,
        on_progress: Callable[[int, int], None] | None,
    ) -> str | None:
        try:
            from pdf2image import convert_from_path
        except ImportError:
            return None

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                pages = convert_from_path(pdf_path, dpi=250)
                page_paths = []
                for idx, page in enumerate(pages):
                    p = os.path.join(tmp_dir, f"{base_name}_p{idx + 1}.png")
                    page.save(p, format="PNG", dpi=(250, 250))
                    page_paths.append(p)
                final_path, _ = self.process_images(
                    page_paths,
                    base_name=base_name,
                    on_progress=on_progress,
                    return_warnings=True,
                )
                return final_path
        except Exception:
            return None

    def process_images(
        self,
        image_paths: list[str],
        base_name: str,
        on_progress: Callable[[int, int], None] | None = None,
        return_warnings: bool = False,
    ) -> str | tuple[str, list[str]]:
        """
        Processes multiple page images one by one with live progress, narrow-staff crop retry
        (fixing sparse tail pages like Vet_mua_4), and graceful skipping of non-music pages.
        """
        out_dir = os.path.abspath(self.output_dir)
        total = len(image_paths)
        mxl_files: list[str] = []
        warnings: list[str] = []

        for idx, img_path in enumerate(image_paths, start=1):
            if on_progress is not None:
                on_progress(idx, total)

            try:
                page_xml = self.process_image(img_path, on_progress=None, _allow_pdf_fallback=False)
                mxl_files.append(page_xml)
            except Exception as first_err:
                # Retry once with tight crop around musical staves (handles 1-measure tail pages)
                recovered_xml = None
                with tempfile.TemporaryDirectory() as retry_dir:
                    crop_name = f"{os.path.splitext(os.path.basename(img_path))[0]}_crop.png"
                    crop_path = os.path.join(retry_dir, crop_name)
                    try:
                        if crop_narrow_staff_region(img_path, crop_path):
                            recovered_xml = self.process_image(
                                crop_path, on_progress=None, _allow_pdf_fallback=False
                            )
                    except Exception:
                        recovered_xml = None

                if recovered_xml:
                    mxl_files.append(recovered_xml)
                elif total > 1:
                    warnings.append(
                        f"Trang {idx}/{total} không nhận diện được khuông nhạc hợp lệ nên đã được bỏ qua."
                    )
                else:
                    raise first_err

        if not mxl_files:
            raise RuntimeError("Không nhận diện được khuông nhạc hợp lệ trên bất kỳ trang nào.")

        final_path = os.path.join(out_dir, f"{base_name}_audiveris.musicxml")

        if len(mxl_files) == 1:
            if mxl_files[0] != final_path:
                shutil.move(mxl_files[0], final_path)
            return (final_path, warnings) if return_warnings else final_path

        merge_musicxml_files(mxl_files, final_path)

        for mxl_file in mxl_files:
            if mxl_file != final_path and os.path.exists(mxl_file):
                try:
                    os.remove(mxl_file)
                except OSError:
                    pass

        return (final_path, warnings) if return_warnings else final_path

    def _collect_exported_musicxml(self, out_dir: str, base_name: str, full_log: str) -> str:
        flat_mxl = os.path.join(out_dir, f"{base_name}.mxl")
        flat_xml = os.path.join(out_dir, f"{base_name}.xml")
        sub_mxl = os.path.join(out_dir, base_name, f"{base_name}.mxl")
        sub_xml = os.path.join(out_dir, base_name, f"{base_name}.xml")

        mvt_mxl_files = sorted(glob.glob(os.path.join(out_dir, f"{base_name}.mvt*.mxl")))
        mvt_xml_files = sorted(glob.glob(os.path.join(out_dir, f"{base_name}.mvt*.xml")))
        mvt_files = mvt_mxl_files if mvt_mxl_files else mvt_xml_files

        if len(mvt_files) > 1:
            final_path = os.path.join(out_dir, f"{base_name}_audiveris.musicxml")
            merge_musicxml_files(mvt_files, final_path)
            self._cleanup_temp_files(out_dir, base_name)
            return final_path

        if os.path.exists(flat_mxl):
            final_path = self._extract_mxl(flat_mxl, out_dir, base_name)
            self._cleanup_temp_files(out_dir, base_name)
            return final_path
        if os.path.exists(flat_xml):
            final_path = os.path.join(out_dir, f"{base_name}_audiveris.musicxml")
            os.replace(flat_xml, final_path)
            self._cleanup_temp_files(out_dir, base_name)
            return final_path
        if len(mvt_files) == 1:
            if mvt_files[0].endswith(".mxl"):
                final_path = self._extract_mxl(mvt_files[0], out_dir, base_name)
            else:
                final_path = os.path.join(out_dir, f"{base_name}_audiveris.musicxml")
                os.replace(mvt_files[0], final_path)
            self._cleanup_temp_files(out_dir, base_name)
            return final_path
        if os.path.exists(sub_mxl):
            final_path = self._extract_mxl(sub_mxl, out_dir, base_name)
            self._cleanup_temp_files(out_dir, base_name)
            if os.path.exists(os.path.join(out_dir, base_name)):
                shutil.rmtree(os.path.join(out_dir, base_name), ignore_errors=True)
            return final_path
        if os.path.exists(sub_xml):
            final_path = os.path.join(out_dir, f"{base_name}_audiveris.musicxml")
            os.replace(sub_xml, final_path)
            self._cleanup_temp_files(out_dir, base_name)
            if os.path.exists(os.path.join(out_dir, base_name)):
                shutil.rmtree(os.path.join(out_dir, base_name), ignore_errors=True)
            return final_path

        raise FileNotFoundError(
            f"Audiveris chạy xong nhưng không tìm thấy file MusicXML đầu ra.\nLog cuối: {full_log[-400:]}"
        )

    def _cleanup_temp_files(self, out_dir: str, base_name: str):
        """Remove .omr project files and .log files left behind by Audiveris."""
        for pattern in [f"{base_name}.omr", f"{base_name}*.log", f"{base_name}*.mxl", f"{base_name}-*.log"]:
            for f in glob.glob(os.path.join(out_dir, pattern)):
                try:
                    os.remove(f)
                except OSError:
                    pass

    def _extract_mxl(self, mxl_path: str, out_dir: str, base_name: str) -> str:
        """Extracts the underlying .xml from an .mxl zip archive and renames it to _audiveris.musicxml"""
        dest_path = os.path.join(out_dir, f"{base_name}_audiveris.musicxml")

        try:
            with zipfile.ZipFile(mxl_path, "r") as zip_ref:
                xml_files = [
                    f for f in zip_ref.namelist()
                    if f.endswith(".xml") and not f.startswith("META-INF")
                ]
                if xml_files:
                    target_file = xml_files[0]
                    with zip_ref.open(target_file) as source, open(dest_path, "wb") as target:
                        shutil.copyfileobj(source, target)
                    return dest_path
                raise FileNotFoundError("Could not find a valid .xml file inside the .mxl archive.")
        except zipfile.BadZipFile:
            raise RuntimeError(f"{mxl_path} is not a valid zip file.")


if __name__ == "__main__":
    import time

    TEST_INPUT_PDF = "data/piano_sheet/pdf/River-flows-in-you.pdf"
    print(f"--- Testing AudiverisRunner on {TEST_INPUT_PDF} ---")
    start = time.time()

    runner = AudiverisRunner(output_dir="data/piano_sheet/raw_musicxml")
    try:
        output_file = runner.process_image(
            TEST_INPUT_PDF,
            on_progress=lambda cur, tot: print(f"Progress: page {cur}/{tot}"),
        )
        print(f"Success! Time taken: {time.time() - start:.2f} seconds")
        print(f"Output saved to: {output_file}")
    except Exception as e:
        print(f"Failed: {e}")
