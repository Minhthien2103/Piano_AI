"""HOMR (SegNet FP16 + TrOMR Transformer) OMR runner in isolated `homr_env` with CUDA GPU."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import tempfile
from typing import Callable

from src.config import OMR_HOMR_EXE, RAW_MUSICXML_DIR
from src.omr.mxml_merge import merge_musicxml_files
from src.omr.postprocessor import postprocess_musicxml


class HomrRunner:
    def __init__(
        self,
        output_dir: str = RAW_MUSICXML_DIR,
        env_name: str = "homr_env",
        use_gpu: bool = True,
        detect_title: bool = False,
    ):
        self.output_dir = output_dir
        self.env_name = env_name
        self.use_gpu = use_gpu
        self.detect_title = detect_title
        os.makedirs(self.output_dir, exist_ok=True)

    def _build_command(self, input_path: str) -> list[str]:
        cmd = [
            OMR_HOMR_EXE,
            "--gpu",
            "force" if self.use_gpu else "disable",
        ]
        if not self.detect_title:
            cmd.append("--no-title")
        cmd.append(input_path)
        return cmd

    def _run_homr_isolated(self, source_path: str, dest_xml_path: str) -> str:
        """Runs HOMR inside an isolated temp working directory so output XML collection is deterministic."""
        abs_src = os.path.abspath(source_path)
        if not os.path.exists(OMR_HOMR_EXE):
            raise FileNotFoundError(
                f"Không tìm thấy HOMR tại '{OMR_HOMR_EXE}'. Hãy chạy setup_homr.bat để cài môi trường homr_env (CUDA GPU)."
            )

        with tempfile.TemporaryDirectory() as work_dir:
            local_input = os.path.join(work_dir, os.path.basename(abs_src))
            shutil.copy2(abs_src, local_input)
            cmd = self._build_command(local_input)

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=work_dir,
                    check=True,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
            except subprocess.CalledProcessError as e:
                tail = (e.stderr or e.stdout or "")[-600:]
                raise RuntimeError(f"HOMR thất bại trên {os.path.basename(abs_src)}.\n{tail}") from e

            combined_log = f"{proc.stdout}\n{proc.stderr}".lower()
            if self.use_gpu and "falling back to cpu" in combined_log:
                raise RuntimeError(
                    "HOMR đã fallback về CPU thay vì CUDA GPU. Kiểm tra lại driver NVIDIA/CUDA hoặc onnxruntime-gpu trong homr_env."
                )

            stem = os.path.splitext(os.path.basename(local_input))[0]
            exact_xml = os.path.join(work_dir, f"{stem}.musicxml")
            if os.path.exists(exact_xml):
                produced = exact_xml
            else:
                candidates = sorted(glob.glob(os.path.join(work_dir, "*.musicxml")))
                if not candidates:
                    raise FileNotFoundError(
                        f"HOMR chạy xong nhưng không sinh file MusicXML cho {os.path.basename(abs_src)}."
                    )
                produced = candidates[0]

            os.makedirs(os.path.dirname(os.path.abspath(dest_xml_path)), exist_ok=True)
            shutil.move(produced, dest_xml_path)
            return dest_xml_path

    def process_pdf(self, pdf_path: str, base_name: str | None = None) -> str:
        """Runs HOMR directly on a PDF via HOMR's bundled pypdfium2 renderer."""
        out_dir = os.path.abspath(self.output_dir)
        stem = base_name or os.path.splitext(os.path.basename(pdf_path))[0]
        final_path = os.path.join(out_dir, f"{stem}_homr.musicxml")
        self._run_homr_isolated(pdf_path, final_path)
        postprocess_musicxml(final_path, fix_lh_guard=False, sync_keys=True, filter_outliers=True)
        return final_path

    def process_images(
        self,
        image_paths: list[str],
        base_name: str,
        on_progress: Callable[[int, int], None] | None = None,
        return_warnings: bool = False,
    ) -> str | tuple[str, list[str]]:
        """
        Processes sheet images page-by-page with GPU HOMR, streams progress callbacks,
        merges multi-page MusicXML sequentially, and applies structural post-processing.
        """
        out_dir = os.path.abspath(self.output_dir)
        mxl_files: list[str] = []
        warnings: list[str] = []
        total = len(image_paths)

        for idx, img_path in enumerate(image_paths, start=1):
            if on_progress is not None:
                on_progress(idx, total)

            abs_img = os.path.abspath(img_path)
            img_basename = os.path.splitext(os.path.basename(abs_img))[0]
            out_file = os.path.join(out_dir, f"{img_basename}_homr.musicxml")

            try:
                self._run_homr_isolated(abs_img, out_file)
                mxl_files.append(out_file)
            except Exception as exc:
                if total > 1:
                    warnings.append(
                        f"Trang {idx}/{total} HOMR không xử lý được nên đã bỏ qua."
                    )
                    continue
                raise exc

        if not mxl_files:
            raise RuntimeError("HOMR không sinh được MusicXML hợp lệ trên bất kỳ trang nào.")

        final_path = os.path.join(out_dir, f"{base_name}_homr.musicxml")
        if len(mxl_files) == 1:
            if mxl_files[0] != final_path:
                shutil.move(mxl_files[0], final_path)
            postprocess_musicxml(final_path, fix_lh_guard=False, sync_keys=True, filter_outliers=True)
            return (final_path, warnings) if return_warnings else final_path

        merge_musicxml_files(mxl_files, final_path)
        for mxl_file in mxl_files:
            if mxl_file != final_path and os.path.exists(mxl_file):
                try:
                    os.remove(mxl_file)
                except OSError:
                    pass

        postprocess_musicxml(final_path, fix_lh_guard=False, sync_keys=True, filter_outliers=True)
        return (final_path, warnings) if return_warnings else final_path
