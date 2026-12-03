"""Multi-metric MusicXML OMR evaluation benchmark.

Supports single-pair comparison (`--gt` & `--pred`) and automatic discovery across
`data/piano_sheet/benchmark/<song>/` folders for active engines (`homr`, `audiveris`).

Metrics reported (using pure-stdlib XML + MIDI pitches):
  - Measure-by-Measure Exact MIDI F1 (strict index `(m, midi)` matching)
  - Measure-Aligned (DP) Exact MIDI F1 (robust to ±1–2 barline split/merge & pickup shifts)
  - Global Bag Exact MIDI F1 & Pitch-Class F1
  - Right Hand (RH) vs Left Hand (LH) Exact MIDI F1 + Inverted LH count
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import BENCHMARK_DIR
from src.omr.postprocessor import postprocess_musicxml

STEP_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
PC_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
ACTIVE_ENGINES = ("homr", "audiveris")
PRED_SUFFIXES = ("_audiveris", "_homr", "_oemer", "_clarity", "_pred")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
XML_EXTS = (".musicxml", ".xml", ".mxl")


@dataclass
class BenchmarkCase:
    name: str
    folder: str
    gt_path: str
    sheet_pdf: str | None = None
    sheet_images: list[str] = field(default_factory=list)
    predictions: dict[str, str] = field(default_factory=dict)


def _natural_sort_key(path: str) -> list[int | str]:
    base = os.path.basename(path).lower()
    return [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", base)]


def _load_xml_root(path: str) -> ET.Element:
    """Loads `.musicxml`, `.xml`, or compressed `.mxl` directly into an XML ElementTree root."""
    if path.lower().endswith(".mxl"):
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            if "META-INF/container.xml" in names:
                with zf.open("META-INF/container.xml") as cf:
                    c_root = ET.parse(cf).getroot()
                    rf = c_root.find(".//{*}rootfile")
                    if rf is not None and rf.attrib.get("full-path") in names:
                        with zf.open(rf.attrib["full-path"]) as fh:
                            return ET.parse(fh).getroot()
            candidates = [
                f for f in names
                if f.lower().endswith((".xml", ".musicxml")) and not f.startswith("META-INF")
            ]
            if not candidates:
                raise ValueError(f"No MusicXML payload inside archive: {path}")
            with zf.open(candidates[0]) as fh:
                return ET.parse(fh).getroot()
    return ET.parse(path).getroot()


def _note_midi(note_el: ET.Element) -> int | None:
    pitch = note_el.find("pitch")
    if pitch is None:
        return None
    step = (pitch.findtext("step") or "").strip().upper()
    oct_text = pitch.findtext("octave")
    if step not in STEP_SEMITONES or oct_text is None:
        return None
    alter_text = pitch.findtext("alter")
    try:
        octave = int(oct_text)
        alter = int(round(float(alter_text))) if alter_text else 0
    except ValueError:
        return None
    return (octave + 1) * 12 + STEP_SEMITONES[step] + alter


def _extract_measure_profiles(xml_path: str) -> dict:
    root = _load_xml_root(xml_path)
    parts = root.findall(".//part")
    if not parts:
        raise ValueError(f"No <part> found in {xml_path}")

    multi_part = len(parts) >= 2
    n_ms = (
        min(len(parts[0].findall("measure")), len(parts[1].findall("measure")))
        if multi_part
        else len(parts[0].findall("measure"))
    )

    rh_by_m: dict[int, list[int]] = {}
    lh_by_m: dict[int, list[int]] = {}
    inverted_measures: list[int] = []
    first_fifths: str | None = None
    first_time: str | None = None

    for idx in range(n_ms):
        m_num = idx + 1
        m0 = parts[0].findall("measure")[idx]
        if first_fifths is None:
            k_el = m0.find("./attributes/key/fifths")
            if k_el is not None and k_el.text is not None:
                first_fifths = k_el.text.strip()
        if first_time is None:
            t_el = m0.find("./attributes/time")
            if t_el is not None:
                beats = (t_el.findtext("beats") or "").strip()
                btype = (t_el.findtext("beat-type") or "").strip()
                if beats and btype:
                    first_time = f"{beats}/{btype}"

        if multi_part:
            rh_midis = [
                m for m in (_note_midi(n) for n in parts[0].findall("measure")[idx].findall("note"))
                if m is not None
            ]
            lh_midis = [
                m for m in (_note_midi(n) for n in parts[1].findall("measure")[idx].findall("note"))
                if m is not None
            ]
        else:
            rh_midis = [
                m
                for m in (_note_midi(n) for n in m0.findall("note") if (n.findtext("staff") or "1") == "1")
                if m is not None
            ]
            lh_midis = [
                m
                for m in (_note_midi(n) for n in m0.findall("note") if n.findtext("staff") == "2")
                if m is not None
            ]

        rh_by_m[m_num] = rh_midis
        lh_by_m[m_num] = lh_midis
        if rh_midis and lh_midis:
            rh_med = statistics.median(rh_midis)
            lh_med = statistics.median(lh_midis)
            if lh_med >= rh_med and lh_med >= 68:
                inverted_measures.append(m_num)

    return {
        "measure_count": n_ms,
        "rh": rh_by_m,
        "lh": lh_by_m,
        "inverted_measures": inverted_measures,
        "key_fifths": first_fifths,
        "time_sig": first_time,
    }


def _counter_f1(gt_counter: Counter, pred_counter: Counter) -> dict:
    tp = sum((gt_counter & pred_counter).values())
    fp = sum((pred_counter - gt_counter).values())
    fn = sum((gt_counter - pred_counter).values())
    return _prf_from_counts(tp, fp, fn)


def _prf_from_counts(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _align_measure_sequence_f1(gt_bags: list[Counter], pred_bags: list[Counter]) -> dict:
    """
    Dynamic-programming sequence alignment between GT measures and predicted measures
    supporting 1:1 matches, 1:2 barline splits, 2:1 barline merges, and skipped pickup bars.
    """
    ng, np_ = len(gt_bags), len(pred_bags)
    if ng == 0 and np_ == 0:
        return _prf_from_counts(0, 0, 0)
    if ng == 0:
        return _prf_from_counts(0, sum(sum(b.values()) for b in pred_bags), 0)
    if np_ == 0:
        return _prf_from_counts(0, 0, sum(sum(b.values()) for b in gt_bags))

    gt_lens = [sum(b.values()) for b in gt_bags]
    pr_lens = [sum(b.values()) for b in pred_bags]

    def _pair_score(g_bag: Counter, g_len: int, p_bag: Counter, p_len: int) -> tuple[float, int, int, int]:
        tp = sum((g_bag & p_bag).values())
        fp = p_len - tp
        fn = g_len - tp
        # Reward TP, mildly penalize mismatched notes, neutralize barline drift
        score = 2.0 * tp - 1.0 * fp - 1.0 * fn
        return score, tp, fp, fn

    neg_inf = -1e18
    dp = [[neg_inf] * (np_ + 1) for _ in range(ng + 1)]
    back: list[list[tuple[int, int, int, int, int] | None]] = [[None] * (np_ + 1) for _ in range(ng + 1)]
    dp[0][0] = 0.0

    for i in range(ng + 1):
        for j in range(np_ + 1):
            cur = dp[i][j]
            if cur <= neg_inf / 2:
                continue

            # 1:1 measure match
            if i < ng and j < np_:
                sc, tp, fp, fn = _pair_score(gt_bags[i], gt_lens[i], pred_bags[j], pr_lens[j])
                if cur + sc > dp[i + 1][j + 1]:
                    dp[i + 1][j + 1] = cur + sc
                    back[i + 1][j + 1] = (i, j, tp, fp, fn)

            # 1:2 (one GT bar split into two predicted bars)
            if i < ng and j + 1 < np_:
                comb = pred_bags[j] + pred_bags[j + 1]
                sc, tp, fp, fn = _pair_score(gt_bags[i], gt_lens[i], comb, pr_lens[j] + pr_lens[j + 1])
                sc -= 1.0
                if cur + sc > dp[i + 1][j + 2]:
                    dp[i + 1][j + 2] = cur + sc
                    back[i + 1][j + 2] = (i, j, tp, fp, fn)

            # 2:1 (two GT bars merged into one predicted bar)
            if i + 1 < ng and j < np_:
                comb = gt_bags[i] + gt_bags[i + 1]
                sc, tp, fp, fn = _pair_score(comb, gt_lens[i] + gt_lens[i + 1], pred_bags[j], pr_lens[j])
                sc -= 1.0
                if cur + sc > dp[i + 2][j + 1]:
                    dp[i + 2][j + 1] = cur + sc
                    back[i + 2][j + 1] = (i, j, tp, fp, fn)

            # Skip missing GT measure
            if i < ng:
                fn = gt_lens[i]
                cand = cur - float(fn) - 0.5
                if cand > dp[i + 1][j]:
                    dp[i + 1][j] = cand
                    back[i + 1][j] = (i, j, 0, 0, fn)

            # Skip extra predicted measure
            if j < np_:
                fp = pr_lens[j]
                cand = cur - float(fp) - 0.5
                if cand > dp[i][j + 1]:
                    dp[i][j + 1] = cand
                    back[i][j + 1] = (i, j, 0, fp, 0)

    tot_tp = tot_fp = tot_fn = 0
    ci, cj = ng, np_
    while ci > 0 or cj > 0:
        step = back[ci][cj]
        if step is None:
            break
        pi, pj, tp, fp, fn = step
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        ci, cj = pi, pj

    return _prf_from_counts(tot_tp, tot_fp, tot_fn)


def compute_omr_metrics(ground_truth_path: str, pred_path: str) -> dict:
    gt = _extract_measure_profiles(ground_truth_path)
    pred = _extract_measure_profiles(pred_path)

    aligned_measures = min(gt["measure_count"], pred["measure_count"])
    gt_exact, pred_exact = Counter(), Counter()
    gt_pc, pred_pc = Counter(), Counter()
    gt_rh, pred_rh = Counter(), Counter()
    gt_lh, pred_lh = Counter(), Counter()
    gt_global, pred_global = Counter(), Counter()
    gt_global_pc, pred_global_pc = Counter(), Counter()

    for m in range(1, max(gt["measure_count"], pred["measure_count"]) + 1):
        for midi in gt["rh"].get(m, []):
            gt_exact[(m, midi)] += 1
            gt_pc[(m, PC_NAMES[midi % 12])] += 1
            gt_rh[(m, midi)] += 1
            gt_global[midi] += 1
            gt_global_pc[midi % 12] += 1
        for midi in gt["lh"].get(m, []):
            gt_exact[(m, midi)] += 1
            gt_pc[(m, PC_NAMES[midi % 12])] += 1
            gt_lh[(m, midi)] += 1
            gt_global[midi] += 1
            gt_global_pc[midi % 12] += 1
        for midi in pred["rh"].get(m, []):
            pred_exact[(m, midi)] += 1
            pred_pc[(m, PC_NAMES[midi % 12])] += 1
            pred_rh[(m, midi)] += 1
            pred_global[midi] += 1
            pred_global_pc[midi % 12] += 1
        for midi in pred["lh"].get(m, []):
            pred_exact[(m, midi)] += 1
            pred_pc[(m, PC_NAMES[midi % 12])] += 1
            pred_lh[(m, midi)] += 1
            pred_global[midi] += 1
            pred_global_pc[midi % 12] += 1

    gt_bags = [Counter(gt["rh"][m] + gt["lh"][m]) for m in range(1, gt["measure_count"] + 1)]
    pred_bags = [Counter(pred["rh"][m] + pred["lh"][m]) for m in range(1, pred["measure_count"] + 1)]

    return {
        "gt_measures": gt["measure_count"],
        "pred_measures": pred["measure_count"],
        "aligned_measures": aligned_measures,
        "key_match": gt["key_fifths"] == pred["key_fifths"],
        "gt_key": gt["key_fifths"],
        "pred_key": pred["key_fifths"],
        "time_match": gt["time_sig"] == pred["time_sig"],
        "gt_time": gt["time_sig"],
        "pred_time": pred["time_sig"],
        "inverted_lh_measures": pred["inverted_measures"],
        "overall_exact": _counter_f1(gt_exact, pred_exact),
        "pitch_class": _counter_f1(gt_pc, pred_pc),
        "aligned_exact": _align_measure_sequence_f1(gt_bags, pred_bags),
        "global_exact": _counter_f1(gt_global, pred_global),
        "global_pc": _counter_f1(gt_global_pc, pred_global_pc),
        "rh_exact": _counter_f1(gt_rh, pred_rh),
        "lh_exact": _counter_f1(gt_lh, pred_lh),
    }


def _classify_xml_role(filename: str) -> tuple[str, str | None]:
    lower = filename.lower()
    stem, _ = os.path.splitext(lower)
    if stem in ("gt", "ground_truth") or stem.endswith("_gt"):
        return "gt", None
    if stem.startswith("pred_"):
        return "pred", stem[len("pred_") :]
    for suffix in PRED_SUFFIXES:
        if stem.endswith(suffix):
            return "pred", suffix.lstrip("_")
    return "gt", None


def discover_benchmark_cases(benchmark_dir: str = BENCHMARK_DIR) -> list[BenchmarkCase]:
    """Discovers benchmark songs stored under `data/piano_sheet/benchmark/<song>/`."""
    if not os.path.isdir(benchmark_dir):
        return []

    cases: list[BenchmarkCase] = []
    for entry in sorted(os.listdir(benchmark_dir), key=str.lower):
        folder = os.path.join(benchmark_dir, entry)
        if not os.path.isdir(folder):
            continue

        gt_candidates: list[str] = []
        preds: dict[str, str] = {}
        pdfs: list[str] = []
        imgs: list[str] = []

        for fn in sorted(os.listdir(folder), key=str.lower):
            full = os.path.join(folder, fn)
            if not os.path.isfile(full):
                continue
            low = fn.lower()
            if low.endswith(XML_EXTS):
                role, label = _classify_xml_role(fn)
                if role == "gt":
                    gt_candidates.append(full)
                elif label:
                    preds[label] = full
            elif low.endswith(".pdf"):
                pdfs.append(full)
            elif low.endswith(IMAGE_EXTS):
                imgs.append(full)

        if not gt_candidates:
            continue

        gt_candidates.sort(
            key=lambda p: (
                0 if os.path.splitext(os.path.basename(p).lower())[0] in ("gt", "ground_truth")
                or os.path.splitext(os.path.basename(p).lower())[0].endswith("_gt")
                else 1,
                os.path.basename(p).lower(),
            )
        )
        cases.append(
            BenchmarkCase(
                name=entry,
                folder=folder,
                gt_path=gt_candidates[0],
                sheet_pdf=pdfs[0] if pdfs else None,
                sheet_images=sorted(imgs, key=_natural_sort_key),
                predictions=preds,
            )
        )

    return cases


def _pdf_to_pngs(pdf_path: str, stem: str, tmp_dir: str, dpi: int = 200) -> list[str]:
    from src.omr.pdf_utils import render_pdf_to_pngs

    return render_pdf_to_pngs(pdf_path, tmp_dir, stem, dpi=dpi)


def _generate_missing_prediction(case: BenchmarkCase, engine: str) -> str | None:
    """Runs `audiveris` or `homr` inside an isolated temp output dir and copies final XML into `case.folder`."""
    if not case.sheet_pdf and not case.sheet_images:
        print(f"  [Skip --run-omr] '{case.name}' has no PDF or sheet images.")
        return None

    stem = os.path.splitext(os.path.basename(case.gt_path))[0]
    if stem.lower() in ("gt", "ground_truth"):
        stem = case.name
    elif stem.lower().endswith("_gt"):
        stem = stem[:-3]

    out_path = os.path.join(case.folder, f"{stem}_{engine}.musicxml")
    with tempfile.TemporaryDirectory() as isolated_out:
        if engine == "audiveris":
            from PIL import Image
            from src.omr.audiveris_runner import AudiverisRunner
            from src.omr.preprocessor import preprocess_for_audiveris

            runner = AudiverisRunner(output_dir=isolated_out)
            if case.sheet_images:
                with tempfile.TemporaryDirectory() as tmp:
                    pre_paths = []
                    for idx, img_p in enumerate(case.sheet_images, start=1):
                        img = preprocess_for_audiveris(Image.open(img_p).convert("RGB"))
                        dst = os.path.join(tmp, f"{stem}_p{idx}.png")
                        img.save(dst, format="PNG", dpi=(300, 300))
                        pre_paths.append(dst)
                    gen = runner.process_images(pre_paths, base_name=stem)
            else:
                gen = runner.process_image(case.sheet_pdf)  # type: ignore[arg-type]
            if os.path.exists(gen):
                shutil.move(gen, out_path)
            return out_path

        if engine == "homr":
            from src.omr.homr_runner import HomrRunner

            runner = HomrRunner(output_dir=isolated_out)
            if case.sheet_images:
                gen = runner.process_images(case.sheet_images, base_name=stem)
            else:
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        page_paths = _pdf_to_pngs(case.sheet_pdf, stem, tmp, dpi=200)  # type: ignore[arg-type]
                        gen = runner.process_images(page_paths, base_name=stem)
                except RuntimeError:
                    gen = runner.process_pdf(case.sheet_pdf, base_name=stem)  # type: ignore[arg-type]
            if os.path.exists(gen):
                shutil.move(gen, out_path)
            return out_path

    raise ValueError(f"Unsupported OMR engine for benchmark: {engine}")


def _print_metrics(label: str, m: dict) -> None:
    o = m["overall_exact"]
    al = m["aligned_exact"]
    gb = m["global_exact"]
    pc = m["pitch_class"]
    rh = m["rh_exact"]
    lh = m["lh_exact"]
    print(
        f"[{label}] Measures: {m['pred_measures']}/{m['gt_measures']} | "
        f"Key: {m['pred_key']} (GT {m['gt_key']}) | Time: {m['pred_time']} (GT {m['gt_time']})"
    )
    print(
        f"  Measure Exact (idx): P={o['precision']:.3f} R={o['recall']:.3f} F1={o['f1']:.3f} "
        f"(TP={o['tp']} FP={o['fp']} FN={o['fn']})"
    )
    print(
        f"  Aligned DP | Global: Aligned F1={al['f1']:.3f} | Global F1={gb['f1']:.3f} (PC={m['global_pc']['f1']:.3f}) | PitchClass idx={pc['f1']:.3f}"
    )
    print(
        f"  RH Exact | LH Exact: RH F1={rh['f1']:.3f} | LH F1={lh['f1']:.3f} | "
        f"Inverted LH measures={len(m['inverted_lh_measures'])}"
    )


def evaluate_omr(
    ground_truth_path: str,
    test_path: str,
    model_name: str,
    with_postprocess: bool = True,
) -> tuple[dict, dict | None] | None:
    print(f"\n=== Evaluating {model_name} ===")
    if not os.path.exists(test_path):
        print(f"Missing file: {test_path}")
        return None

    raw_metrics = compute_omr_metrics(ground_truth_path, test_path)
    _print_metrics("Raw OMR", raw_metrics)

    post_metrics = None
    if with_postprocess:
        with tempfile.TemporaryDirectory() as tmp:
            fixed_path = os.path.join(tmp, os.path.basename(test_path))
            shutil.copy2(test_path, fixed_path)
            report = postprocess_musicxml(fixed_path, fix_lh_guard=True)
            post_metrics = compute_omr_metrics(ground_truth_path, fixed_path)
            _print_metrics(f"After Post-Processor ({report['lh_guard']['mode']})", post_metrics)

    return raw_metrics, post_metrics


def evaluate_benchmark_suite(
    benchmark_dir: str = BENCHMARK_DIR,
    engine_filter: str | None = None,
    run_omr: str | None = None,
    with_postprocess: bool = True,
    force_rerun: bool = False,
    include_legacy: bool = False,
) -> list[dict]:
    cases = discover_benchmark_cases(benchmark_dir)
    if not cases:
        print(f"No benchmark folders with Ground Truth XML found in: {benchmark_dir}")
        return []

    print(f"Discovered {len(cases)} benchmark song(s) in {benchmark_dir}")
    records: list[dict] = []
    engines_to_run = (
        list(ACTIVE_ENGINES) if run_omr == "all" else ([run_omr] if run_omr else [])
    )

    for case in cases:
        timings: dict[str, float] = {}
        for eng in engines_to_run:
            if force_rerun or eng not in case.predictions:
                try:
                    t0 = time.time()
                    print(f"\n[Running {eng}] {case.name} ...")
                    generated = _generate_missing_prediction(case, eng)
                    if generated:
                        timings[eng] = round(time.time() - t0, 2)
                        case.predictions[eng] = generated
                        print(f"  -> Completed in {timings[eng]:.2f}s")
                except Exception as exc:
                    print(f"\n=== {case.name} ({eng}) failed: {exc} ===")

        if engine_filter:
            selected_engines = {k: v for k, v in case.predictions.items() if k == engine_filter}
        elif include_legacy:
            selected_engines = case.predictions
        else:
            selected_engines = {k: v for k, v in case.predictions.items() if k in ACTIVE_ENGINES}

        if not selected_engines:
            print(f"\n=== {case.name} === (Waiting for OMR prediction; run with `--run-omr all`)")
            continue

        for eng, pred_path in sorted(selected_engines.items()):
            runtime_note = f" [{timings[eng]:.2f}s]" if eng in timings else ""
            res = evaluate_omr(
                case.gt_path,
                pred_path,
                f"{case.name} · {eng}{runtime_note}",
                with_postprocess=with_postprocess,
            )
            if res is None:
                continue
            raw_m, post_m = res
            records.append(
                {
                    "song": case.name,
                    "engine": eng,
                    "elapsed_s": timings.get(eng),
                    "raw": raw_m,
                    "post": post_m,
                }
            )

    if records:
        _print_suite_summary(records)
    return records


def _print_suite_summary(records: list[dict]) -> None:
    print("\n=== Benchmark Aggregate Summary ===")
    by_engine: dict[str, list[dict]] = {}
    for rec in records:
        by_engine.setdefault(rec["engine"], []).append(rec)

    for eng, items in sorted(by_engine.items()):
        n = len(items)
        raw_f1 = statistics.mean(x["raw"]["overall_exact"]["f1"] for x in items)
        raw_al = statistics.mean(x["raw"]["aligned_exact"]["f1"] for x in items)
        raw_gb = statistics.mean(x["raw"]["global_exact"]["f1"] for x in items)
        raw_lh = statistics.mean(x["raw"]["lh_exact"]["f1"] for x in items)
        raw_inv = sum(len(x["raw"]["inverted_lh_measures"]) for x in items)
        timed = [x["elapsed_s"] for x in items if x.get("elapsed_s") is not None]
        time_str = f" | AvgTime={statistics.mean(timed):.1f}s" if timed else ""
        msg = (
            f"Engine '{eng}' ({n} song{'s' if n != 1 else ''}{time_str}): "
            f"Idx={raw_f1:.3f} | AlignedDP={raw_al:.3f} | Global={raw_gb:.3f} | LH={raw_lh:.3f} | InvLH={raw_inv}"
        )
        if all(x["post"] is not None for x in items):
            post_f1 = statistics.mean(x["post"]["overall_exact"]["f1"] for x in items)
            post_al = statistics.mean(x["post"]["aligned_exact"]["f1"] for x in items)
            post_lh = statistics.mean(x["post"]["lh_exact"]["f1"] for x in items)
            post_inv = sum(len(x["post"]["inverted_lh_measures"]) for x in items)
            msg += f"  -->  Post Idx={post_f1:.3f} | AlignedDP={post_al:.3f} | LH={post_lh:.3f} | InvLH={post_inv}"
        print(" ", msg)


if __name__ == "__main__":
    argp = argparse.ArgumentParser(description="Evaluate OMR MusicXML accuracy across benchmark suite or single pair")
    argp.add_argument("--benchmark-dir", default=BENCHMARK_DIR, help="Root folder containing <song>/ benchmark suites")
    argp.add_argument("--engine", default=None, help="Filter prediction engine label (e.g. homr, audiveris)")
    argp.add_argument(
        "--run-omr",
        choices=["homr", "audiveris", "all"],
        default=None,
        help="Generate missing OMR outputs before scoring ('all' runs both homr and audiveris)",
    )
    argp.add_argument("--force-rerun", action="store_true", help="Re-run OMR even if cached predictions already exist")
    argp.add_argument("--include-legacy", action="store_true", help="Include any legacy cached files (e.g. _oemer) in report")
    argp.add_argument("--gt", default=None, help="Optional explicit Ground Truth MusicXML path (single-pair mode)")
    argp.add_argument("--pred", default=None, help="Optional explicit predicted MusicXML path (single-pair mode)")
    argp.add_argument("--name", default="Custom Comparison")
    argp.add_argument("--no-postprocess", action="store_true")
    args = argp.parse_args()

    if args.gt and args.pred:
        if not os.path.exists(args.gt):
            print(f"Ground truth file missing: {args.gt}")
            sys.exit(1)
        evaluate_omr(args.gt, args.pred, args.name, with_postprocess=not args.no_postprocess)
    else:
        evaluate_benchmark_suite(
            benchmark_dir=args.benchmark_dir,
            engine_filter=args.engine,
            run_omr=args.run_omr,
            with_postprocess=not args.no_postprocess,
            force_rerun=args.force_rerun,
            include_legacy=args.include_legacy,
        )
