"""
Audio & Score Alignment Benchmark Suite for Phase 3.

Evaluates:
1. Note detection & artifact cleanup (re-attack split merging + octave overtone suppression)
   against `data/audio/test/ground_truth.txt` (via cached `basic_pitch_report.txt` or live inference).
2. `ScoreFollower` multi-measure DTW alignment & sequence grading across real benchmark `.mxl`
   scores (chords with onset stagger, 1–4 bar excerpts, rapid *Mơ*-style runs, single-hand filters,
   and unrelated negative clips).

Usage:
    python src/audio/benchmark_audio.py              # Offline fast suite + cached report comparison
    python src/audio/benchmark_audio.py --live-wav   # Re-run Spotify basic-pitch on data/audio/test/*.wav
    python src/audio/benchmark_audio.py --demo-haru  # Probe data/audio/demo/Haru_haru* recordings
"""

from __future__ import annotations

import argparse
from collections import Counter
import os
import re
import sys
from typing import Any

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.audio.pitch_tracker import clean_detected_notes
from src.audio.score_follower import ScoreFollower, filter_score_notes_by_hand
from src.omr.compare_omr import _load_xml_root, _note_midi

_STEP_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_ASCII_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _note_name_to_midi(name: str) -> int:
    s = name.strip().replace("♯", "#").replace("♭", "b")
    m = re.match(r"^([A-Ga-g])([#b]?)(-?\d)$", s)
    if not m:
        raise ValueError(f"Unrecognized note name: {name}")
    step, acc, oct_str = m.group(1).upper(), m.group(2), m.group(3)
    alter = 1 if acc == "#" else (-1 if acc == "b" else 0)
    return (int(oct_str) + 1) * 12 + _STEP_TO_PC[step] + alter


def _load_synthetic_ground_truth(gt_path: str) -> dict[str, list[int]]:
    gt: dict[str, list[int]] = {}
    with open(gt_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or ":" not in line:
                continue
            fname, notes_str = line.split(":", 1)
            midis = [_note_name_to_midi(tok) for tok in notes_str.split(",") if tok.strip()]
            gt[fname.strip()] = midis
    return gt


def _parse_cached_basic_pitch_report(report_path: str) -> dict[str, list[dict[str, Any]]]:
    parsed: dict[str, list[dict[str, Any]]] = {}
    current_file: str | None = None
    event_re = re.compile(
        r"->\s*([A-G][#b]?-?\d)\s*\(MIDI\s*(\d+)\)\s*\|\s*Conf:\s*([\d.]+)\s*\|\s*Time:\s*([\d.]+)s\s*-\s*([\d.]+)s"
    )
    with open(report_path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("File: "):
                current_file = line.split("File: ", 1)[1].strip()
                parsed[current_file] = []
            elif current_file:
                m = event_re.search(line)
                if m:
                    parsed[current_file].append(
                        {
                            "note": m.group(1),
                            "midi": int(m.group(2)),
                            "confidence": float(m.group(3)),
                            "start_time": float(m.group(4)),
                            "end_time": float(m.group(5)),
                        }
                    )
    return parsed


def _multiset_f1(expected_midis: list[int], predicted_midis: list[int]) -> dict[str, float]:
    exp_c = Counter(expected_midis)
    pred_c = Counter(predicted_midis)
    tp = sum((exp_c & pred_c).values())
    prec = tp / len(predicted_midis) if predicted_midis else (1.0 if not expected_midis else 0.0)
    rec = tp / len(expected_midis) if expected_midis else (1.0 if not predicted_midis else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "exact_match": float(exp_c == pred_c)}


def _extract_roll_notes_from_mxl(score_path: str) -> dict[str, Any]:
    root = _load_xml_root(score_path)
    parts = root.findall(".//part")
    if not parts:
        return {"notes": []}

    multi_part = len(parts) >= 2
    parsed_parts = parts[:2] if multi_part else [parts[0]]
    notes: list[dict[str, Any]] = []

    for p_idx, part_el in enumerate(parsed_parts):
        divisions = 1
        beats_per_measure = 4.0
        beat_base = 0.0
        for m_idx, m_el in enumerate(part_el.findall("measure"), start=1):
            raw_num = (m_el.attrib.get("number") or "").strip()
            measure_num = int(raw_num) if raw_num.isdigit() else m_idx
            cursor = beat_base
            last_start = beat_base
            for child in m_el:
                if child.tag == "attributes":
                    d = child.findtext("divisions")
                    if d:
                        divisions = max(1, int(float(d)))
                    b_txt = child.findtext("time/beats")
                    bt_txt = child.findtext("time/beat-type")
                    if b_txt and bt_txt:
                        beats_per_measure = int(b_txt) * (4.0 / int(bt_txt))
                elif child.tag == "backup":
                    dur = child.findtext("duration")
                    if dur:
                        cursor -= float(dur) / divisions
                elif child.tag == "forward":
                    dur = child.findtext("duration")
                    if dur:
                        cursor += float(dur) / divisions
                elif child.tag == "note":
                    if child.find("grace") is not None:
                        midi = _note_midi(child)
                        if midi is not None:
                            staff_txt = child.findtext("staff")
                            hand_idx = p_idx if multi_part else (1 if staff_txt == "2" else 0)
                            notes.append(
                                {
                                    "midi": midi,
                                    "note": f"{_ASCII_NAMES[midi % 12]}{(midi // 12) - 1}",
                                    "start_beat": round(max(0.0, cursor), 4),
                                    "duration_beats": 0.1,
                                    "part_index": hand_idx,
                                    "measure": measure_num,
                                }
                            )
                        continue
                    dur_txt = child.findtext("duration")
                    if not dur_txt:
                        continue
                    dur_beats = float(dur_txt) / divisions
                    is_chord = child.find("chord") is not None
                    start_beat = last_start if is_chord else cursor
                    if not is_chord:
                        last_start = start_beat
                        cursor += dur_beats
                    if child.find("rest") is not None:
                        continue
                    midi = _note_midi(child)
                    if midi is None:
                        continue
                    staff_txt = child.findtext("staff")
                    hand_idx = p_idx if multi_part else (1 if staff_txt == "2" else 0)
                    notes.append(
                        {
                            "midi": midi,
                            "note": f"{_ASCII_NAMES[midi % 12]}{(midi // 12) - 1}",
                            "start_beat": round(max(0.0, start_beat), 4),
                            "duration_beats": round(dur_beats, 4),
                            "part_index": hand_idx,
                            "measure": measure_num,
                        }
                    )
            beat_base += beats_per_measure

    notes.sort(key=lambda x: (x["start_beat"], x["part_index"], x["midi"]))
    return {"notes": notes}


def _simulate_performance(
    notes: list[dict[str, Any]],
    bpm: float = 84.0,
    stagger_sec: float = 0.018,
    split_long: bool = False,
    add_overtone: bool = False,
) -> list[dict[str, Any]]:
    sec_per_beat = 60.0 / bpm
    base_beat = min(n["start_beat"] for n in notes)
    out: list[dict[str, Any]] = []
    for idx, n in enumerate(notes):
        t0 = max(0.0, (n["start_beat"] - base_beat) * sec_per_beat)
        # Apply small realistic human hand-stagger within +/- stagger_sec
        jitter = ((idx % 3) - 1) * (stagger_sec * 0.5)
        t_start = max(0.0, t0 + jitter)
        dur = max(0.12, n.get("duration_beats", 0.5) * sec_per_beat)
        if split_long and dur >= 0.45 and idx % 4 == 0:
            cut = dur * 0.7
            out.append({"midi": n["midi"], "confidence": 0.78, "start_time": t_start, "end_time": t_start + cut})
            out.append({"midi": n["midi"], "confidence": 0.76, "start_time": t_start + cut + 0.01, "end_time": t_start + dur})
        else:
            out.append({"midi": n["midi"], "confidence": 0.78, "start_time": t_start, "end_time": t_start + dur})
        if add_overtone and dur >= 0.9 and idx % 5 == 0:
            out.append({"midi": min(108, n["midi"] + 12), "confidence": 0.54, "start_time": t_start, "end_time": t_start + 0.32})
    return sorted(out, key=lambda x: (x["start_time"], x["midi"]))


def evaluate_note_cleanup_suite(run_live_wav: bool = False) -> dict[str, Any]:
    test_dir = os.path.join(PROJECT_ROOT, "data", "audio", "test")
    gt_path = os.path.join(test_dir, "ground_truth.txt")
    report_path = os.path.join(test_dir, "basic_pitch_report.txt")
    gt = _load_synthetic_ground_truth(gt_path)

    if run_live_wav:
        from src.audio.pitch_tracker import PitchTracker

        tracker = PitchTracker(clean_artifacts=False)
        raw_by_file = {
            fname: tracker.detect_from_file(os.path.join(test_dir, fname))
            for fname in sorted(gt.keys())
            if os.path.exists(os.path.join(test_dir, fname))
        }
    else:
        raw_by_file = _parse_cached_basic_pitch_report(report_path)

    raw_scores: list[dict[str, float]] = []
    clean_scores: list[dict[str, float]] = []
    for fname, exp_midis in sorted(gt.items()):
        raw_events = raw_by_file.get(fname, [])
        cleaned_events = clean_detected_notes(raw_events)
        raw_scores.append(_multiset_f1(exp_midis, [int(e["midi"]) for e in raw_events]))
        clean_scores.append(_multiset_f1(exp_midis, [int(e["midi"]) for e in cleaned_events]))

    n = max(len(raw_scores), 1)
    return {
        "files_evaluated": len(raw_scores),
        "raw_event_f1": round(sum(s["f1"] for s in raw_scores) / n, 4),
        "raw_exact_files": int(sum(s["exact_match"] for s in raw_scores)),
        "clean_event_f1": round(sum(s["f1"] for s in clean_scores) / n, 4),
        "clean_exact_files": int(sum(s["exact_match"] for s in clean_scores)),
    }


def evaluate_alignment_benchmark_suite() -> dict[str, Any]:
    bench_dir = os.path.join(PROJECT_ROOT, "data", "piano_sheet", "benchmark")
    follower = ScoreFollower()
    candidates = [
        ("cause_i_love_you", os.path.join(bench_dir, "cause_i_love_you", "cause-i-love-you.mxl"), [(1, 2, "both"), (1, 4, "both"), (5, 7, "rh")]),
        ("mo", os.path.join(bench_dir, "mo", "mo.mxl"), [(3, 4, "both"), (33, 35, "rh"), (9, 12, "lh")]),
        ("vet_mua", os.path.join(bench_dir, "vet_mua", "vet-mua.mxl"), [(1, 3, "both"), (8, 10, "both")]),
    ]

    cases_run = 0
    region_hits = 0
    grade_f1s: list[float] = []
    rejection_checks = 0
    rejection_passed = 0

    for label, path, windows in candidates:
        if not os.path.isfile(path):
            continue
        roll_data = _extract_roll_notes_from_mxl(path)
        all_notes = roll_data.get("notes", [])
        if not all_notes:
            continue

        for m_start, m_end, hand in windows:
            hand_notes = filter_score_notes_by_hand(all_notes, hand=hand)
            excerpt = [n for n in hand_notes if m_start <= int(n["measure"]) <= m_end]
            if len(excerpt) < 3:
                continue

            sim_events = _simulate_performance(
                excerpt, bpm=78.0, stagger_sec=0.025, split_long=True, add_overtone=True
            )
            cleaned = clean_detected_notes(sim_events)
            region = follower.find_target_region(cleaned, roll_data, hand=hand)
            grade = follower.grade_region(cleaned, [n for n in hand_notes if region["measure_start"] <= n["measure"] <= region["measure_end"]])

            cases_run += 1
            overlap = (
                region["matched"]
                and region["measure_start"] <= m_end
                and region["measure_end"] >= m_start
            )
            if overlap:
                region_hits += 1
            grade_f1s.append(grade["sequence_accuracy"])

        # Negative control: random far-away bass noise should be rejected (`matched=False`)
        noise = [
            {"midi": 22 + (k % 5) * 3, "confidence": 0.75, "start_time": k * 0.25, "end_time": k * 0.25 + 0.2}
            for k in range(8)
        ]
        neg = follower.find_target_region(noise, roll_data, hand="both")
        rejection_checks += 1
        if not neg["matched"]:
            rejection_passed += 1

    return {
        "alignment_cases": cases_run,
        "region_hit_rate": round(region_hits / max(cases_run, 1), 4),
        "avg_sequence_f1": round(sum(grade_f1s) / max(len(grade_f1s), 1), 4),
        "rejection_checks": rejection_checks,
        "rejection_passed": rejection_passed,
    }


def probe_demo_haru_recordings() -> list[dict[str, Any]]:
    import tempfile
    from pydub import AudioSegment
    from src.audio.pitch_tracker import PitchTracker
    from src.omr.mxml_merge import merge_musicxml_files
    from src.parser.mxml_parser import MusicXMLParser

    raw_dir = os.path.join(PROJECT_ROOT, "data", "piano_sheet", "raw_musicxml")
    p1 = os.path.join(raw_dir, "haru_haru_1_audiveris.musicxml")
    p2 = os.path.join(raw_dir, "haru_haru_2_audiveris.musicxml")
    demo_dir = os.path.join(PROJECT_ROOT, "data", "audio", "demo")
    if not os.path.isfile(p1) or not os.path.isdir(demo_dir):
        return []

    with tempfile.TemporaryDirectory() as tmp_d:
        if os.path.isfile(p2):
            sheet_path = os.path.join(tmp_d, "haru_merged.musicxml")
            merge_musicxml_files([p1, p2], sheet_path)
        else:
            sheet_path = p1
        roll_data = MusicXMLParser().parse_to_roll(sheet_path)

    tracker = PitchTracker(clean_artifacts=True)
    follower = ScoreFollower()
    out = []

    for fname in sorted(os.listdir(demo_dir)):
        fpath = os.path.join(demo_dir, fname)
        if not os.path.isfile(fpath) or not fname.lower().endswith((".wav", ".m4a", ".mp4", ".mp3")):
            continue
        wav_tmp = fpath + ".tmp_bench.wav"
        try:
            AudioSegment.from_file(fpath).export(wav_tmp, format="wav")
            detected = tracker.detect_from_file(wav_tmp)
            region = follower.find_target_region(detected, roll_data, hand="both")
            out.append({"file": fname, "detected": len(detected), **region})
        finally:
            if os.path.exists(wav_tmp):
                os.remove(wav_tmp)
    return out


def run_audio_benchmark(run_wav_inference: bool = False, include_demo_haru: bool = False) -> dict[str, Any]:
    res = {
        "note_cleanup": evaluate_note_cleanup_suite(run_live_wav=run_wav_inference),
        "alignment": evaluate_alignment_benchmark_suite(),
    }
    if include_demo_haru:
        res["demo_haru"] = probe_demo_haru_recordings()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Piano AI Phase 3 Audio & Score Alignment Benchmark")
    parser.add_argument("--live-wav", action="store_true", help="Re-run basic-pitch on data/audio/test/*.wav")
    parser.add_argument("--demo-haru", action="store_true", help="Evaluate data/audio/demo/Haru_haru* against sheet")
    args = parser.parse_args()

    rep = run_audio_benchmark(run_wav_inference=args.live_wav, include_demo_haru=args.demo_haru)
    nc = rep["note_cleanup"]
    al = rep["alignment"]
    print("=== Phase 3 Note Cleanup Benchmark (data/audio/test) ===")
    print(
        f"Files: {nc['files_evaluated']} | Raw Event F1: {nc['raw_event_f1']:.3f} "
        f"(Exact {nc['raw_exact_files']}/{nc['files_evaluated']}) -> Cleaned Event F1: {nc['clean_event_f1']:.3f} "
        f"(Exact {nc['clean_exact_files']}/{nc['files_evaluated']})"
    )
    print("\n=== Phase 3 ScoreFollower Alignment Benchmark (Benchmark MXL) ===")
    print(
        f"Cases: {al['alignment_cases']} | Region Hit Rate: {al['region_hit_rate']:.1%} | "
        f"Avg Sequence F1: {al['avg_sequence_f1']:.3f} | Negative Rejections: {al['rejection_passed']}/{al['rejection_checks']}"
    )
    if "demo_haru" in rep:
        print("\n=== Real Demo Audio Probe (data/audio/demo) ===")
        for row in rep["demo_haru"]:
            print(row)


if __name__ == "__main__":
    main()
