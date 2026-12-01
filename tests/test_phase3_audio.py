import os
import unittest
from unittest.mock import patch

from src.app.main import ScoreSession, UploadedPart, _evaluate_practice_sync
from src.audio.benchmark_audio import run_audio_benchmark
from src.audio.pitch_tracker import PitchTracker, clean_detected_notes
from src.audio.score_follower import ScoreFollower


class TestPhase3AudioPractice(unittest.TestCase):
    def test_clean_detected_notes_merges_sustain_splits_but_keeps_real_repeats(self):
        events = [
            # Simulated basic-pitch buffer split across a 2s sustained C4
            {"midi": 60, "note": "C4", "confidence": 0.75, "start_time": 0.01, "end_time": 1.64},
            {"midi": 60, "note": "C4", "confidence": 0.77, "start_time": 1.65, "end_time": 1.99},
            # Genuine repeated staccato C4 struck 120ms later (must NOT be merged)
            {"midi": 60, "note": "C4", "confidence": 0.80, "start_time": 2.12, "end_time": 2.35},
        ]
        cleaned = clean_detected_notes(events)
        self.assertEqual(len(cleaned), 2)
        self.assertAlmostEqual(cleaned[0]["start_time"], 0.01, places=2)
        self.assertAlmostEqual(cleaned[0]["end_time"], 1.99, places=2)
        self.assertAlmostEqual(cleaned[1]["start_time"], 2.12, places=2)

    def test_clean_detected_notes_suppresses_harmonic_overtone_while_keeping_real_octaves(self):
        # Exact pattern seen on data/audio/test/chord_C_major_CEGC.wav:
        # C5 is real (long sustain 1.96s); C6 is a short weak harmonic ghost (0.43s, conf 0.55)
        events = [
            {"midi": 60, "note": "C4", "confidence": 0.66, "start_time": 0.01, "end_time": 1.97},
            {"midi": 64, "note": "E4", "confidence": 0.78, "start_time": 0.01, "end_time": 1.97},
            {"midi": 67, "note": "G4", "confidence": 0.74, "start_time": 0.01, "end_time": 1.97},
            {"midi": 72, "note": "C5", "confidence": 0.60, "start_time": 0.01, "end_time": 1.97},
            {"midi": 84, "note": "C6", "confidence": 0.55, "start_time": 0.01, "end_time": 0.44},
        ]
        cleaned = clean_detected_notes(events)
        midis = [e["midi"] for e in cleaned]
        self.assertEqual(midis, [60, 64, 67, 72])

    def test_score_follower_multi_measure_window_and_chord_stagger(self):
        roll_data = {
            "notes": [
                # M1: C major arpeggio
                {"midi": 60, "note": "C4", "start_beat": 0.0, "duration_beats": 1.0, "part_index": 0, "measure": 1},
                {"midi": 64, "note": "E4", "start_beat": 1.0, "duration_beats": 1.0, "part_index": 0, "measure": 1},
                {"midi": 67, "note": "G4", "start_beat": 2.0, "duration_beats": 1.0, "part_index": 0, "measure": 1},
                # M2: F major block chord + LH bass
                {"midi": 41, "note": "F2", "start_beat": 4.0, "duration_beats": 2.0, "part_index": 1, "measure": 2},
                {"midi": 65, "note": "F4", "start_beat": 4.0, "duration_beats": 2.0, "part_index": 0, "measure": 2},
                {"midi": 69, "note": "A4", "start_beat": 4.0, "duration_beats": 2.0, "part_index": 0, "measure": 2},
                {"midi": 72, "note": "C5", "start_beat": 4.0, "duration_beats": 2.0, "part_index": 0, "measure": 2},
                # M3: G7 block chord
                {"midi": 43, "note": "G2", "start_beat": 8.0, "duration_beats": 2.0, "part_index": 1, "measure": 3},
                {"midi": 67, "note": "G4", "start_beat": 8.0, "duration_beats": 2.0, "part_index": 0, "measure": 3},
                {"midi": 71, "note": "B4", "start_beat": 8.0, "duration_beats": 2.0, "part_index": 0, "measure": 3},
            ]
        }

        # Performed M2-M3 with human chord stagger (A4 arrives 15ms before F4, C5 25ms later)
        played = [
            {"midi": 69, "start_time": 0.00, "end_time": 0.8},
            {"midi": 41, "start_time": 0.01, "end_time": 0.8},
            {"midi": 65, "start_time": 0.015, "end_time": 0.8},
            {"midi": 72, "start_time": 0.025, "end_time": 0.8},
            {"midi": 71, "start_time": 1.10, "end_time": 1.8},
            {"midi": 43, "start_time": 1.11, "end_time": 1.8},
            {"midi": 67, "start_time": 1.12, "end_time": 1.8},
        ]
        follower = ScoreFollower()
        region = follower.find_target_region(played, roll_data, hand="both")
        self.assertTrue(region["matched"])
        self.assertEqual(region["measure_start"], 2)
        self.assertEqual(region["measure_end"], 3)

        target_notes = [n for n in roll_data["notes"] if 2 <= n["measure"] <= 3]
        grade = follower.grade_region(played, target_notes)
        self.assertEqual(len(grade["correct_events"]), 7)
        self.assertEqual(grade["missing_events"], [])
        self.assertEqual(grade["extra_events"], [])
        self.assertEqual(grade["sequence_accuracy"], 1.0)

    def test_score_follower_preserves_rapid_run_notes_and_catches_missed_repeats(self):
        # 1) Rapid run (Mo M34 style: E5 -> F5 -> A5 within <60ms)
        rapid_score = [
            {"midi": 76, "note": "E5", "start_beat": 0.0, "duration_beats": 0.125, "part_index": 0, "measure": 34},
            {"midi": 77, "note": "F5", "start_beat": 0.125, "duration_beats": 0.125, "part_index": 0, "measure": 34},
            {"midi": 81, "note": "A5", "start_beat": 0.25, "duration_beats": 0.125, "part_index": 0, "measure": 34},
        ]
        fast_played_all = [
            {"midi": 77, "start_time": 0.00, "end_time": 0.18},  # slightly early F5 inside 40ms window
            {"midi": 76, "start_time": 0.02, "end_time": 0.18},
            {"midi": 81, "start_time": 0.04, "end_time": 0.25},
        ]
        follower = ScoreFollower()
        g_all = follower.grade_region(fast_played_all, rapid_score)
        self.assertEqual(len(g_all["correct_events"]), 3)
        self.assertEqual(g_all["missing_events"], [])

        # Skipping F5 inside rapid run must be flagged missing (must NOT collapse rapid run into E5)
        fast_played_skipped = [
            {"midi": 76, "start_time": 0.00, "end_time": 0.18},
            {"midi": 81, "start_time": 0.04, "end_time": 0.25},
        ]
        g_skip = follower.grade_region(fast_played_skipped, rapid_score)
        self.assertEqual([x["midi"] for x in g_skip["missing_events"]], [77])

        # 2) Repeated notes in score: C4 -> E4 -> C4; playing only C4 -> E4 must report 1 missing C4
        rep_score = [
            {"midi": 60, "note": "C4", "start_beat": 0.0, "duration_beats": 1.0, "part_index": 0, "measure": 1},
            {"midi": 64, "note": "E4", "start_beat": 1.0, "duration_beats": 1.0, "part_index": 0, "measure": 1},
            {"midi": 60, "note": "C4", "start_beat": 2.0, "duration_beats": 1.0, "part_index": 0, "measure": 1},
        ]
        g_rep = follower.grade_region(
            [
                {"midi": 60, "start_time": 0.0, "end_time": 0.4},
                {"midi": 64, "start_time": 0.5, "end_time": 0.9},
            ],
            rep_score,
        )
        self.assertEqual(len(g_rep["correct_events"]), 2)
        self.assertEqual([x["midi"] for x in g_rep["missing_events"]], [60])

    def test_evaluate_practice_hand_filter_and_ui_dropdown(self):
        session = ScoreSession(
            session_id="p3_demo",
            filename="demo.musicxml",
            musicxml_path="demo.musicxml",
            musicxml_name="demo.musicxml",
            omr_engine="homr",
            roll_data={
                "notes": [
                    {"midi": 64, "note": "E4", "start_beat": 0.0, "duration_beats": 1.0, "part_index": 0, "measure": 1},
                    {"midi": 67, "note": "G4", "start_beat": 1.0, "duration_beats": 1.0, "part_index": 0, "measure": 1},
                    {"midi": 48, "note": "C3", "start_beat": 0.0, "duration_beats": 2.0, "part_index": 1, "measure": 1},
                ]
            },
            analysis={},
        )

        class _FakeTracker:
            def detect_from_file(self, _path):
                # Player practiced RH (E4, G4) + hit 1 extra wrong key F4 (65)
                return [
                    {"midi": 64, "note": "E4", "confidence": 0.88, "start_time": 0.0, "end_time": 0.4},
                    {"midi": 65, "note": "F4", "confidence": 0.82, "start_time": 0.25, "end_time": 0.45},
                    {"midi": 67, "note": "G4", "confidence": 0.87, "start_time": 0.5, "end_time": 0.9},
                ]

        audio_part = UploadedPart(filename="rh.wav", content=b"RIFF0000WAVE")
        with patch("src.app.main._get_pitch_tracker", return_value=_FakeTracker()):
            res_rh = _evaluate_practice_sync(session, audio_part, "auto", target_hand="rh")
            res_both = _evaluate_practice_sync(session, audio_part, "auto", target_hand="both")

        self.assertEqual(res_rh["target_hand"], "rh")
        self.assertEqual(len(res_rh["correct"]), 2)
        self.assertEqual(res_rh["missing"], [])
        self.assertEqual([x["midi"] for x in res_rh["ghost_notes"]], [65])
        self.assertEqual(len(res_rh["note_feedback"]), 2)
        self.assertEqual(res_rh["measure_summaries"][0]["extra"], 1)
        self.assertEqual([x["midi"] for x in res_both["missing"]], [48])
        self.assertGreater(res_both["region_end_beat"], res_both["measure_start_beat"])

        with open(os.path.join("src", "ui", "index.html"), encoding="utf-8") as fh:
            html = fh.read()
        with open(os.path.join("src", "ui", "js", "app.js"), encoding="utf-8") as fh:
            js = fh.read()
        self.assertIn('id="practice-hand-dropdown"', html)
        self.assertIn('id="practice-hand-menu"', html)
        self.assertIn('data-hand="cover"', html)
        self.assertIn('id="res-measure-strip"', html)
        self.assertIn('id="btn-play-practice-range"', html)
        self.assertIn('id="btn-toggle-overlay"', html)
        self.assertNotIn('id="res-correct-notes"', html)
        self.assertIn("không nên đạp pedal", html.lower())
        self.assertIn('formData.append("target_hand"', js)

    def test_benchmark_audio_suite_clean_improvement_and_alignment(self):
        rep = run_audio_benchmark(run_wav_inference=False, include_demo_haru=False)
        nc = rep["note_cleanup"]
        al = rep["alignment"]
        self.assertEqual(nc["files_evaluated"], 11)
        self.assertGreater(nc["clean_event_f1"], nc["raw_event_f1"])
        self.assertEqual(nc["clean_exact_files"], 11)
        self.assertGreaterEqual(al["alignment_cases"], 6)
        self.assertEqual(al["region_hit_rate"], 1.0)
        self.assertEqual(al["rejection_passed"], al["rejection_checks"])

    def test_pitch_tracker_prefers_onnx_and_clears_tf_legacy_keras_flag(self):
        from types import SimpleNamespace

        os.environ["TF_USE_LEGACY_KERAS"] = "1"
        loaded_paths = []

        class _FakeModel:
            def __init__(self, p):
                loaded_paths.append(str(p))

        fake_bp = SimpleNamespace(
            FilenameSuffix=SimpleNamespace(onnx="onnx", tflite="tflite"),
            ICASSP_2022_MODEL_PATH="fake_tf_savedmodel",
            build_icassp_2022_model_path=lambda sfx: f"fake_model.{sfx}",
        )
        fake_bp_inf = SimpleNamespace(Model=_FakeModel, predict=lambda *a, **k: (None, None, []))

        with patch.dict("sys.modules", {"basic_pitch": fake_bp, "basic_pitch.inference": fake_bp_inf}):
            with patch(
                "src.audio.pitch_tracker.importlib.util.find_spec",
                side_effect=lambda name: object() if name == "onnxruntime" else None,
            ):
                with patch("src.audio.pitch_tracker.os.path.exists", return_value=True):
                    tracker = PitchTracker()
                    m1 = tracker._get_model()
                    m2 = tracker._get_model()

        self.assertIs(m1, m2)
        self.assertEqual(loaded_paths, ["fake_model.onnx"])
        self.assertNotIn("TF_USE_LEGACY_KERAS", os.environ)

    def test_boundary_carryover_downbeat_and_pickup_not_flagged_wrong(self):
        follower = ScoreFollower()
        # Measure 1: 5 RH notes (Haru Haru opening pickup/melody), Measure 2 starts on LH C3 + RH B4
        m1_notes = [
            {"midi": 71, "note": "B4", "start_beat": 1.5, "duration_beats": 0.5, "measure": 1, "part_index": 0},
            {"midi": 74, "note": "D5", "start_beat": 2.0, "duration_beats": 0.5, "measure": 1, "part_index": 0},
            {"midi": 76, "note": "E5", "start_beat": 2.5, "duration_beats": 0.5, "measure": 1, "part_index": 0},
            {"midi": 78, "note": "F#5", "start_beat": 3.0, "duration_beats": 0.5, "measure": 1, "part_index": 0},
            {"midi": 74, "note": "D5", "start_beat": 3.5, "duration_beats": 0.5, "measure": 1, "part_index": 0},
        ]
        m2_notes = [
            {"midi": 48, "note": "C3", "start_beat": 4.0, "duration_beats": 1.0, "measure": 2, "part_index": 1},
            {"midi": 71, "note": "B4", "start_beat": 4.0, "duration_beats": 1.0, "measure": 2, "part_index": 0},
            {"midi": 55, "note": "G3", "start_beat": 5.0, "duration_beats": 1.0, "measure": 2, "part_index": 1},
        ]

        # 1) Player plays M1 + resolves onto opening LH C3 of M2 (exact Haru_Haru_m1 scenario)
        played_with_c3 = [
            {"midi": 71, "start_time": 0.50, "end_time": 0.78, "confidence": 0.85},
            {"midi": 74, "start_time": 0.85, "end_time": 1.12, "confidence": 0.85},
            {"midi": 76, "start_time": 1.20, "end_time": 1.48, "confidence": 0.85},
            {"midi": 78, "start_time": 1.55, "end_time": 1.82, "confidence": 0.85},
            {"midi": 74, "start_time": 1.90, "end_time": 2.18, "confidence": 0.85},
            {"midi": 48, "start_time": 2.30, "end_time": 2.95, "confidence": 0.82},
        ]
        res_ok = follower.grade_region(played_with_c3, m1_notes, trailing_notes=m2_notes)
        self.assertEqual(res_ok["missing_events"], [])
        self.assertEqual(res_ok["extra_events"], [])
        self.assertEqual(res_ok["ghost_notes"], [])
        self.assertEqual(res_ok["sequence_accuracy"], 1.0)
        self.assertEqual([m["measure"] for m in res_ok["measure_summaries"]], [1])
        self.assertEqual(res_ok["measure_summaries"][0]["status"], "good")
        c3_fb = [f for f in res_ok["note_feedback"] if f["midi"] == 48 and f["measure"] == 2]
        self.assertEqual(len(c3_fb), 1)
        self.assertEqual(c3_fb[0]["status"], "correct")

        # 2) Player plays M1 + WRONG note C#3 (midi 49) at M2 downbeat -> MUST still be flagged extra!
        played_wrong = played_with_c3[:-1] + [
            {"midi": 49, "start_time": 2.30, "end_time": 2.95, "confidence": 0.82}
        ]
        res_bad = follower.grade_region(played_wrong, m1_notes, trailing_notes=m2_notes)
        self.assertEqual([e["midi"] for e in res_bad["extra_events"]], [49])
        self.assertEqual(len(res_bad["ghost_notes"]), 1)

        # 3) Leading pickup: player plays last D5 of M1 before playing M2
        played_m2_with_pickup = [
            {"midi": 74, "start_time": 0.40, "end_time": 0.68, "confidence": 0.85},
            {"midi": 48, "start_time": 0.80, "end_time": 1.40, "confidence": 0.85},
            {"midi": 71, "start_time": 0.82, "end_time": 1.40, "confidence": 0.85},
            {"midi": 55, "start_time": 1.50, "end_time": 2.10, "confidence": 0.85},
        ]
        res_pickup = follower.grade_region(played_m2_with_pickup, m2_notes, leading_notes=m1_notes[-2:])
        self.assertEqual(res_pickup["missing_events"], [])
        self.assertEqual(res_pickup["extra_events"], [])
        self.assertEqual(res_pickup["sequence_accuracy"], 1.0)
        self.assertEqual([m["measure"] for m in res_pickup["measure_summaries"]], [2])

    def test_cover_harmonic_lh_and_two_hand_rh_filter(self):
        from src.audio.score_follower import filter_detected_notes_for_hand, filter_score_notes_by_hand

        follower = ScoreFollower()
        # Sheet: M1 is Cmaj9 (LH writes C3-G3-D4-E4, RH plays B4-G5-F#5-D5)
        #        M2 is Dadd9 (LH writes D3-A3-E4-F#4, RH plays A4-G5-F#5-D5)
        score_notes = [
            # Measure 1
            {"midi": 48, "note": "C3", "start_beat": 0.0, "duration_beats": 0.5, "measure": 1, "part_index": 1},
            {"midi": 55, "note": "G3", "start_beat": 0.5, "duration_beats": 0.5, "measure": 1, "part_index": 1},
            {"midi": 62, "note": "D4", "start_beat": 1.0, "duration_beats": 0.5, "measure": 1, "part_index": 1},
            {"midi": 64, "note": "E4", "start_beat": 1.5, "duration_beats": 2.5, "measure": 1, "part_index": 1},
            {"midi": 71, "note": "B4", "start_beat": 0.0, "duration_beats": 1.5, "measure": 1, "part_index": 0},
            {"midi": 79, "note": "G5", "start_beat": 2.0, "duration_beats": 0.5, "measure": 1, "part_index": 0},
            {"midi": 78, "note": "F#5", "start_beat": 2.5, "duration_beats": 0.5, "measure": 1, "part_index": 0},
            {"midi": 74, "note": "D5", "start_beat": 3.0, "duration_beats": 1.0, "measure": 1, "part_index": 0},
            # Measure 2
            {"midi": 50, "note": "D3", "start_beat": 4.0, "duration_beats": 0.5, "measure": 2, "part_index": 1},
            {"midi": 57, "note": "A3", "start_beat": 4.5, "duration_beats": 0.5, "measure": 2, "part_index": 1},
            {"midi": 64, "note": "E4", "start_beat": 5.0, "duration_beats": 0.5, "measure": 2, "part_index": 1},
            {"midi": 66, "note": "F#4", "start_beat": 5.5, "duration_beats": 2.5, "measure": 2, "part_index": 1},
            {"midi": 69, "note": "A4", "start_beat": 4.0, "duration_beats": 1.5, "measure": 2, "part_index": 0},
            {"midi": 79, "note": "G5", "start_beat": 6.0, "duration_beats": 0.5, "measure": 2, "part_index": 0},
            {"midi": 78, "note": "F#5", "start_beat": 6.5, "duration_beats": 0.5, "measure": 2, "part_index": 0},
            {"midi": 74, "note": "D5", "start_beat": 7.0, "duration_beats": 1.0, "measure": 2, "part_index": 0},
        ]

        # Player customizes LH: plays C3 - G3 - C4 - G3 in M1, and octave-shifted D2 - A2 in M2!
        cover_audio = [
            {"midi": 48, "start_time": 0.00, "end_time": 0.35, "confidence": 0.85},  # C3
            {"midi": 71, "start_time": 0.02, "end_time": 0.90, "confidence": 0.88},  # B4
            {"midi": 55, "start_time": 0.35, "end_time": 0.70, "confidence": 0.85},  # G3
            {"midi": 60, "start_time": 0.70, "end_time": 1.05, "confidence": 0.85},  # C4 (not in sheet, valid C chord!)
            {"midi": 55, "start_time": 1.05, "end_time": 1.40, "confidence": 0.85},  # G3 repeat
            {"midi": 79, "start_time": 1.40, "end_time": 1.72, "confidence": 0.88},  # G5
            {"midi": 78, "start_time": 1.75, "end_time": 2.08, "confidence": 0.88},  # F#5
            {"midi": 74, "start_time": 2.10, "end_time": 2.70, "confidence": 0.88},  # D5
            {"midi": 38, "start_time": 2.80, "end_time": 3.40, "confidence": 0.85},  # D2 (octave down!)
            {"midi": 69, "start_time": 2.82, "end_time": 3.70, "confidence": 0.88},  # A4
            {"midi": 45, "start_time": 3.30, "end_time": 4.00, "confidence": 0.85},  # A2 (octave down!)
            {"midi": 79, "start_time": 4.20, "end_time": 4.52, "confidence": 0.88},  # G5
            {"midi": 78, "start_time": 4.55, "end_time": 4.88, "confidence": 0.88},  # F#5
            {"midi": 74, "start_time": 4.90, "end_time": 5.50, "confidence": 0.88},  # D5
        ]

        # 1) Strict mode penalizes custom LH heavily, whereas Cover mode scores 100%!
        strict_res = follower.grade_region(cover_audio, score_notes, accompaniment_mode="strict")
        self.assertLess(strict_res["sequence_accuracy"], 0.75)

        cover_res = follower.grade_region(
            cover_audio,
            score_notes,
            accompaniment_mode="harmonic",
            full_score_notes=score_notes,
        )
        self.assertEqual(cover_res["missing_events"], [])
        self.assertEqual(cover_res["extra_events"], [])
        self.assertEqual(cover_res["sequence_accuracy"], 1.0)

        # 2) Dissonant out-of-chord LH note (C#2 = midi 37 during Cmaj9 M1) MUST still be caught!
        clashing_audio = cover_audio + [{"midi": 37, "start_time": 0.50, "end_time": 0.85, "confidence": 0.85}]
        clash_res = follower.grade_region(
            clashing_audio,
            score_notes,
            accompaniment_mode="harmonic",
            full_score_notes=score_notes,
        )
        self.assertEqual([e["midi"] for e in clash_res["extra_events"]], [37])

        # 3) RH-only practice on two-hand recording ignores LH bass notes automatically
        rh_filtered = filter_detected_notes_for_hand(cover_audio, score_notes, hand="rh")
        rh_score = filter_score_notes_by_hand(score_notes, hand="rh")
        rh_res = follower.grade_region(rh_filtered, rh_score)
        self.assertEqual(rh_res["missing_events"], [])
        self.assertEqual(rh_res["extra_events"], [])
        self.assertEqual(rh_res["sequence_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
