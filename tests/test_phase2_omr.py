import contextlib
import io
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image

from src.config import get_pipeline_models_metadata
from src.omr.audiveris_runner import AudiverisRunner
from src.omr.compare_omr import (
    compute_omr_metrics,
    discover_benchmark_cases,
    evaluate_benchmark_suite,
)
from src.omr.homr_runner import HomrRunner
from src.omr.pdf_utils import render_pdf_to_pngs
from src.omr.postprocessor import (
    fix_roll_notes_lh_octave,
    postprocess_musicxml,
)
from src.omr.preprocessor import (
    MIN_PIXELS,
    preprocess_for_audiveris,
    strip_highlights_and_watermarks,
)

STEP_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _midi_of(note_el: ET.Element) -> int | None:
    p = note_el.find("pitch")
    if p is None:
        return None
    step = p.findtext("step")
    oct_t = p.findtext("octave")
    if not step or oct_t is None:
        return None
    alt_t = p.findtext("alter")
    return (int(oct_t) + 1) * 12 + STEP_SEMITONES[step] + (int(round(float(alt_t))) if alt_t else 0)


class TestPhase2OMRImprovements(unittest.TestCase):
    def test_smart_lh_guard_remaps_missed_mid_line_bass_clef_without_corrupting_valid_bass(self):
        # Synthetic Bb major score mimicking Vet_mua:
        # M1..2: legitimate G-clef LH lower than RH
        # M3..4: printed F-clef missed (still in G clef -> G4, D5, G5 >= RH)
        # M5..6: explicit F-clef printed (Bb2, F3, Bb3)
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0.3">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><key><fifths>-2</fifths></key><staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>2</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>F</step><octave>3</octave></pitch><duration>2</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="3">
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>5</voice><staff>2</staff></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>1</duration><voice>5</voice><staff>2</staff></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>1</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="4">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>5</voice><staff>2</staff></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>1</duration><voice>5</voice><staff>2</staff></note>
      <note><pitch><step>C</step><octave>6</octave></pitch><duration>1</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="5">
      <attributes><clef number="2"><sign>F</sign><line>4</line></clef></attributes>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>F</step><octave>3</octave></pitch><duration>2</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="6">
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>B</step><alter>-1</alter><octave>2</octave></pitch><duration>2</duration><voice>5</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "clef_test.musicxml")
            with open(p, "w", encoding="utf-8") as f:
                f.write(xml)

            rep1 = postprocess_musicxml(p, fix_lh_guard=True)
            self.assertTrue(rep1["modified"])
            self.assertEqual(rep1["lh_guard"]["fixed_measures"], ["3", "4"])
            self.assertEqual(rep1["lh_guard"]["mode"], "clef_remap")

            part = ET.parse(p).getroot().find(".//part")
            measures = part.findall("measure")

            # M1..2 untouched
            self.assertEqual([_midi_of(n) for n in measures[0].findall("note") if n.findtext("staff") == "2"], [55])
            # M3 clef F4 inserted & G4, D5, G5 -> Bb2(46), F3(53), Bb3(58)
            m3_clefs = [(c.attrib.get("number"), c.findtext("sign")) for c in measures[2].findall(".//clef")]
            self.assertEqual(m3_clefs, [("2", "F")])
            self.assertEqual([_midi_of(n) for n in measures[2].findall("note") if n.findtext("staff") == "2"], [46, 53, 58])
            # M4 -> Eb3(51), Bb3(58), Eb4(63)
            self.assertEqual([_midi_of(n) for n in measures[3].findall("note") if n.findtext("staff") == "2"], [51, 58, 63])
            # M5..6 explicit F clef measures preserved (F3=53, Bb2=46)
            self.assertEqual([_midi_of(n) for n in measures[4].findall("note") if n.findtext("staff") == "2"], [53])
            self.assertEqual([_midi_of(n) for n in measures[5].findall("note") if n.findtext("staff") == "2"], [46])

            # Second run must be completely idempotent
            rep2 = postprocess_musicxml(p, fix_lh_guard=True)
            self.assertFalse(rep2["modified"])

    def test_key_sync_and_outlier_filtering_preserve_voice_timing(self):
        normal_notes = "\n".join(
            f'<note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>'
            for _ in range(22)
        )
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0.3">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>7</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
      {normal_notes}
    </measure>
    <measure number="2">
      <attributes><key><fifths>3</fifths></key></attributes>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
    </measure>
    <measure number="3">
      <attributes><key><fifths>3</fifths></key></attributes>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>"""
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "keys_outliers.musicxml")
            with open(p, "w", encoding="utf-8") as f:
                f.write(xml)
            rep = postprocess_musicxml(p, fix_lh_guard=False)
            self.assertEqual(rep["key_sync"]["updated"], 1)
            self.assertEqual(rep["key_sync"]["dominant_fifths"], 3)
            self.assertEqual(rep["outliers"]["removed"], 1)

            m1 = ET.parse(p).getroot().find("./part/measure[@number='1']")
            self.assertEqual(m1.findtext("./attributes/key/fifths"), "3")
            first_note = m1.find("note")
            self.assertIsNotNone(first_note.find("rest"))
            self.assertIsNone(first_note.find("pitch"))

    def test_preprocessor_removes_pink_highlights_and_watermarks(self):
        arr = np.full((800, 600, 3), 255, dtype=np.uint8)
        # Crisp black ledger/note pixels so dark_p1 <= 5 (mimics crisp digital PNG/JPG like haru_haru_1.jpg)
        arr[100:130, 100:200] = [2, 2, 2]
        # Simulated MuseScore pale pink cursor highlight box
        arr[200:320, 100:260] = [252, 240, 240]
        # Dark staff line & notehead inside pink highlight box
        arr[240:243, 100:260] = [30, 30, 30]
        arr[250:253, 100:260] = [125, 118, 118]
        # Isolated tiny staccato dot & anti-aliased edge (must not be erased or split)
        arr[400:404, 300:304] = [35, 35, 35]
        # Faint gray watermark outside staff (e.g. TikTok handle)
        arr[650:680, 200:400] = [226, 226, 226]

        src = Image.fromarray(arr, mode="RGB")
        stripped = strip_highlights_and_watermarks(src)
        s_arr = np.asarray(stripped)

        # Pink background and faint watermark must map cleanly to pure white 255
        self.assertTrue(np.all(s_arr[210, 120] == 255))
        self.assertTrue(np.all(s_arr[660, 250] == 255))
        # Dark staff lines inside highlight and staccato dot must remain dark and unbroken
        self.assertLess(int(s_arr[241, 150, 0]), 80)
        self.assertLess(int(s_arr[251, 150, 0]), 160)
        self.assertLess(int(s_arr[401, 301, 0]), 60)

        out = preprocess_for_audiveris(src)
        self.assertGreaterEqual(out.width * out.height, MIN_PIXELS)

    def test_benchmark_discovery_and_mxl_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            song_dir = os.path.join(tmp, "sample_mxl_song")
            os.makedirs(song_dir)
            gt_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0.3"><part-list><score-part id="P1"><part-name>P</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><key><fifths>1</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>
</measure></part></score-partwise>"""
            mxl_path = os.path.join(song_dir, "sample.mxl")
            with zipfile.ZipFile(mxl_path, "w") as zf:
                zf.writestr("score.xml", gt_xml)
            pred_path = os.path.join(song_dir, "sample_audiveris.musicxml")
            with open(pred_path, "w", encoding="utf-8") as f:
                f.write(gt_xml)

            cases = discover_benchmark_cases(tmp)
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0].name, "sample_mxl_song")
            self.assertEqual(cases[0].gt_path, mxl_path)
            self.assertEqual(cases[0].predictions["audiveris"], pred_path)

            with contextlib.redirect_stdout(io.StringIO()):
                recs = evaluate_benchmark_suite(benchmark_dir=tmp)
            self.assertEqual(len(recs), 1)
            self.assertAlmostEqual(recs[0]["raw"]["overall_exact"]["f1"], 1.0)

    def test_fix_roll_notes_lh_octave_smart_fallback(self):
        notes = [
            # M1: normal bass vs treble
            {"midi": 69, "note": "A4", "part_index": 0, "measure": 1, "start_beat": 0.0, "duration_beats": 1.0},
            {"midi": 50, "note": "D3", "part_index": 1, "measure": 1, "start_beat": 0.0, "duration_beats": 1.0},
            # M2: inverted high LH
            {"midi": 64, "note": "E4", "part_index": 0, "measure": 2, "start_beat": 4.0, "duration_beats": 1.0},
            {"midi": 76, "note": "E5", "part_index": 1, "measure": 2, "start_beat": 4.0, "duration_beats": 1.0},
        ]
        fixed = fix_roll_notes_lh_octave(notes)
        self.assertEqual(fixed[1]["midi"], 50)  # Valid M1 bass untouched
        self.assertEqual(fixed[3]["midi"], 52)  # Inverted M2 E5(76) -> E3(52)

    def test_real_workspace_musicxml_fixtures(self):
        vet_path = os.path.join("data", "piano_sheet", "raw_musicxml", "Vet_mua_1_audiveris.musicxml")
        mo_oemer_path = os.path.join("data", "piano_sheet", "raw_musicxml", "Mo_Test_oemer.musicxml")
        riv_gt = os.path.join("data", "piano_sheet", "benchmark", "river_flows_in_you", "River-flows-in-you.musicxml")
        riv_aud = os.path.join("data", "piano_sheet", "benchmark", "river_flows_in_you", "River-flows-in-you_audiveris.musicxml")

        with tempfile.TemporaryDirectory() as tmp:
            if os.path.exists(vet_path):
                dst = os.path.join(tmp, "vet.musicxml")
                shutil.copy2(vet_path, dst)
                postprocess_musicxml(dst, fix_lh_guard=True)
                # Assert final post-condition + idempotency whether fixture on disk is raw or already processed
                rep2 = postprocess_musicxml(dst, fix_lh_guard=True)
                self.assertFalse(rep2["modified"])
                part = ET.parse(dst).getroot().find(".//part")
                m8 = part.findall("measure")[7]
                m8_clefs = [(c.attrib.get("number"), c.findtext("sign")) for c in m8.findall(".//clef")]
                self.assertIn(("2", "F"), m8_clefs)
                m8_lh = [_midi_of(n) for n in m8.findall("note") if n.findtext("staff") == "2"]
                m15_lh = [_midi_of(n) for n in part.findall("measure")[14].findall("note") if n.findtext("staff") == "2"]
                self.assertEqual(min(m8_lh), 46)   # M8 Bb2 remapped from G clef -> F clef
                self.assertEqual(min(m15_lh), 53)  # M15 F3 valid Bass clef preserved

            if os.path.exists(mo_oemer_path):
                dst = os.path.join(tmp, "mo.musicxml")
                shutil.copy2(mo_oemer_path, dst)
                rep = postprocess_musicxml(dst, fix_lh_guard=True)
                rep2 = postprocess_musicxml(dst, fix_lh_guard=True)
                self.assertFalse(rep2["modified"])
                m1_fifths = ET.parse(dst).getroot().findtext(".//part/measure/attributes/key/fifths")
                self.assertEqual(m1_fifths, "3")
                self.assertEqual(rep["lh_guard"]["fixed_measures"], [])

            if os.path.exists(riv_gt) and os.path.exists(riv_aud):
                raw_m = compute_omr_metrics(riv_gt, riv_aud)
                dst = os.path.join(tmp, "riv.musicxml")
                shutil.copy2(riv_aud, dst)
                postprocess_musicxml(dst, fix_lh_guard=True)
                post_m = compute_omr_metrics(riv_gt, dst)
                self.assertEqual(len(post_m["inverted_lh_measures"]), 0)
                self.assertGreater(post_m["lh_exact"]["f1"], raw_m["lh_exact"]["f1"])
                self.assertGreater(post_m["overall_exact"]["f1"], raw_m["overall_exact"]["f1"])

    def test_homr_runner_forces_gpu_merges_pages_and_registers_metadata(self):
        stages = {m["stage"]: m for m in get_pipeline_models_metadata()}
        self.assertIn("OMR (Default · AI GPU)", stages)
        self.assertIn("homr_runner.py", stages["OMR (Default · AI GPU)"]["module"])
        self.assertNotIn("Oemer", " ".join(stages.keys()))

        runner = HomrRunner(use_gpu=True, detect_title=False)
        cmd = runner._build_command("dummy.png")
        self.assertIn("--gpu", cmd)
        self.assertEqual(cmd[cmd.index("--gpu") + 1], "force")
        self.assertIn("--no-title", cmd)

        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "page1.png")
            p2 = os.path.join(tmp, "page2.png")
            Image.new("RGB", (100, 100), "white").save(p1)
            Image.new("RGB", (100, 100), "white").save(p2)

            sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0.3"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>1</divisions><key><fifths>0</fifths></key><staves>2</staves></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
</measure></part></score-partwise>"""

            def _fake_subproc(cmd_args, cwd=None, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace"):
                inp = cmd_args[-1]
                stem = os.path.splitext(os.path.basename(inp))[0]
                out_xml = os.path.join(cwd, f"{stem}.musicxml")
                with open(out_xml, "w", encoding="utf-8") as fh:
                    fh.write(sample_xml)

                class _Proc:
                    stdout = "Segnet Inference time: 0.9s"
                    stderr = "Finished " + inp
                    returncode = 0

                return _Proc()

            out_dir = os.path.join(tmp, "out")
            local_runner = HomrRunner(output_dir=out_dir)
            with patch("src.omr.homr_runner.os.path.exists", side_effect=lambda p: True if str(p).endswith("homr.exe") else os.path.isfile(p) or os.path.isdir(p)):
                with patch("src.omr.homr_runner.subprocess.run", side_effect=_fake_subproc):
                    merged_xml, warnings = local_runner.process_images([p1, p2], base_name="demo", return_warnings=True)

            self.assertEqual(warnings, [])
            self.assertTrue(os.path.isfile(merged_xml))
            measures = ET.parse(merged_xml).getroot().findall("./part/measure")
            self.assertEqual([m.attrib["number"] for m in measures], ["1", "2"])

    def test_render_pdf_to_pngs_falls_back_cleanly_when_fitz_stub_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_pdf = os.path.join(tmp, "dummy.pdf")
            with open(fake_pdf, "wb") as fh:
                fh.write(b"%PDF-1.4")

            orig_exists = os.path.exists

            def _fake_pdfium_subproc(cmd, check=True, capture_output=True, text=True):
                out_d, stem = cmd[4], cmd[5]
                Image.new("RGB", (60, 80), "white").save(os.path.join(out_d, f"{stem}_p1.png"))
                return SimpleNamespace(stdout="1\n", stderr="", returncode=0)

            with patch.dict("sys.modules", {"fitz": SimpleNamespace(), "pypdfium2": None, "pdf2image": None}):
                with patch(
                    "src.omr.pdf_utils.os.path.exists",
                    side_effect=lambda p: True if str(p).endswith("python.exe") else orig_exists(p),
                ):
                    with patch("src.omr.pdf_utils.subprocess.run", side_effect=_fake_pdfium_subproc):
                        pages = render_pdf_to_pngs(fake_pdf, tmp, "dummy", dpi=200)
            self.assertEqual(len(pages), 1)
            self.assertTrue(os.path.isfile(pages[0]))

    def test_audiveris_runner_never_deletes_user_mxl(self):
        sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0.3"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>1</divisions><key><fifths>0</fifths></key><staves>2</staves></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note>
</measure></part></score-partwise>"""

        with tempfile.TemporaryDirectory() as tmp:
            # Ground-truth MXL shares same basename as input PDF (`cause-i-love-you.mxl` vs `cause-i-love-you.pdf`)
            gt_mxl = os.path.join(tmp, "cause-i-love-you.mxl")
            with zipfile.ZipFile(gt_mxl, "w") as zf:
                zf.writestr("score.xml", sample_xml)
            pdf_in = os.path.join(tmp, "cause-i-love-you.pdf")
            with open(pdf_in, "wb") as fh:
                fh.write(b"%PDF-1.4")

            def _fake_aud_popen(cmd, stdout=None, stderr=None, text=True, encoding="utf-8", errors="replace", bufsize=1):
                aud_out = cmd[cmd.index("-output") + 1]
                self.assertNotEqual(os.path.abspath(aud_out), os.path.abspath(tmp))
                with zipfile.ZipFile(os.path.join(aud_out, "cause-i-love-you.mxl"), "w") as zf:
                    zf.writestr("score.xml", sample_xml)
                return SimpleNamespace(stdout=iter(["Loaded image #1\n"]), wait=lambda: 0)

            runner = AudiverisRunner(output_dir=tmp)
            with patch("src.omr.audiveris_runner.subprocess.Popen", side_effect=_fake_aud_popen):
                out_aud = runner.process_image(pdf_in)

            self.assertTrue(os.path.isfile(gt_mxl), "Ground truth .mxl MUST never be deleted!")
            self.assertTrue(os.path.isfile(out_aud))

            # Verify failing Audiveris run ALSO never touches `cause-i-love-you.mxl`
            def _fake_aud_fail(cmd, stdout=None, stderr=None, text=True, encoding="utf-8", errors="replace", bufsize=1):
                return SimpleNamespace(stdout=iter(["ERROR mock failure\n"]), wait=lambda: 1)

            with patch("src.omr.audiveris_runner.subprocess.Popen", side_effect=_fake_aud_fail):
                with self.assertRaises(RuntimeError):
                    runner.process_image(pdf_in, _allow_pdf_fallback=False)
            self.assertTrue(os.path.isfile(gt_mxl))

    def test_opening_treble_clef_guard_and_dp_measure_alignment(self):
        # 1) Opening explicit G clef overlap (Merry Christmas style) must NOT be lowered,
        # while barline splits (+1 measure) must still get aligned_exact F1 = 1.0 via DP alignment.
        xml_open_g = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0.3"><part-list><score-part id="P1"><part-name>P</part-name></score-part></part-list>
<part id="P1">
  <measure number="1"><attributes><key><fifths>-5</fifths></key><staves>2</staves>
    <clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>G</sign><line>2</line></clef></attributes>
    <note><pitch><step>F</step><octave>5</octave></pitch><duration>2</duration><staff>1</staff></note>
    <note><pitch><step>G</step><alter>-1</alter><octave>5</octave></pitch><duration>2</duration><staff>2</staff></note>
    <note><pitch><step>A</step><alter>-1</alter><octave>5</octave></pitch><duration>2</duration><staff>2</staff></note>
  </measure>
  <measure number="2">
    <attributes><clef number="2"><sign>F</sign><line>4</line></clef></attributes>
    <note><pitch><step>F</step><octave>5</octave></pitch><duration>2</duration><staff>1</staff></note>
    <note><pitch><step>G</step><alter>-1</alter><octave>3</octave></pitch><duration>2</duration><staff>2</staff></note>
  </measure>
</part></score-partwise>"""
        xml_split_pred = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0.3"><part-list><score-part id="P1"><part-name>P</part-name></score-part></part-list>
<part id="P1">
  <measure number="1"><attributes><key><fifths>-5</fifths></key><staves>2</staves>
    <clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>G</sign><line>2</line></clef></attributes>
    <note><pitch><step>F</step><octave>5</octave></pitch><duration>2</duration><staff>1</staff></note>
    <note><pitch><step>G</step><alter>-1</alter><octave>5</octave></pitch><duration>2</duration><staff>2</staff></note>
  </measure>
  <measure number="2">
    <note><pitch><step>A</step><alter>-1</alter><octave>5</octave></pitch><duration>2</duration><staff>2</staff></note>
  </measure>
  <measure number="3">
    <attributes><clef number="2"><sign>F</sign><line>4</line></clef></attributes>
    <note><pitch><step>F</step><octave>5</octave></pitch><duration>2</duration><staff>1</staff></note>
    <note><pitch><step>G</step><alter>-1</alter><octave>3</octave></pitch><duration>2</duration><staff>2</staff></note>
  </measure>
</part></score-partwise>"""
        with tempfile.TemporaryDirectory() as tmp:
            p_gt = os.path.join(tmp, "gt.musicxml")
            p_pr = os.path.join(tmp, "pr.musicxml")
            with open(p_gt, "w", encoding="utf-8") as fh:
                fh.write(xml_open_g)
            with open(p_pr, "w", encoding="utf-8") as fh:
                fh.write(xml_split_pred)

            rep = postprocess_musicxml(p_gt, fix_lh_guard=True)
            self.assertEqual(rep["lh_guard"]["fixed_measures"], [])

            m = compute_omr_metrics(p_gt, p_pr)
            self.assertLess(m["overall_exact"]["f1"], 1.0)
            self.assertAlmostEqual(m["aligned_exact"]["f1"], 1.0)
            self.assertAlmostEqual(m["global_exact"]["f1"], 1.0)

    def test_ui_has_gemini_dropdown_and_eta_without_oemer(self):
        with open(os.path.join("src", "ui", "index.html"), encoding="utf-8") as fh:
            html = fh.read()
        with open(os.path.join("src", "ui", "js", "app.js"), encoding="utf-8") as fh:
            js = fh.read()
        self.assertIn('id="omr-dropdown"', html)
        self.assertIn('id="omr-menu"', html)
        self.assertIn('id="upload-loading-eta"', html)
        self.assertIn('<input id="chk-fix-lh" type="checkbox" />', html)
        self.assertNotIn("oemer", html.lower())
        self.assertIn('dom.chkFixLh.checked = engineKey === "audiveris"', js)
        self.assertIn("if (dom.omrHint) dom.omrHint.textContent =", js)


if __name__ == "__main__":
    unittest.main()
