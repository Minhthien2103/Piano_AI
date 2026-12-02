import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.omr.audiveris_runner import _summarize_audiveris_failure, crop_narrow_staff_region
from src.omr.mxml_merge import merge_musicxml_files
from src.config import resolve_slm_model
from src.app.main import (
    ScoreSession,
    _SESSIONS,
    _store_session,
    app,
    apply_cli_args,
    build_arg_parser,
    delete_score_session,
    format_music21_note_display,
    get_demo_piano_sample,
    health_check,
    list_models,
    midi_to_ascii_note,
    parse_multipart_request,
    serve_index,
)


class _DummyRequest:
    def __init__(self, headers: dict[str, str], body: bytes):
        self.headers = headers
        self._body = body

    async def body(self) -> bytes:
        return self._body

    async def form(self):
        raise ImportError("Force stdlib BytesParser fallback")


class TestPianoAIBackend(unittest.TestCase):
    def setUp(self):
        _SESSIONS.clear()

    def tearDown(self):
        _SESSIONS.clear()

    def test_midi_and_music21_note_formatting(self):
        self.assertEqual(midi_to_ascii_note(60), "C4")
        self.assertEqual(midi_to_ascii_note(61), "C#4")
        self.assertEqual(midi_to_ascii_note(21), "A0")
        self.assertEqual(format_music21_note_display("B-3", 58), "Bb3")
        self.assertEqual(format_music21_note_display("E-4", 63), "Eb4")
        self.assertEqual(format_music21_note_display("F#4", 66), "F#4")

    def test_session_lifecycle_prevents_stale_sheet_leak(self):
        s1 = ScoreSession(
            session_id="sheet1",
            filename="sheet1.musicxml",
            musicxml_path="nonexistent1.musicxml",
            musicxml_name="sheet1.musicxml",
            omr_engine="musicxml",
            roll_data={"notes": [{"midi": 60, "measure": 1, "start_beat": 0, "duration_beats": 1}]},
            analysis={"metrics": {"overall": 3.0}},
        )
        _store_session(s1)
        self.assertIn("sheet1", _SESSIONS)

        res = asyncio.run(delete_score_session("sheet1"))
        self.assertTrue(res["cleared"])
        self.assertNotIn("sheet1", _SESSIONS)

        # Deleting again is idempotent
        res2 = asyncio.run(delete_score_session("sheet1"))
        self.assertFalse(res2["cleared"])

    def test_stdlib_multipart_parser_fallback(self):
        boundary = "----PianoAITestBoundary"
        raw_body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="omr_engine"\r\n\r\n'
            f"homr\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="test.musicxml"\r\n'
            f"Content-Type: application/xml\r\n\r\n"
            f"<score-partwise/>\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")

        req = _DummyRequest(
            headers={"content-type": f"multipart/form-data; boundary={boundary}"},
            body=raw_body,
        )
        with patch.dict("sys.modules", {"multipart": None}):
            fields, files = asyncio.run(parse_multipart_request(req))

        self.assertEqual(fields.get("omr_engine"), "homr")
        self.assertEqual(len(files.get("files", [])), 1)
        self.assertEqual(files["files"][0].filename, "test.musicxml")
        self.assertEqual(files["files"][0].content, b"<score-partwise/>")

    def test_core_endpoints_and_models_registry(self):
        health = asyncio.run(health_check())
        self.assertEqual(health["status"], "ok")

        models_payload = asyncio.run(list_models())
        self.assertGreaterEqual(len(models_payload["models"]), 7)

        index_resp = asyncio.run(serve_index())
        self.assertTrue(index_resp.path.endswith("index.html"))
        self.assertIsNotNone(app)

    def test_asgi_http_routes_and_static_assets(self):
        async def _call_asgi(method: str, path: str) -> tuple[int, bytes]:
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method,
                "scheme": "http",
                "path": path,
                "raw_path": path.encode("ascii"),
                "query_string": b"",
                "headers": [(b"host", b"127.0.0.1:8000")],
                "client": ("127.0.0.1", 50000),
                "server": ("127.0.0.1", 8000),
            }
            messages = []
            sent_request = False

            async def receive():
                nonlocal sent_request
                if not sent_request:
                    sent_request = True
                    return {"type": "http.request", "body": b"", "more_body": False}
                await asyncio.sleep(5)
                return {"type": "http.disconnect"}

            async def send(msg):
                messages.append(msg)

            await app(scope, receive, send)
            start_msg = next(m for m in messages if m["type"] == "http.response.start")
            status = start_msg["status"]
            headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in start_msg.get("headers", [])}
            body = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
            return status, headers, body

        for route in [
            "/",
            "/api/health",
            "/api/models",
            "/api/demo/piano-sample",
            "/static/styles.css",
            "/static/js/app.js",
            "/static/js/piano_roll.js",
            "/static/js/sheet_view.js",
            "/static/assets/app_icon.png",
        ]:
            status, headers, body = asyncio.run(_call_asgi("GET", route))
            self.assertEqual(status, 200, f"Expected 200 on {route}, got {status}")
            self.assertGreater(len(body), 20, f"Empty body on {route}")
            if route == "/" or route.startswith("/static/"):
                self.assertIn("no-cache", headers.get("cache-control", ""))

        del_status, _, _ = asyncio.run(_call_asgi("DELETE", "/api/score/nonexistent"))
        self.assertEqual(del_status, 200)

    def test_crop_narrow_staff_region_on_vet_mua_4(self):
        vet_mua_4 = os.path.join("data", "piano_sheet", "image", "Vet_mua_4.jpg")
        vet_mua_1 = os.path.join("data", "piano_sheet", "image", "Vet_mua_1.jpg")
        if not os.path.exists(vet_mua_4):
            self.skipTest("Vet_mua_4.jpg local fixture not present")

        with tempfile.TemporaryDirectory() as tmp:
            dst4 = os.path.join(tmp, "crop4.png")
            did_crop_4 = crop_narrow_staff_region(vet_mua_4, dst4)
            self.assertTrue(did_crop_4)
            with Image.open(dst4) as cropped:
                # Cropped image should tightly frame measure 109 (much narrower & shorter than 1080x1528, excluding bottom footer)
                self.assertLess(cropped.width, 600)
                self.assertLess(cropped.height, 700)

            if os.path.exists(vet_mua_1):
                dst1 = os.path.join(tmp, "crop1.png")
                did_crop_1 = crop_narrow_staff_region(vet_mua_1, dst1)
                self.assertFalse(did_crop_1)

    def test_audiveris_failure_summary_extracts_invalid_sheet(self):
        sample_log = (
            "INFO [Vet_mua_1#4] SheetStub 1194 | Sheet Vet_mua_1#4 flagged as invalid.\n"
            "INFO [Vet_mua_1] Book 596 | Could not export since transcription did not complete successfully\n"
        )
        msg, invalid = _summarize_audiveris_failure(sample_log)
        self.assertEqual(invalid, [4])
        self.assertIn("#4", msg)

    def test_ndjson_progress_streaming_endpoint(self):
        boundary = "----StreamTestBoundary"
        raw_body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="omr_engine"\r\n\r\n'
            f"audiveris\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="p1.jpg"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n"
            f"fakeimg\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")

        def _fake_process(uploaded, omr_engine, fix_lh, progress_cb=None):
            if progress_cb:
                progress_cb({"type": "progress", "current": 1, "total": 4, "percent": 20, "message": "Đang đọc trang 1/4 (Audiveris)..."})
                progress_cb({"type": "progress", "current": 2, "total": 4, "percent": 40, "message": "Đang đọc trang 2/4 (Audiveris)..."})
            return ScoreSession(
                session_id="stream1",
                filename="Vet_mua_1.jpg (+3)",
                musicxml_path="dummy.musicxml",
                musicxml_name="Vet_mua_1_audiveris.musicxml",
                omr_engine="audiveris",
                roll_data={"notes": [], "tempo_bpm": 120, "time_signature": "6/8", "total_beats": 12},
                analysis={"metrics": {"overall": 5.0}},
                warnings=["Trang 4/4 không nhận diện được khuông nhạc hợp lệ nên đã được bỏ qua."],
            )

        async def _run_stream():
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/score/process",
                "raw_path": b"/api/score/process",
                "query_string": b"",
                "headers": [
                    (b"host", b"127.0.0.1:8000"),
                    (b"accept", b"application/x-ndjson"),
                    (b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii")),
                ],
                "client": ("127.0.0.1", 50001),
                "server": ("127.0.0.1", 8000),
            }
            messages = []
            sent = False

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": raw_body, "more_body": False}
                await asyncio.sleep(10)
                return {"type": "http.disconnect"}

            async def send(msg):
                messages.append(msg)

            with patch("src.app.main._process_score_sync", side_effect=_fake_process):
                await app(scope, receive, send)

            status = next(m["status"] for m in messages if m["type"] == "http.response.start")
            chunks = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
            return status, [json.loads(line) for line in chunks.decode("utf-8").splitlines() if line.strip()]

        status, events = asyncio.run(_run_stream())
        self.assertEqual(status, 200)
        self.assertEqual(events[0]["type"], "progress")
        self.assertEqual(events[0]["current"], 1)
        self.assertEqual(events[0]["total"], 4)
        self.assertEqual(events[-1]["type"], "result")
        self.assertEqual(events[-1]["data"]["session_id"], "stream1")
        self.assertEqual(len(events[-1]["data"]["warnings"]), 1)

    def test_merge_musicxml_files_preserves_voice_6_and_renumbers_measures(self):
        import xml.etree.ElementTree as ET

        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "p1.musicxml")
            p2 = os.path.join(tmp, "p2.musicxml")
            out = os.path.join(tmp, "merged.musicxml")

            xml1 = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0.3">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1"><attributes><divisions>2</divisions><staves>2</staves></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>6</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""
            xml2 = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0.3">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1"><print/><attributes><divisions>24</divisions><staves>2</staves></attributes>
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>24</duration><voice>6</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""
            with open(p1, "w", encoding="utf-8") as f:
                f.write(xml1)
            with open(p2, "w", encoding="utf-8") as f:
                f.write(xml2)

            merge_musicxml_files([p1, p2], out)
            root = ET.parse(out).getroot()
            measures = root.findall("./part[@id='P1']/measure")
            self.assertEqual([m.attrib["number"] for m in measures], ["1", "2", "3"])
            self.assertEqual(measures[2].find("print").attrib.get("new-page"), "yes")
            self.assertEqual(measures[2].find("./attributes/divisions").text, "24")
            self.assertEqual(measures[2].find("./note/voice").text, "6")

            # Also verify merging real Mo_1 multi-page Audiveris files if present locally
            mo_pages = [
                os.path.join("data", "piano_sheet", "raw_musicxml", f"Mo_1_p{i}_audiveris.musicxml")
                for i in (1, 2, 3)
            ]
            if all(os.path.exists(p) for p in mo_pages):
                mo_out = os.path.join(tmp, "Mo_1_merged.musicxml")
                merge_musicxml_files(mo_pages, mo_out)
                mo_root = ET.parse(mo_out).getroot()
                mo_measures = mo_root.findall("./part[@id='P1']/measure")
                self.assertEqual(len(mo_measures), 82)
                self.assertEqual([mo_measures[0].attrib["number"], mo_measures[-1].attrib["number"]], ["1", "82"])

    def test_cli_flag_parser_and_slm_presets(self):
        self.assertEqual(resolve_slm_model("7b"), "qwen2.5:7b")
        self.assertEqual(resolve_slm_model("14b"), "qwen2.5:14b")
        self.assertEqual(resolve_slm_model("llama3"), "llama3:latest")
        self.assertEqual(resolve_slm_model("gemma3:4b"), "gemma3:4b")

        parser = build_arg_parser()
        args = parser.parse_args(["--slm", "14b", "--embed-device", "cuda", "--port", "9000"])
        self.assertEqual(args.port, 9000)

        prev_slm = os.environ.get("PIANO_AI_OLLAMA_MODEL")
        prev_dev = os.environ.get("PIANO_AI_EMBEDDING_DEVICE")
        try:
            active_slm, active_dev = apply_cli_args(args)
            self.assertEqual(active_slm, "qwen2.5:14b")
            self.assertEqual(active_dev, "cuda")

            models_payload = asyncio.run(list_models())
            by_stage = {m["stage"]: m for m in models_payload["models"]}
            self.assertEqual(by_stage["RAG Tutor LLM"]["name"], "qwen2.5:14b")
            self.assertIn("cuda", by_stage["RAG Embeddings"]["runtime"])
        finally:
            if prev_slm is None:
                os.environ.pop("PIANO_AI_OLLAMA_MODEL", None)
            else:
                os.environ["PIANO_AI_OLLAMA_MODEL"] = prev_slm
            if prev_dev is None:
                os.environ.pop("PIANO_AI_EMBEDDING_DEVICE", None)
            else:
                os.environ["PIANO_AI_EMBEDDING_DEVICE"] = prev_dev
            apply_cli_args(parser.parse_args([]))

    def test_piano_roll_preserves_lh_purple_on_active_keys(self):
        with open(os.path.join("src", "ui", "styles.css"), encoding="utf-8") as fh:
            css = fh.read()
        with open(os.path.join("src", "ui", "index.html"), encoding="utf-8") as fh:
            html = fh.read()
        with open(os.path.join("src", "ui", "js", "app.js"), encoding="utf-8") as fh:
            app_js = fh.read()

        self.assertIn(".volume-slider", css)
        self.assertNotIn('class="hand-legend"', html)
        self.assertIn('id="roll-volume"', html)
        self.assertIn("./piano_roll.js?v=20261201g", app_js)
        self.assertIn("./sheet_view.js?v=20261201c", app_js)
        self.assertIn("/static/js/app.js?v=20261202d", html)
        self.assertIn("/static/styles.css?v=20261202c", html)
        self.assertIn('id="side-rail"', html)
        self.assertIn('id="rail-active-pill"', html)
        self.assertIn('id="panel-resizer"', html)

        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node not installed in active environment")

        piano_roll_uri = Path(os.path.abspath(os.path.join("src", "ui", "js", "piano_roll.js"))).as_uri()
        js_probe = f"""
globalThis.window = {{ devicePixelRatio: 1, addEventListener() {{}} }};
globalThis.ResizeObserver = class {{ observe() {{}} }};
globalThis.requestAnimationFrame = () => 0;

function makeCtx() {{
  return {{
    fillStyle: null,
    strokeStyle: null,
    globalAlpha: 1,
    setTransform() {{}},
    clearRect() {{}},
    fillRect() {{}},
    strokeRect() {{}},
    beginPath() {{}},
    moveTo() {{}},
    lineTo() {{}},
    stroke() {{}},
    roundRect() {{}},
    fill() {{}},
    fillText() {{}},
  }};
}}
function makeCanvas(w, h) {{
  const ctx = makeCtx();
  return {{
    width: w,
    height: h,
    getBoundingClientRect: () => ({{ width: w, height: h }}),
    getContext: () => ctx,
  }};
}}

const {{ PianoRollController }} = await import({json.dumps(piano_roll_uri)});
const ctrl = new PianoRollController({{
  rollCanvas: makeCanvas(520, 300),
  keyCanvas: makeCanvas(520, 92),
}});
ctrl._cssRollW = 520;
ctrl._cssRollH = 300;
ctrl._cssKeyW = 520;
ctrl._cssKeyH = 92;

const rollRectFills = [];
const origFill = ctrl.rollCtx.fill.bind(ctrl.rollCtx);
ctrl.rollCtx.roundRect = function (x, y, w, h) {{
  this._lastRect = {{ x, y, w, h }};
}};
ctrl.rollCtx.fill = function () {{
  if (this._lastRect) {{
    rollRectFills.push({{ fillStyle: this.fillStyle, x: this._lastRect.x }});
    this._lastRect = null;
  }}
  return origFill();
}};

ctrl.loadScore({{
  tempo_bpm: 120,
  time_signature: "4/4",
  total_beats: 8,
  notes: [
    {{ midi: 48, note: "C3", part_index: 1, measure: 1, start_beat: 0, duration_beats: 2 }},
    {{ midi: 49, note: "C#3", part_index: 1, measure: 1, start_beat: 0, duration_beats: 2 }},
    {{ midi: 72, note: "C5", part_index: 0, measure: 1, start_beat: 0, duration_beats: 2 }},
    {{ midi: 73, note: "C#5", part_index: 0, measure: 1, start_beat: 0, duration_beats: 2 }},
    {{ midi: 60, note: "C4", part_index: 0, measure: 1, start_beat: 0, duration_beats: 2 }},
    {{ midi: 60, note: "C4", part_index: 1, measure: 1, start_beat: 0, duration_beats: 2 }},
    {{ midi: 55, note: "G3", part_index: 1, measure: 2, start_beat: 2, duration_beats: 1 }},
  ],
}});
ctrl.currentBeat = 0.5;
rollRectFills.length = 0;

let capturedHands = null;
const origResolve = ctrl._resolveKeyFill.bind(ctrl);
ctrl._resolveKeyFill = (midi, isBlack, activeHands) => {{
  capturedHands = activeHands;
  return origResolve(midi, isBlack, activeHands);
}};
ctrl.draw();

const assertEq = (a, b, msg) => {{
  if (a !== b) throw new Error(`${{msg}}: expected ${{b}}, got ${{a}}`);
}};
assertEq(origResolve(48, false, capturedHands), "#a78bfa", "LH active white key stays purple");
assertEq(origResolve(49, true, capturedHands), "#8b5cf6", "LH active black key stays purple");
assertEq(origResolve(72, false, capturedHands), "#60a5fa", "RH active white key stays blue");
assertEq(origResolve(73, true, capturedHands), "#3b82f6", "RH active black key stays blue");
assertEq(origResolve(60, false, capturedHands), "#818cf8", "Dual-hand white key blends");
assertEq(rollRectFills[0].fillStyle, "#c4b5fd", "Active LH falling bar stays purple");
assertEq(rollRectFills[2].fillStyle, "#93c5fd", "Active RH falling bar stays blue");
assertEq(ctrl.setVolume(0), 0, "Mute volume sets 0");
assertEq(ctrl.setVolume(65), 65, "Volume slider updates volume");

// Verify practice overlay colors bars green/amber/red and hiding restores normal RH/LH colors
rollRectFills.length = 0;
ctrl.setPracticeOverlay({{
  measure_start: 1,
  measure_end: 1,
  measure_start_beat: 0,
  region_end_beat: 4,
  target_hand: "both",
  note_feedback: [
    {{ midi: 48, measure: 1, part_index: 1, start_beat: 0, duration_beats: 2, status: "correct" }},
    {{ midi: 49, measure: 1, part_index: 1, start_beat: 0, duration_beats: 2, status: "missing" }},
    {{ midi: 72, measure: 1, part_index: 0, start_beat: 0, duration_beats: 2, status: "correct" }},
    {{ midi: 55, measure: 2, part_index: 1, start_beat: 2, duration_beats: 1, status: "correct" }},
  ],
  ghost_notes: [{{ midi: 74, note: "D5", start_beat: 0.4, duration_beats: 0.3, measure: 1 }}],
}});
const overlayColors = rollRectFills.map((r) => r.fillStyle);
if (!overlayColors.includes("#86efac")) throw new Error("Expected active green correct bar");
if (!overlayColors.includes("#22c55e")) throw new Error("Expected green boundary carry-over bar in Measure 2");
if (!overlayColors.some((c) => c.includes("251, 191, 36"))) throw new Error("Expected amber missing bar");
if (!overlayColors.includes("#fb7185")) throw new Error("Expected rose-red ghost extra bar");

rollRectFills.length = 0;
ctrl.setPracticeOverlayVisible(false);
assertEq(rollRectFills[0].fillStyle, "#c4b5fd", "Hiding overlay restores LH purple immediately");
assertEq(rollRectFills[2].fillStyle, "#93c5fd", "Hiding overlay restores RH blue immediately");
"""
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", js_probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Node piano_roll probe failed:\n{proc.stderr}\n{proc.stdout}")

    def test_header_sound_dropdown_and_cause_i_love_you_demo(self):
        demo = asyncio.run(get_demo_piano_sample())
        self.assertEqual(demo["measures"], 4)
        self.assertEqual(demo["total_beats"], 16.0)
        self.assertEqual(len(demo["notes"]), 80)
        self.assertIn(0, {n["part_index"] for n in demo["notes"]})
        self.assertIn(1, {n["part_index"] for n in demo["notes"]})

        with open(os.path.join("src", "ui", "index.html"), encoding="utf-8") as fh:
            html = fh.read()
        self.assertIn('id="sound-dropdown"', html)
        self.assertIn('id="sound-menu"', html)
        for preset in ("splendid_grand", "bright_acoustic_piano", "electric_piano"):
            self.assertIn(f'data-sound="{preset}"', html)
            self.assertIn(f'data-demo-sound="{preset}"', html)

        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node not installed in active environment")

        piano_roll_uri = Path(os.path.abspath(os.path.join("src", "ui", "js", "piano_roll.js"))).as_uri()
        demo_json = json.dumps(demo)
        js_probe = f"""
const events = [];
const created = [];
const stops = [];
class MockAudioContext {{
  constructor() {{ this.state = "suspended"; this.currentTime = 1.0; }}
  async resume() {{ this.state = "running"; }}
}}
globalThis.AudioContext = MockAudioContext;
globalThis.window = {{ devicePixelRatio: 1, addEventListener() {{}} }};
globalThis.ResizeObserver = class {{ observe() {{}} }};
globalThis.requestAnimationFrame = () => 0;

function makeMockCanvas(w, h) {{
  const noop = () => {{}};
  const ctx = new Proxy({{}}, {{ get: () => noop }});
  return {{ width: w, height: h, getBoundingClientRect: () => ({{ width: w, height: h }}), getContext: () => ctx }};
}}

const fakeSmplr = {{
  SplendidGrandPiano(ctx, opts) {{
    const starts = [];
    created.push({{ type: "SplendidGrandPiano", opts, starts }});
    return {{ ready: Promise.resolve(), start: (n) => starts.push(n), stop: () => stops.push("SplendidGrandPiano") }};
  }},
  Soundfont(ctx, opts) {{
    const starts = [];
    created.push({{ type: "Soundfont", opts, starts }});
    return {{ ready: Promise.resolve(), start: (n) => starts.push(n), stop: () => stops.push("Soundfont") }};
  }},
  ElectricPiano(ctx, opts) {{
    const starts = [];
    created.push({{ type: "ElectricPiano", opts, starts }});
    return {{ ready: Promise.resolve(), start: (n) => starts.push(n), stop: () => stops.push("ElectricPiano") }};
  }},
}};

const {{ PianoRollController }} = await import({json.dumps(piano_roll_uri)});
const ctrl = new PianoRollController({{
  rollCanvas: makeMockCanvas(520, 300),
  keyCanvas: makeMockCanvas(520, 92),
  smplrLoader: async () => fakeSmplr,
  onDemoStateChange: (s) => events.push({{ ...s }}),
}});

const demo = {demo_json};
await ctrl.playDemoClip("splendid_grand", demo);
await ctrl.playDemoClip("bright_acoustic_piano", demo);
await ctrl.playDemoClip("electric_piano", demo);
ctrl.stopDemo();

if (created.length !== 3) throw new Error(`Expected 3 instruments created, got ${{created.length}}`);
if (created[1].opts.instrument !== "bright_acoustic_piano") throw new Error("Expected bright_acoustic_piano option");
if (created[2].opts.instrument !== "CP80") throw new Error("Expected CP80 ElectricPiano option");
for (const c of created) {{
  if (c.starts.length !== 80) throw new Error(`Expected 80 demo notes scheduled for ${{c.type}}, got ${{c.starts.length}}`);
}}
if (stops.length < 3) throw new Error("Expected stop() called when switching/stopping demos");
if (events[events.length - 1].status !== "idle") throw new Error("Expected idle state after stopDemo()");
"""
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", js_probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Node sound demo probe failed:\n{proc.stderr}\n{proc.stdout}")

    def test_sheet_layout_page_endpoint_and_dual_mode_viewer_sync(self):
        import glob
        from src.app.main import get_score_page_image
        from src.omr.sheet_layout import build_sheet_layout

        with open(os.path.join("src", "ui", "index.html"), encoding="utf-8") as fh:
            html = fh.read()
        self.assertIn('data-tab="sheet"', html)
        self.assertIn('id="tab-sheet"', html)
        self.assertIn('id="btn-sheet-mode-image"', html)
        self.assertIn('id="btn-sheet-mode-engraved"', html)

        # 1) Real benchmark sheet layout mapping (Cause I Love You)
        bench_dir = os.path.join("data", "piano_sheet", "benchmark", "cause_i_love_you")
        mxl_path = os.path.join(bench_dir, "cause-i-love-you.mxl")
        imgs = sorted(glob.glob(os.path.join(bench_dir, "*.png")) + glob.glob(os.path.join(bench_dir, "*.jpg")))
        if os.path.isfile(mxl_path) and imgs:
            layout = build_sheet_layout(mxl_path, None, imgs[:2])
            self.assertTrue(layout["has_images"])
            self.assertEqual(layout["page_count"], 2)
            self.assertGreater(len(layout["measures"]), 10)
            m0 = layout["measures"][0]
            self.assertGreaterEqual(m0["x0"], 0.0)
            self.assertLess(m0["x0"], m0["x1"])
            self.assertLessEqual(m0["x1"], 1.0)
            self.assertLess(m0["y0"], m0["y1"])

        # 2) Session page image serving & guaranteed cleanup on delete
        with tempfile.TemporaryDirectory() as tmp_root:
            pdir = os.path.join(tmp_root, "sess_pages")
            os.makedirs(pdir, exist_ok=True)
            p0 = os.path.join(pdir, "page_0.png")
            Image.new("RGB", (300, 420), (255, 255, 255)).save(p0)

            sess = ScoreSession(
                session_id="sheet_sync_1",
                filename="test_sheet.png",
                musicxml_path="dummy.musicxml",
                musicxml_name="dummy.musicxml",
                omr_engine="homr",
                roll_data={"notes": []},
                analysis={"metrics": {}},
                page_image_paths=[p0],
                pages_dir=pdir,
                sheet_layout={"has_images": True, "page_count": 1, "measures": []},
            )
            _store_session(sess)
            resp = asyncio.run(get_score_page_image("sheet_sync_1", 0))
            self.assertEqual(os.path.abspath(resp.path), os.path.abspath(p0))

            asyncio.run(delete_score_session("sheet_sync_1"))
            self.assertFalse(os.path.exists(pdir), "Expected session pages directory deleted on session clear")

        # 3) Node test of SheetViewController (both image & engraved modes + beat interpolation + click-to-seek)
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node not installed in active environment")

        sheet_view_uri = Path(os.path.abspath(os.path.join("src", "ui", "js", "sheet_view.js"))).as_uri()
        js_probe = f"""
class MockClassList {{
  constructor(initial = []) {{ this.set = new Set(initial); }}
  add(... names) {{ names.forEach((n) => this.set.add(n)); }}
  remove(...names) {{ names.forEach((n) => this.set.delete(n)); }}
  toggle(name, force) {{
    const shouldAdd = force === undefined ? !this.set.has(name) : Boolean(force);
    if (shouldAdd) this.set.add(name); else this.set.delete(name);
    return shouldAdd;
  }}
  contains(name) {{ return this.set.has(name); }}
}}

class MockEl {{
  constructor(tag) {{
    this.tagName = tag.toUpperCase();
    this.style = {{}};
    this.dataset = {{}};
    this.children = [];
    this.listeners = {{}};
    this._className = "";
    this.classList = new MockClassList();
    this.clientHeight = 400;
    this.offsetHeight = 600;
    this.offsetTop = 0;
    this.scrollTop = 0;
  }}
  set className(val) {{
    this._className = val;
    this.classList = new MockClassList(String(val).split(/\\s+/).filter(Boolean));
  }}
  get className() {{ return Array.from(this.classList.set).join(" "); }}
  set innerHTML(v) {{ this._html = v; if (v === "") this.children = []; }}
  get innerHTML() {{ return this._html || ""; }}
  appendChild(c) {{ this.children.push(c); return c; }}
  append(...cs) {{ cs.forEach((c) => this.appendChild(c)); }}
  addEventListener(ev, fn) {{ this.listeners[ev] = fn; }}
  getBoundingClientRect() {{ return {{ left: 100, width: 200, top: 0, height: 80 }}; }}
  querySelector(sel) {{
    if (sel === "svg") return {{ viewBox: {{ baseVal: {{ width: 500, height: 800 }} }} }};
    return null;
  }}
  scrollTo({{ top }}) {{ this.scrollTop = top; }}
}}

globalThis.document = {{
  createElement: (tag) => new MockEl(tag),
  head: new MockEl("head"),
}};

const fakeOsmd = {{
  OpenSheetMusicDisplay: class {{
    constructor(host) {{
      this.host = host;
      this.zoom = 1;
      this.GraphicSheet = {{
        MeasureList: [
          [{{ stave: {{ x: 40, y: 80, width: 200, height: 90, getNoteStartX: () => 75 }} }}],
          [{{ stave: {{ x: 240, y: 80, width: 210, height: 90 }} }}],
        ],
      }};
    }}
    async load() {{}}
    render() {{}}
  }},
}};

const {{ SheetViewController }} = await import({json.dumps(sheet_view_uri)});
const vp = new MockEl("div");
const stage = new MockEl("div");
let sought = null;
let lastStatus = null;

const ctrl = new SheetViewController({{
  viewportEl: vp,
  stageEl: stage,
  osmdLoader: async () => fakeOsmd,
  xmlFetcher: async () => "<score-partwise/>",
  onSeekBeat: (b, m) => {{ sought = {{ b, m }}; }},
  onStatusChange: (st) => {{ lastStatus = st; }},
}});

ctrl.loadSession({{
  sessionId: "s1",
  sheetLayout: {{
    has_images: true,
    page_count: 1,
    measures: [
      {{ measure: 1, page_index: 0, system_index: 0, start_beat: 0, end_beat: 4, x0: 0.1, x1: 0.5, y0: 0.1, y1: 0.25 }},
      {{ measure: 2, page_index: 0, system_index: 0, start_beat: 4, end_beat: 8, x0: 0.5, x1: 0.9, y0: 0.1, y1: 0.25 }},
    ],
  }},
}});

if (ctrl.mode !== "image") throw new Error("Expected default image mode when has_images=true");
ctrl.setBeat(2.0); // halfway through Measure 1 (x0=0.1..x1=0.5 -> 30.000%)
const ov0 = ctrl._pageOverlays.get(0);
if (ov0.playheadBar.style.left !== "30.000%") throw new Error(`Unexpected playhead left: ${{ov0.playheadBar.style.left}}`);
if (lastStatus.measure !== 1) throw new Error("Expected active measure 1");

// Click hitbox on Measure 2 halfway -> seeks to beat 6.0
const overlayDiv = stage.children[0].children[1];
const m2Hitbox = overlayDiv.children[1];
m2Hitbox.listeners.click({{ clientX: 200 }}); // (200 - 100) / 200 = 0.5 -> 4 + 0.5*4 = 6
if (!sought || Math.abs(sought.b - 6) > 0.01 || sought.m !== 2) throw new Error("Expected click-to-seek beat 6 on M2");

// Switch to engraved mode (OSMD) and verify noteStartX-adjusted playhead sync
ctrl.setMode("engraved");
await new Promise((r) => setTimeout(r, 20));
if (!ctrl._engravedReady) throw new Error("Expected engraved OSMD mode ready");
ctrl.setBeat(6.0); // halfway through Measure 2 in engraved coordinates
if (ctrl.currentMeasure !== 2) throw new Error("Expected Measure 2 in engraved mode");

// Direct MusicXML session (has_images=false) auto-selects engraved mode
ctrl.loadSession({{
  sessionId: "s2",
  sheetLayout: {{ has_images: false, page_count: 0, measures: [{{ measure: 1, page_index: 0, system_index: 0, start_beat: 0, end_beat: 4 }}] }},
}});
if (ctrl.mode !== "engraved") throw new Error("Expected auto engraved mode when has_images=false");
"""
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", js_probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Node sheet_view probe failed:\n{proc.stderr}\n{proc.stdout}")

    def test_sheet_layout_ignores_bold_title_and_header_watermarks(self):
        import numpy as np
        from PIL import ImageDraw
        from src.omr.sheet_layout import _detect_page_systems

        w, h = 640, 900
        img = Image.new("L", (w, h), 255)
        draw = ImageDraw.Draw(img)

        # 1) Top MuseScore-style thin watermark banner + horizontal header underline
        for x in range(60, 560, 12):
            draw.rectangle([x, 12, x + 8, 16], fill=95)
        draw.line([(70, 86), (570, 86)], fill=50, width=2)

        # 2) Simulated bold sheet title ("Đừng làm trái tim anh đau") across center width
        for x in range(130, 505, 16):
            # Vertical letter stems + horizontal crossbars that used to trigger row_line_density > 0.22
            draw.rectangle([x, 46, x + 3, 70], fill=15)
            draw.rectangle([x, 46, x + 11, 50], fill=15)
            draw.rectangle([x, 57, x + 10, 60], fill=15)
            draw.rectangle([x, 66, x + 11, 70], fill=15)

        # 3) Two genuine 5-line grand-staff piano systems (with typical ledger/note clutter)
        for sys_idx, base_y in enumerate((140, 290)):
            x_left = 75 if sys_idx == 0 else 50
            x_right = 590
            for staff_off in (0, 52):
                for line_k in range(5):
                    ly = base_y + staff_off + line_k * 6
                    draw.line([(x_left, ly), (x_right, ly)], fill=35, width=1)
            # Grand-staff barlines and sample chords
            for bx in (x_left, (x_left + x_right) // 2, x_right):
                draw.line([(bx, base_y), (bx, base_y + 76)], fill=30, width=2)
            for nx in range(x_left + 40, x_right - 20, 48):
                draw.ellipse([nx - 4, base_y + 8, nx + 4, base_y + 15], fill=20)
                draw.line([(nx + 4, base_y + 12), (nx + 4, base_y + 32)], fill=20, width=1)

        gray = np.asarray(img, dtype=np.uint8)
        boxes = _detect_page_systems(gray, expected_systems=2)
        self.assertEqual(len(boxes), 2)

        # Neither system box may cover the title (y < 0.11) or merge the two systems together
        self.assertGreater(boxes[0][1], 0.12)
        self.assertLess(boxes[0][3], 0.28)
        self.assertGreater(boxes[1][1], 0.29)
        self.assertLess(boxes[1][3], 0.45)
        self.assertLess(boxes[0][0], 0.15)
        self.assertGreater(boxes[0][2], 0.88)


if __name__ == "__main__":
    unittest.main()
