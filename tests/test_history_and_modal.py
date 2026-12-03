import ast
import asyncio
import json
import os
import tempfile
import time
import unittest
from unittest.mock import patch

from PIL import Image

from src.app.main import _SESSIONS, ScoreSession, app, delete_score_session
from src.app.session_store import SessionStore


class TestHistorySidebarAndModalDeploy(unittest.TestCase):
    def setUp(self):
        _SESSIONS.clear()
        self._tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(self._tmp.name)

    def tearDown(self):
        _SESSIONS.clear()
        self._tmp.cleanup()

    async def _call_asgi(self, method: str, path: str, body: bytes = b"", headers_extra=None):
        hdrs = [(b"host", b"127.0.0.1:8000")]
        if body:
            hdrs.append((b"content-type", b"application/json"))
        if headers_extra:
            hdrs.extend(headers_extra)
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": hdrs,
            "client": ("127.0.0.1", 50022),
            "server": ("127.0.0.1", 8000),
        }
        msgs = []
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await asyncio.sleep(5)
            return {"type": "http.disconnect"}

        async def send(m):
            msgs.append(m)

        await app(scope, receive, send)
        status = next(m["status"] for m in msgs if m["type"] == "http.response.start")
        raw_out = b"".join(m.get("body", b"") for m in msgs if m["type"] == "http.response.body").decode("utf-8")
        return status, raw_out

    def test_session_store_crud_pin_rename_and_asset_isolation(self):
        xml_src = os.path.join(self._tmp.name, "src_sample.musicxml")
        with open(xml_src, "w", encoding="utf-8") as f:
            f.write("<score-partwise/>")
        img_src = os.path.join(self._tmp.name, "p0.png")
        Image.new("RGB", (60, 80), (255, 255, 255)).save(img_src)

        s1 = ScoreSession(
            session_id="sess_a",
            filename="Vết Mưa",
            musicxml_path=xml_src,
            musicxml_name="vet_mua.musicxml",
            omr_engine="homr",
            roll_data={"tempo_bpm": 92, "time_signature": "6/8", "notes": [{"midi": 60}]},
            analysis={"metrics": {"key": "Bb major", "time_signature": "6/8", "total_measures": 48, "overall": 5.5}},
            page_image_paths=[img_src],
            sheet_layout={"has_images": True, "page_count": 1, "measures": []},
        )
        self.store.save_score_session(s1, source_kind="library", song_id="vet_mua")

        # Removing source temp files does NOT break persisted session files
        os.remove(xml_src)
        os.remove(img_src)

        self.store.update_practice_summary("sess_a", {"sequence_accuracy": 0.885, "measure_start": 1, "measure_end": 8, "target_hand": "cover"})
        self.store.save_chat_history(
            "sess_a",
            [
                {"role": "user", "content": "Đoạn 1 chơi sao?"},
                {"role": "assistant", "content": "Đoạn 1 đánh nhẹ tay trái."},
            ],
        )

        # Standalone chat session created slightly later
        time.sleep(0.02)
        self.store.save_chat_history(
            "chat_001",
            [
                {"role": "user", "content": "Tìm bài giống Vết Mưa"},
                {"role": "assistant", "content": "Thử Chuyện Đôi Ta."},
            ],
            fallback_title="Tìm bài giống Vết Mưa",
        )

        items = self.store.list_sessions()
        self.assertEqual([x["session_id"] for x in items], ["chat_001", "sess_a"])

        # Pinning older score puts it above newer chat
        pinned = self.store.update_session("sess_a", title="Vết Mưa (Tập Cover)", pinned=True)
        self.assertEqual(pinned["title"], "Vết Mưa (Tập Cover)")
        self.assertTrue(pinned["pinned"])
        self.assertEqual(pinned["last_accuracy"], 88.5)

        items_pinned = self.store.list_sessions()
        self.assertEqual(items_pinned[0]["session_id"], "sess_a")

        rec = self.store.get_session("sess_a")
        self.assertTrue(os.path.isfile(rec["musicxml_path"]))
        self.assertEqual(len(rec["page_image_paths"]), 1)
        self.assertEqual(len(rec["chat_history"]), 2)

        self.assertTrue(self.store.delete_session("sess_a"))
        self.assertIsNone(self.store.get_session("sess_a"))

    def test_history_api_endpoints_restore_and_standalone_chat(self):
        class _FakeBot:
            def stream_answer(self, q, chain, hist, library_context=""):
                yield "Gợi ý [[song:vet_mua|Vết Mưa]]."

        with patch("src.app.main.get_session_store", return_value=self.store), patch(
            "src.app.main._get_chatbot", return_value=_FakeBot()
        ):
            # 1) Open library song persists into /api/sessions
            st, raw = asyncio.run(
                self._call_asgi(
                    "POST",
                    "/api/library/vet_mua/open",
                    json.dumps({"previous_session_id": ""}).encode("utf-8"),
                )
            )
            self.assertEqual(st, 200)
            opened_id = json.loads(raw)["session_id"]

            # Closing active RAM session preserves saved history entry
            asyncio.run(delete_score_session(opened_id))
            self.assertNotIn(opened_id, _SESSIONS)

            st_list, raw_list = asyncio.run(self._call_asgi("GET", "/api/sessions"))
            self.assertEqual(st_list, 200)
            sessions = json.loads(raw_list)["sessions"]
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["session_id"], opened_id)

            # 2) Restore puts ScoreSession back in RAM without setting destructive pages_dir
            st_res, raw_res = asyncio.run(self._call_asgi("POST", f"/api/sessions/{opened_id}/restore"))
            self.assertEqual(st_res, 200)
            restored = json.loads(raw_res)
            self.assertEqual(restored["filename"], "Vết Mưa")
            self.assertIn(opened_id, _SESSIONS)
            self.assertIsNone(_SESSIONS[opened_id].pages_dir)

            # 3) Rename + Pin via PATCH /api/sessions/{id}
            st_pat, raw_pat = asyncio.run(
                self._call_asgi(
                    "PATCH",
                    f"/api/sessions/{opened_id}",
                    json.dumps({"title": "Vết Mưa · Buổi tối", "pinned": True}).encode("utf-8"),
                )
            )
            self.assertEqual(st_pat, 200)
            self.assertEqual(json.loads(raw_pat)["session"]["title"], "Vết Mưa · Buổi tối")

            # 4) Standalone chat without sheet returns chat_session_id and persists cleanly
            st_chat, raw_chat = asyncio.run(
                self._call_asgi(
                    "POST",
                    "/api/chat",
                    json.dumps({"session_id": "", "message": "Gợi ý bài dễ tập", "history": []}).encode("utf-8"),
                    headers_extra=[(b"accept", b"application/x-ndjson")],
                )
            )
            self.assertEqual(st_chat, 200)
            chat_evts = [json.loads(line) for line in raw_chat.splitlines() if line.strip()]
            done_evt = next(e for e in chat_evts if e.get("type") == "done")
            chat_sid = done_evt.get("chat_session_id", "")
            self.assertTrue(chat_sid.startswith("chat_"))

            # Verify text/event-stream SSE framing also streams cleanly without buffering
            st_sse, raw_sse = asyncio.run(
                self._call_asgi(
                    "POST",
                    "/api/chat",
                    json.dumps({"session_id": "", "message": "Gợi ý nhanh", "history": []}).encode("utf-8"),
                    headers_extra=[(b"accept", b"text/event-stream, application/x-ndjson")],
                )
            )
            self.assertEqual(st_sse, 200)
            sse_lines = [ln for ln in raw_sse.splitlines() if ln.startswith("data: ")]
            self.assertGreaterEqual(len(sse_lines), 2)
            sse_evts = [json.loads(ln[6:]) for ln in sse_lines]
            self.assertEqual(sse_evts[-1].get("type"), "done")

            st_chat_res, raw_chat_res = asyncio.run(self._call_asgi("POST", f"/api/sessions/{chat_sid}/restore"))
            self.assertEqual(st_chat_res, 200)
            restored_chat = json.loads(raw_chat_res)
            self.assertEqual(restored_chat["source_kind"], "chat")
            self.assertEqual(len(restored_chat["chat_history"]), 2)

            # 5) Delete persisted session
            st_del, _ = asyncio.run(self._call_asgi("DELETE", f"/api/sessions/{opened_id}"))
            self.assertEqual(st_del, 200)
            self.assertIsNone(self.store.get_session(opened_id))

    def test_ui_left_sidebar_animations_and_modal_app_syntax(self):
        with open(os.path.join("src", "ui", "index.html"), encoding="utf-8") as fh:
            html = fh.read()
        with open(os.path.join("src", "ui", "styles.css"), encoding="utf-8") as fh:
            css = fh.read()
        with open(os.path.join("src", "ui", "js", "app.js"), encoding="utf-8") as fh:
            app_js = fh.read()
        with open(os.path.join("deploy", "modal_app.py"), encoding="utf-8") as fh:
            modal_src = fh.read()

        self.assertIn('id="left-sidebar"', html)
        self.assertIn('id="btn-toggle-sidebar"', html)
        self.assertIn('id="btn-sidebar-new"', html)
        self.assertIn('id="history-list"', html)

        for css_token in (
            ".left-sidebar",
            ".left-sidebar.collapsed",
            "@keyframes menuDropdownIn",
            "@keyframes viewFadeSlideIn",
            "@keyframes modalCardIn",
            "@keyframes msgPopIn",
            "@media (prefers-reduced-motion: reduce)",
        ):
            self.assertIn(css_token, css)

        for js_sym in (
            "loadSavedSessions",
            "renderHistoryList",
            "restoreHistorySession",
            "commitHistoryRename",
            "setSidebarOpen",
        ):
            self.assertIn(js_sym, app_js)

        tree = ast.parse(modal_src)
        cls_names = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
        fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("HomrGpuWorker", cls_names)
        self.assertIn("OllamaTutorWorker", cls_names)
        self.assertIn("fastapi_app", fn_names)
        self.assertIn("min_containers=0", modal_src)
        self.assertIn("modal.Volume.from_name", modal_src)
        self.assertIn("chunk_size=1", modal_src)


if __name__ == "__main__":
    unittest.main()
