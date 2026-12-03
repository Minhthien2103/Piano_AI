import asyncio
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from src.app.main import (
    _SESSIONS,
    app,
    get_library_song_thumbnail,
    list_library_songs,
    sync_library_endpoint,
)
from src.rag.chatbot import (
    HybridScoreSessionChain,
    MusicTutorChatbot,
    _build_language_directive,
    _strip_cjk,
    contains_cjk,
    detect_query_language,
)
from src.library.catalog import (
    LIBRARY_QDRANT_COLLECTION,
    LibraryCatalogRetriever,
    _is_clean_page1_png,
    ensure_song_thumbnail,
    load_library_catalog,
    sanitize_score_composer,
    sanitize_score_title,
    sync_library_catalog,
)


class _FakeQdrantStore:
    def __init__(self, docs):
        self.docs = docs
        self.queries = []

    def similarity_search(self, query: str, k: int = 8):
        self.queries.append(query)
        from dataclasses import dataclass

        @dataclass
        class _D:
            page_content: str
            metadata: dict

        return [_D(d["text"], d["metadata"]) for d in self.docs[:k]]


class _FakeCatalogEmbedder:
    def __init__(self):
        self.collections_built = []

    def embed_documents(self, docs, collection_name: str = ""):
        self.collections_built.append((collection_name, len(docs)))
        return _FakeQdrantStore(docs)


class TestSongLibraryAndCatalogTutor(unittest.TestCase):
    def setUp(self):
        _SESSIONS.clear()
        self._tmp_sessions = tempfile.TemporaryDirectory()
        from src.app.session_store import SessionStore
        self._store_patcher = patch("src.app.main.get_session_store", return_value=SessionStore(self._tmp_sessions.name))
        self._store_patcher.start()

    def tearDown(self):
        self._store_patcher.stop()
        self._tmp_sessions.cleanup()
        _SESSIONS.clear()

    def test_benchmark_catalog_discovers_all_21_songs_and_incremental_sync(self):
        res = sync_library_catalog(force_rescan=True)
        self.assertGreaterEqual(res["total"], 21)
        ids = {s["song_id"] for s in res["songs"]}
        for expected_id in ("vet_mua", "mo", "cause_i_love_you", "chuyen_doi_ta", "river_flows_in_you"):
            self.assertIn(expected_id, ids)

        # Incremental sync in an isolated temp benchmark directory detects newly added songs
        with tempfile.TemporaryDirectory() as tmp_d:
            sub_bench = os.path.join(tmp_d, "benchmark")
            cat_json = os.path.join(tmp_d, "catalog.json")
            os.makedirs(os.path.join(sub_bench, "vet_mua"), exist_ok=True)
            shutil.copy2(
                os.path.join("data", "piano_sheet", "benchmark", "vet_mua", "vet-mua.mxl"),
                os.path.join(sub_bench, "vet_mua", "vet-mua.mxl"),
            )

            r1 = sync_library_catalog(benchmark_dir=sub_bench, catalog_path=cat_json, force_rescan=False)
            self.assertEqual(r1["total"], 1)
            self.assertEqual(r1["added"], 1)

            # Second sync with no changes adds 0
            r2 = sync_library_catalog(benchmark_dir=sub_bench, catalog_path=cat_json, force_rescan=False)
            self.assertEqual(r2["total"], 1)
            self.assertEqual(r2["added"], 0)

            # Adding a new song folder automatically registers it on sync!
            os.makedirs(os.path.join(sub_bench, "brand_new_ballad"), exist_ok=True)
            shutil.copy2(
                os.path.join("data", "piano_sheet", "benchmark", "mo", "mo.mxl"),
                os.path.join(sub_bench, "brand_new_ballad", "brand_new_ballad.mxl"),
            )
            r3 = sync_library_catalog(benchmark_dir=sub_bench, catalog_path=cat_json, force_rescan=False)
            self.assertEqual(r3["total"], 2)
            self.assertEqual(r3["added"], 1)
            new_entry = next(s for s in r3["songs"] if s["song_id"] == "brand_new_ballad")
            self.assertTrue(new_entry["key"])
            self.assertIn(new_entry["level"], ("Cơ bản", "Trung bình", "Nâng cao"))
            self.assertTrue(new_entry["lh_style_short"])

    def test_qdrant_library_collection_and_vet_mua_similarity_ranking(self):
        songs = sync_library_catalog(force_rescan=False)["songs"]
        fake_emb = _FakeCatalogEmbedder()
        retriever = LibraryCatalogRetriever()

        ctx = retriever.retrieve_relevant_songs(
            "Tôi thích đánh bài Vết mưa, tìm cho tôi các bài có kiểu đánh giống vậy",
            songs=songs,
            embedder=fake_emb,
            top_k=5,
        )
        self.assertEqual(len(fake_emb.collections_built), 1)
        self.assertEqual(fake_emb.collections_built[0][0], LIBRARY_QDRANT_COLLECTION)
        self.assertIn("[ID: vet_mua]", ctx)
        self.assertIn("[ID: chuyen_doi_ta]", ctx)

        # Second call reuses cached Qdrant index until invalidated
        retriever.retrieve_relevant_songs("Gợi ý bài dễ cho người mới", songs=songs, embedder=fake_emb, top_k=4)
        self.assertEqual(len(fake_emb.collections_built), 1)
        retriever.invalidate()
        retriever.retrieve_relevant_songs("Gợi ý bài dễ cho người mới", songs=songs, embedder=fake_emb, top_k=4)
        self.assertEqual(len(fake_emb.collections_built), 2)

    def test_library_endpoints_open_song_thumbnail_and_no_session_chat(self):
        lib = asyncio.run(list_library_songs())
        self.assertGreaterEqual(lib["total"], 21)

        sync_res = asyncio.run(sync_library_endpoint())
        self.assertGreaterEqual(sync_res["total"], 21)

        thumb_resp = asyncio.run(get_library_song_thumbnail("vet_mua"))
        self.assertTrue(os.path.isfile(thumb_resp.path))

        async def _post_asgi(path: str, payload_bytes: bytes, accept: str = "application/json", headers_extra=None):
            hdrs = [
                (b"host", b"127.0.0.1:8000"),
                (b"accept", accept.encode("ascii")),
            ]
            if payload_bytes:
                hdrs.append((b"content-type", b"application/json"))
            if headers_extra:
                hdrs.extend(headers_extra)
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": path,
                "raw_path": path.encode("ascii"),
                "query_string": b"",
                "headers": hdrs,
                "client": ("127.0.0.1", 50009),
                "server": ("127.0.0.1", 8000),
            }
            msgs = []
            sent = False

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": payload_bytes, "more_body": False}
                await asyncio.sleep(5)
                return {"type": "http.disconnect"}

            async def send(m):
                msgs.append(m)

            await app(scope, receive, send)
            status = next(m["status"] for m in msgs if m["type"] == "http.response.start")
            raw_out = b"".join(m.get("body", b"") for m in msgs if m["type"] == "http.response.body").decode("utf-8")
            return status, raw_out

        st_json, raw_json = asyncio.run(
            _post_asgi(
                "/api/library/vet_mua/open",
                json.dumps({"previous_session_id": ""}).encode("utf-8"),
                accept="application/json",
            )
        )
        self.assertEqual(st_json, 200)
        opened = json.loads(raw_json)
        self.assertEqual(opened["filename"], "Vết Mưa")
        self.assertEqual(opened["omr_engine"], "library")
        self.assertGreater(len(opened["roll_data"]["notes"]), 50)

        # Verify empty body POST also works cleanly and NDJSON progress stream emits progress -> result
        st_nd, raw_nd = asyncio.run(
            _post_asgi("/api/library/vet_mua/open", b"", accept="application/x-ndjson")
        )
        self.assertEqual(st_nd, 200)
        nd_events = [json.loads(line) for line in raw_nd.splitlines() if line.strip()]
        self.assertTrue(any(e.get("type") == "progress" for e in nd_events))
        self.assertEqual(nd_events[-1].get("type"), "result")
        self.assertEqual(nd_events[-1]["data"]["filename"], "Vết Mưa")

        # Verify /api/chat works WITHOUT an active score session for repertoire advice
        captured = {}

        class _FakeBot:
            def stream_answer(self, q, chain, hist, library_context=""):
                captured["query"] = q
                captured["chain"] = chain
                captured["library_context"] = library_context
                yield "Bạn nên thử [[song:chuyen_doi_ta|Chuyện Đôi Ta]] vì cùng nhịp 6/8."

        async def _call_no_session_chat():
            body = json.dumps(
                {
                    "session_id": "",
                    "message": "Tôi thích đánh bài Vết mưa, tìm bài giống vậy",
                    "history": [],
                }
            ).encode("utf-8")
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/api/chat",
                "raw_path": b"/api/chat",
                "query_string": b"",
                "headers": [
                    (b"host", b"127.0.0.1:8000"),
                    (b"content-type", b"application/json"),
                    (b"accept", b"application/x-ndjson"),
                ],
                "client": ("127.0.0.1", 50009),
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

            with patch("src.app.main._get_chatbot", return_value=_FakeBot()):
                await app(scope, receive, send)
            raw_out = b"".join(m.get("body", b"") for m in msgs if m["type"] == "http.response.body").decode("utf-8")
            return [json.loads(line) for line in raw_out.splitlines() if line.strip()]

        events = asyncio.run(_call_no_session_chat())
        self.assertTrue(any(e.get("type") == "done" for e in events))
        self.assertIsNone(captured["chain"])
        self.assertIn("chuyen_doi_ta", captured["library_context"])

        with open(os.path.join("src", "ui", "index.html"), encoding="utf-8") as fh:
            html = fh.read()
        with open(os.path.join("src", "ui", "styles.css"), encoding="utf-8") as fh:
            css = fh.read()
        with open(os.path.join("src", "ui", "js", "app.js"), encoding="utf-8") as fh:
            app_js = fh.read()
        self.assertEqual(app.title, "Pianora Studio")
        self.assertIn("<title>Pianora</title>", html)
        self.assertIn('id="btn-brand-home"', html)
        self.assertIn('<span class="brand-name">Pianora</span>', html)
        self.assertIn('id="market-view"', html)
        self.assertIn('id="market-open-loading"', html)
        self.assertIn('id="btn-open-market"', html)
        self.assertIn('id="btn-sync-market"', html)
        self.assertIn('id="roll-bpm" class="tabular" type="number" min="20" max="300" step="5"', html)
        self.assertIn(".brand-btn", css)
        self.assertIn(".market-play-cta", css)
        self.assertIn(".chat-song-pill", css)
        self.assertIn(".msg-actions", css)
        self.assertIn("goHomeView", app_js)
        self.assertIn("resumeActiveStudioView", app_js)
        self.assertIn("btn-msg-copy", app_js)
        self.assertIn("btn-msg-retry", app_js)
        self.assertIn("syncBpmInput", app_js)

    def test_chinese_language_guard_and_retry_in_chatbot(self):
        self.assertEqual(detect_query_language("Gợi ý 3 bài dễ cho người mới"), "vi")
        self.assertEqual(detect_query_language("goi y bai cho toi"), "vi")
        self.assertEqual(detect_query_language("Recommend easy piano songs please"), "en")
        self.assertEqual(detect_query_language("请推荐适合初学者的曲目"), "cjk")

        self.assertFalse(contains_cjk(_build_language_directive("vi")))
        self.assertFalse(contains_cjk(_build_language_directive("en")))
        self.assertTrue(contains_cjk("当然，对于初学者来说"))
        self.assertEqual(_strip_cjk("Gợi ý: 当然 Vết Mưa").strip(), "Gợi ý:  Vết Mưa")

        class _Template:
            def format(self, **kw):
                return f"{kw['history']}\n{kw['input']}\n{kw['lang_directive']}"

        class _Chunk:
            def __init__(self, text):
                self.content = text

        class _ChineseThenVietnameseLLM:
            def __init__(self):
                self.calls = []

            def invoke(self, prompt_text):
                self.calls.append(("invoke", prompt_text))
                if len(self.calls) == 1:
                    return _Chunk("当然，对于初学者来说，选择合适的曲目非常重要。")
                return _Chunk("Dưới đây là 3 bài dễ cho người mới: [[song:river_flows_in_you|River Flows In You]].")

            def stream(self, prompt_text):
                self.calls.append(("stream", prompt_text))
                if len(self.calls) == 1:
                    for tok in ["当然，", "对于初学者来说，", "以下是三个建议："]:
                        yield _Chunk(tok)
                else:
                    for tok in ["Mình gợi ý bài ", "[[song:vet_mua|Vết Mưa]] ", "rất phù hợp để luyện tập."]:
                        yield _Chunk(tok)

        bot_stub = MusicTutorChatbot.__new__(MusicTutorChatbot)
        history_cleaned = bot_stub._build_history_text(
            [
                {"role": "user", "content": "Gợi ý bài dễ"},
                {"role": "assistant", "content": "当然，对于初学者来说..."},
            ],
            allow_cjk=False,
        )
        self.assertFalse(contains_cjk(history_cleaned))

        llm1 = _ChineseThenVietnameseLLM()
        chain1 = HybridScoreSessionChain(llm=llm1, prompt=_Template(), vector_store=None)
        res = chain1.invoke({"input": "Gợi ý bài cho người mới", "history": history_cleaned, "library_context": ""})
        self.assertFalse(contains_cjk(res["answer"]))
        self.assertIn("3 bài dễ", res["answer"])

        llm2 = _ChineseThenVietnameseLLM()
        chain2 = HybridScoreSessionChain(llm=llm2, prompt=_Template(), vector_store=None)
        streamed = "".join(chain2.stream({"input": "Gợi ý bài cho người mới", "history": "", "library_context": ""}))
        self.assertFalse(contains_cjk(streamed))
        self.assertIn("Vết Mưa", streamed)

    def test_placeholder_titles_and_composers_are_sanitized(self):
        self.assertEqual(sanitize_score_title("Untitled score"), "")
        self.assertEqual(sanitize_score_title("  untitled   SCORE (2) "), "")
        self.assertEqual(sanitize_score_title("Bản nhạc không tên"), "")
        self.assertEqual(sanitize_score_title("Music21 Fragment"), "")
        self.assertEqual(sanitize_score_title("Hồng Chiêu Nguyện"), "Hồng Chiêu Nguyện")

        self.assertEqual(sanitize_score_composer("Composer / arranger"), "")
        self.assertEqual(sanitize_score_composer("Music21"), "")
        self.assertEqual(sanitize_score_composer("Vũ Cát Tường \n"), "Vũ Cát Tường")

        minimal_mxl_tpl = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>{work_title}</work-title></work>
  {movement}
  <identification>
    <creator type="composer">{composer}</creator>
  </identification>
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"""

        with tempfile.TemporaryDirectory() as tmp_d:
            bench_dir = os.path.join(tmp_d, "benchmark")
            cat_json = os.path.join(tmp_d, "catalog.json")

            song_a = os.path.join(bench_dir, "my_new_ballad")
            os.makedirs(song_a, exist_ok=True)
            xml_a = os.path.join(song_a, "my-new-ballad.musicxml")
            with open(xml_a, "w", encoding="utf-8") as fh:
                fh.write(minimal_mxl_tpl.format(work_title="Untitled score", movement="", composer="Composer / arranger"))

            song_b = os.path.join(bench_dir, "nocturne_study")
            os.makedirs(song_b, exist_ok=True)
            xml_b = os.path.join(song_b, "nocturne-study.musicxml")
            with open(xml_b, "w", encoding="utf-8") as fh:
                fh.write(
                    minimal_mxl_tpl.format(
                        work_title="Bản nhạc không tên",
                        movement="<movement-title>Real Nocturne</movement-title>",
                        composer="Music21",
                    )
                )

            res = sync_library_catalog(benchmark_dir=bench_dir, catalog_path=cat_json, force_rescan=False)
            by_id = {s["song_id"]: s for s in res["songs"]}
            self.assertEqual(by_id["my_new_ballad"]["title"], "My New Ballad")
            self.assertEqual(by_id["my_new_ballad"]["artist"], "Piano Arrangement")
            self.assertEqual(by_id["nocturne_study"]["title"], "Real Nocturne")
            self.assertEqual(by_id["nocturne_study"]["artist"], "Piano Arrangement")

            # Simulate an older stale catalog.json with "Untitled score" -> incremental sync & load self-heal
            with open(cat_json, encoding="utf-8") as fh:
                stale = json.load(fh)
            for item in stale["songs"]:
                if item["song_id"] == "my_new_ballad":
                    item["title"] = "Untitled score"
                    item["artist"] = "Composer / arranger"
            with open(cat_json, "w", encoding="utf-8") as fh:
                json.dump(stale, fh, ensure_ascii=False)

            healed = load_library_catalog(benchmark_dir=bench_dir, catalog_path=cat_json)
            healed_a = next(s for s in healed if s["song_id"] == "my_new_ballad")
            self.assertEqual(healed_a["title"], "My New Ballad")
            self.assertEqual(healed_a["artist"], "Piano Arrangement")

        full_res = sync_library_catalog(force_rescan=True)
        for song in full_res["songs"]:
            self.assertTrue(sanitize_score_title(song["title"]), f"Placeholder title leaked for {song['song_id']}: {song['title']}")
            self.assertTrue(sanitize_score_composer(song["artist"]), f"Placeholder artist leaked for {song['song_id']}: {song['artist']}")

    def test_thumbnail_prefers_pdf_and_ignores_postprocessed_pngs(self):
        from PIL import Image

        self.assertTrue(_is_clean_page1_png("song_p1.png"))
        self.assertTrue(_is_clean_page1_png("page_0.png"))
        self.assertTrue(_is_clean_page1_png("page_1.png"))
        self.assertFalse(_is_clean_page1_png("buong-doi-tay-nhau-ra_p1_oemer_teaser.png"))
        self.assertFalse(_is_clean_page1_png("cause-i-love-you_p1_audiveris_debug.png"))
        self.assertFalse(_is_clean_page1_png("song_p10.png"))

        with tempfile.TemporaryDirectory() as tmp_d:
            song_dir = os.path.join(tmp_d, "bench", "demo_song")
            thumb_dir = os.path.join(tmp_d, "thumbs")
            os.makedirs(song_dir, exist_ok=True)
            pdf_file = os.path.join(song_dir, "demo.pdf")
            with open(pdf_file, "wb") as fh:
                fh.write(b"%PDF-1.4\n")
            teaser_png = os.path.join(song_dir, "demo_p1_oemer_teaser.png")
            Image.new("RGB", (1600, 2100), (255, 0, 128)).save(teaser_png)

            # When PDF rendering succeeds, PDF page 1 MUST win over any PNG in folder
            seen_max_pages = []

            def _fake_render_pdf(pdf_path, out_dir, stem, dpi=200, max_pages=None):
                seen_max_pages.append(max_pages)
                out_p = os.path.join(out_dir, f"{stem}_p1.png")
                Image.new("RGB", (880, 1180), (250, 250, 250)).save(out_p)
                return [out_p]

            song_rec = {"song_id": "demo_song", "pdf_relpath": pdf_file}
            with patch("src.omr.pdf_utils.render_pdf_to_pngs", side_effect=_fake_render_pdf):
                out_thumb = ensure_song_thumbnail(song_rec, thumb_dir=thumb_dir)
            self.assertEqual(seen_max_pages, [1])
            with Image.open(out_thumb) as im:
                self.assertEqual(im.getpixel((10, 10)), (250, 250, 250))

            # If PDF rendering fails, *_oemer_teaser.png must still be ignored; only clean *_p1.png is picked & resized
            os.remove(out_thumb)
            clean_p1 = os.path.join(song_dir, "demo_p1.png")
            Image.new("RGB", (1800, 2400), (240, 248, 255)).save(clean_p1)
            with patch("src.omr.pdf_utils.render_pdf_to_pngs", side_effect=RuntimeError("no pdf engine")):
                out_thumb2 = ensure_song_thumbnail(song_rec, thumb_dir=thumb_dir)
            with Image.open(out_thumb2) as im2:
                self.assertLessEqual(max(im2.size), 1280)
                self.assertEqual(im2.getpixel((10, 10)), (240, 248, 255))

        for sid in ("buong_doi_tay_nhau_ra", "cause_i_love_you"):
            resp = asyncio.run(get_library_song_thumbnail(sid))
            self.assertEqual(resp.headers.get("cache-control"), "no-cache")
            with Image.open(resp.path) as im_real:
                self.assertLessEqual(max(im_real.size), 1300)


if __name__ == "__main__":
    unittest.main()
