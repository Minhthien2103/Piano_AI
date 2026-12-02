import asyncio
from dataclasses import dataclass
import importlib.util
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from src.app.main import ScoreSession, _SESSIONS, app
from src.rag.chatbot import HybridScoreSessionChain, MusicTutorChatbot, extract_requested_measures
from src.rag.embeddings import build_embedding_adapter

HAS_MUSIC21 = importlib.util.find_spec("music21") is not None


@dataclass
class _FakeDoc:
    page_content: str
    metadata: dict


class _FakeVectorStore:
    def __init__(self, docs: list[_FakeDoc]):
        self.docs = docs
        self.last_query = None

    def similarity_search(self, query: str, k: int = 5):
        self.last_query = query
        return self.docs[:k]


class _FakePrompt:
    def format(self, **kwargs) -> str:
        return (
            f"OVERVIEW:\n{kwargs['score_overview']}\n\n"
            f"CONTEXT:\n{kwargs['context']}\n\n"
            f"HISTORY:\n{kwargs['history']}\n\n"
            f"QUESTION:\n{kwargs['input']}"
        )


class _FakeResponse:
    def __init__(self, content: str):
        self.content = content


class _FakeLLM:
    def __init__(self):
        self.last_prompt = ""

    def invoke(self, prompt_text: str):
        self.last_prompt = prompt_text
        return _FakeResponse("Trả lời mẫu bám sát bản nhạc.")


class _FakeStreamingLLM(_FakeLLM):
    def stream(self, prompt_text: str):
        self.last_prompt = prompt_text
        for tok in ["Ô nhịp ", "12 ", "gồm ", "hợp âm Bb."]:
            yield _FakeResponse(tok)


class _DummyBaseEmbeddings:
    def __init__(self):
        self.docs_called = None
        self.query_called = None

    def embed_documents(self, texts: list[str]):
        self.docs_called = texts
        return [[0.1, 0.2] for _ in texts]

    def embed_query(self, text: str):
        self.query_called = text
        return [0.1, 0.2]


class TestPhase1HybridRAG(unittest.TestCase):
    def test_extract_requested_measures_vi_and_en(self):
        self.assertEqual(extract_requested_measures("Ô nhịp 12 đánh sao?"), [12])
        self.assertEqual(extract_requested_measures("Giải thích ô nhịp thứ 5"), [5])
        self.assertEqual(extract_requested_measures("Từ ô nhịp 10 đến ô nhịp 13"), [10, 11, 12, 13])
        self.assertEqual(extract_requested_measures("Check measures 4-6 and m.9"), [4, 5, 6, 9])
        self.assertEqual(extract_requested_measures("Phân tích tổng quan bài này"), [])

    def test_hybrid_chain_injects_overview_exact_measures_and_clean_history(self):
        measures = {
            11: "Piece: Vet Mua | Measure: 11 | Key: Bb major\nRight Hand (RH, Treble): C5(e) D5(e)",
            12: "Piece: Vet Mua | Measure: 12 | Key: Bb major\nRight Hand (RH, Treble): F5(q.)\nLeft Hand (LH, Bass): [Voice 5] D4(q.) | [Voice 6] Bb2(h.)",
            13: "Piece: Vet Mua | Measure: 13 | Key: Bb major\nRight Hand (RH, Treble): Eb5(e)",
        }
        vstore = _FakeVectorStore([
            _FakeDoc(measures[12], {"measure": 12}),
            _FakeDoc("Piece: Vet Mua | Measure: 20 | Key: Bb major", {"measure": 20}),
        ])
        llm = _FakeLLM()
        chain = HybridScoreSessionChain(
            llm=llm,
            prompt=_FakePrompt(),
            vector_store=vstore,
            score_summary="Piece: Vet Mua | Key: Bb major | Time Signature: 6/8 | Total Measures: 109",
            measures_by_num=measures,
            top_k=2,
        )

        out = chain.invoke({
            "input": "Ô nhịp 12 tay trái bấm gì?",
            "history": "User: Bài này giọng gì?\nAssistant: Giọng Si giáng trưởng.",
        })

        self.assertEqual(out["answer"], "Trả lời mẫu bám sát bản nhạc.")
        # Retrieval query must NOT be polluted by history text
        self.assertEqual(vstore.last_query, "Ô nhịp 12 tay trái bấm gì?")
        # Prompt must contain global overview, exact measure 12 (+ neighbors 11, 13), and history
        self.assertIn("Total Measures: 109", llm.last_prompt)
        self.assertIn("Measure: 12", llm.last_prompt)
        self.assertIn("Measure: 11", llm.last_prompt)
        self.assertIn("Measure: 13", llm.last_prompt)
        self.assertIn("Voice 6", llm.last_prompt)
        self.assertIn("Giọng Si giáng trưởng", llm.last_prompt)
        # Measure 12 should not be duplicated between exact section and semantic section
        self.assertEqual(llm.last_prompt.count("Measure: 12"), 1)

    def test_e5_embedding_prefix_adapter(self):
        base_e5 = _DummyBaseEmbeddings()
        e5 = build_embedding_adapter(base_e5, "intfloat/multilingual-e5-small")
        e5.embed_documents(["Measure: 1"])
        e5.embed_query("ô nhịp 1")
        self.assertEqual(base_e5.docs_called, ["passage: Measure: 1"])
        self.assertEqual(base_e5.query_called, "query: ô nhịp 1")
        # Legacy Qdrant / LangChain callable fallback must also work
        self.assertEqual(e5("ô nhịp 2"), [0.1, 0.2])
        self.assertEqual(base_e5.query_called, "query: ô nhịp 2")

        base_minilm = _DummyBaseEmbeddings()
        minilm = build_embedding_adapter(base_minilm, "all-MiniLM-L6-v2")
        minilm.embed_documents(["Measure: 1"])
        minilm.embed_query("ô nhịp 1")
        self.assertEqual(base_minilm.docs_called, ["Measure: 1"])
        self.assertEqual(base_minilm.query_called, "ô nhịp 1")

    def test_hybrid_chain_and_chat_endpoint_token_streaming(self):
        vstore = _FakeVectorStore([_FakeDoc("Measure: 12", {"measure": 12})])
        llm = _FakeStreamingLLM()
        chain = HybridScoreSessionChain(
            llm=llm,
            prompt=_FakePrompt(),
            vector_store=vstore,
            score_summary="Piece: Vet Mua",
            measures_by_num={12: "Measure: 12"},
        )

        # Direct chain token stream
        tokens = list(chain.stream({"input": "Giải thích ô nhịp 12", "history": ""}))
        self.assertEqual(tokens, ["Ô nhịp ", "12 ", "gồm ", "hợp âm Bb."])

        # ASGI /api/chat NDJSON token stream
        _SESSIONS.clear()
        _SESSIONS["chat_s1"] = ScoreSession(
            session_id="chat_s1",
            filename="Vet_mua.musicxml",
            musicxml_path="dummy.musicxml",
            musicxml_name="Vet_mua.musicxml",
            omr_engine="audiveris",
            roll_data={"notes": []},
            analysis={"metrics": {"overall": 6.0}},
            qa_chain=chain,
            rag_ready=True,
        )

        async def _call_stream_chat():
            body = json.dumps({"session_id": "chat_s1", "message": "Ô nhịp 12?", "history": []}).encode("utf-8")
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
                "client": ("127.0.0.1", 50002),
                "server": ("127.0.0.1", 8000),
            }
            messages = []
            sent = False

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                await asyncio.sleep(10)
                return {"type": "http.disconnect"}

            async def send(msg):
                messages.append(msg)

            fake_bot = object.__new__(MusicTutorChatbot)
            with tempfile.TemporaryDirectory() as tmp_sess_dir:
                from src.app.session_store import SessionStore

                with patch("src.app.main._get_chatbot", return_value=fake_bot), patch(
                    "src.app.main.get_session_store",
                    return_value=SessionStore(tmp_sess_dir),
                ):
                    await app(scope, receive, send)
            status = next(m["status"] for m in messages if m["type"] == "http.response.start")
            raw = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
            return status, [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]

        try:
            status, events = asyncio.run(_call_stream_chat())
            self.assertEqual(status, 200)
            token_events = [e for e in events if e["type"] == "token"]
            done_events = [e for e in events if e["type"] == "done"]
            self.assertEqual([e["delta"] for e in token_events], ["Ô nhịp ", "12 ", "gồm ", "hợp âm Bb."])
            self.assertEqual(done_events[0]["answer"], "Ô nhịp 12 gồm hợp âm Bb.")
        finally:
            _SESSIONS.clear()


@unittest.skipUnless(HAS_MUSIC21, "music21 not installed in active interpreter")
class TestPhase1MusicXMLParser(unittest.TestCase):
    def test_parser_preserves_polyphonic_voices_and_rh_lh_labels(self):
        from src.parser.mxml_parser import MusicXMLParser

        xml_content = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0.3">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>-2</fifths></key>
        <time><beats>6</beats><beat-type>8</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch><duration>3</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>3</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>6</duration></backup>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>3</duration><voice>5</voice><staff>2</staff></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>3</duration><voice>5</voice><staff>2</staff></note>
      <backup><duration>6</duration></backup>
      <note><pitch><step>B</step><alter>-1</alter><octave>2</octave></pitch><duration>6</duration><voice>6</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""

        with tempfile.TemporaryDirectory() as tmp:
            xml_path = os.path.join(tmp, "poly_test.musicxml")
            with open(xml_path, "w", encoding="utf-8") as f:
                f.write(xml_content)

            parser = MusicXMLParser()
            score = parser.parse_score(xml_path)
            roll = parser.parse_to_roll(xml_path, score=score)
            summary, docs = parser.parse_to_rag_documents(xml_path, score=score, roll_data=roll)

            midis = {n["midi"] for n in roll["notes"]}
            # Must include RH (Bb4=70, D5=74), LH voice 5 (D4=62, F4=65), AND LH voice 6 (Bb2=46)
            self.assertEqual(midis, {46, 62, 65, 70, 74})
            self.assertEqual(len(docs), 1)
            chunk_text = docs[0]["text"]
            self.assertIn("Right Hand (RH), Treble", chunk_text)
            self.assertIn("Left Hand (LH), Bass", chunk_text)
            self.assertIn("Bb2(h.)", chunk_text)
            self.assertIn("Total Measures: 1", summary)


if __name__ == "__main__":
    unittest.main()
