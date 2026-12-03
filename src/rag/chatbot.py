from dataclasses import dataclass, field
import re
from typing import Any

from src.config import OLLAMA_MODEL_NAME, OLLAMA_TEMPERATURE, RAG_TOP_K

# Match measure references across Vietnamese & English phrasings, including ranges:
# e.g. "ô nhịp 12", "ô nhịp thứ 12", "từ ô nhịp 10 đến ô nhịp 14", "measures 10-14", "m.12", "bar 4"
_MEASURE_PREFIX = r"(?:ô\s*nhịp(?:\s*(?:số|thứ))?|measures?|bars?|mm?\.?|#)"
_MEASURE_RANGE_RE = re.compile(
    rf"{_MEASURE_PREFIX}\s*(\d{{1,4}})\s*(?:-|–|to|through|đến|tới)\s*(?:{_MEASURE_PREFIX}\s*)?(\d{{1,4}})\b",
    re.IGNORECASE,
)
_MEASURE_SINGLE_RE = re.compile(
    rf"{_MEASURE_PREFIX}\s*(\d{{1,4}})\b",
    re.IGNORECASE,
)

# CJK Unified Ideographs + Extensions (Chinese/Kanji characters)
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z\u00C0-\u1EF9]{2,}")
_VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)
_VI_WORDS_RE = re.compile(
    r"\b(?:tôi|toi|bạn|ban|bài|bai|nhạc|nhac|đánh|danh|nhịp|nhip|hợp\s*âm|hop\s*am|tay\s*trái|tay\s*trai|tay\s*phải|tay\s*phai|giọng|giong|tập|tap|gợi\s*ý|goi\s*y|cho|của|cua|trong|này|nay|như|nhu|thế\s*nào|the\s*nao|không|khong|với|voi)\b",
    re.IGNORECASE,
)
_EN_WORDS_RE = re.compile(
    r"\b(?:what|how|which|explain|suggest|recommend|measure|measures|chord|chords|hand|practice|play|key|tempo|please|can\s+you)\b",
    re.IGNORECASE,
)


def contains_cjk(text: str) -> bool:
    return bool(text and _CJK_RE.search(text))


def _strip_cjk(text: str) -> str:
    if not text:
        return ""
    cleaned = _CJK_RE.sub("", text)
    return re.sub(r"[，。！？；：“”‘’【】（）《》、]", " ", cleaned)


def detect_query_language(query: str) -> str:
    """Detect target response language ('vi', 'en', or 'cjk' only if user wrote CJK)."""
    q = (query or "").strip()
    if contains_cjk(q):
        return "cjk"
    if _VI_DIACRITIC_RE.search(q) or _VI_WORDS_RE.search(q):
        return "vi"
    if _EN_WORDS_RE.search(q):
        return "en"
    # Default to Vietnamese for this Vietnamese UI workspace
    return "vi"


def _build_language_directive(lang: str) -> str:
    if lang == "en":
        return (
            "[MANDATORY LANGUAGE RULE: Respond 100% in natural ENGLISH. "
            "STRICTLY FORBIDDEN to output any Chinese or Hanzi characters.]\n"
            "Answer in English:"
        )
    if lang == "cjk":
        return "Answer:"
    return (
        "[QUY TẮC NGÔN NGỮ BẮT BUỘC: Trả lời 100% bằng TIẾNG VIỆT tự nhiên, rõ ràng. "
        "TUYỆT ĐỐI NGHIÊM CẤM viết bất kỳ chữ Hán / tiếng Trung Quốc nào.]\n"
        "Trả lời bằng Tiếng Việt:"
    )


def extract_requested_measures(query: str, max_measures: int = 10) -> list[int]:
    """
    Parse explicit measure numbers or ranges referenced in a user's question.
    Preserves sorted order and caps expansion to protect context length.
    """
    if not query:
        return []

    found: list[int] = []
    seen: set[int] = set()

    for m in _MEASURE_RANGE_RE.finditer(query):
        start_m = int(m.group(1))
        end_m = int(m.group(2))
        if start_m > end_m:
            start_m, end_m = end_m, start_m
        for num in range(start_m, min(end_m + 1, start_m + max_measures)):
            if num not in seen:
                seen.add(num)
                found.append(num)

    for m in _MEASURE_SINGLE_RE.finditer(query):
        num = int(m.group(1))
        if num not in seen:
            seen.add(num)
            found.append(num)

    return sorted(found)[:max_measures]


@dataclass
class HybridScoreSessionChain:
    """
    Combines exact measure lookup, semantic Qdrant retrieval, and an always-present
    Global Score Summary without polluting vector search with conversation history.
    """

    llm: Any
    prompt: Any
    vector_store: Any
    score_summary: str = ""
    measures_by_num: dict[int, str] = field(default_factory=dict)
    top_k: int = RAG_TOP_K

    def retrieve_context(self, query: str) -> str:
        sections: list[str] = []
        included_measures: set[int] = set()

        # 1. Exact measure lookup when user cites measure numbers/ranges
        requested = extract_requested_measures(query)
        exact_chunks: list[str] = []
        if requested and self.measures_by_num:
            # Expand with 1 neighboring measure when user asks about 1-2 specific measures
            targets = list(requested)
            if len(requested) <= 2:
                neighbors = []
                for num in requested:
                    if num - 1 in self.measures_by_num:
                        neighbors.append(num - 1)
                    if num + 1 in self.measures_by_num:
                        neighbors.append(num + 1)
                targets = sorted(set(targets + neighbors))

            for m_num in targets:
                chunk = self.measures_by_num.get(m_num)
                if chunk:
                    exact_chunks.append(chunk)
                    included_measures.add(m_num)

        if exact_chunks:
            sections.append("=== Requested Measures (Exact Match) ===\n" + "\n\n".join(exact_chunks))

        # 2. Clean semantic retrieval on the user's current query only (no chat history noise)
        semantic_chunks: list[str] = []
        if self.vector_store is not None:
            docs = self.vector_store.similarity_search(query, k=self.top_k)
            for doc in docs:
                m_meta = (getattr(doc, "metadata", None) or {}).get("measure")
                if isinstance(m_meta, int) and m_meta in included_measures:
                    continue
                if doc.page_content not in exact_chunks and doc.page_content not in semantic_chunks:
                    semantic_chunks.append(doc.page_content)

        if semantic_chunks:
            sections.append("=== Related Score Excerpts ===\n" + "\n\n".join(semantic_chunks))

        return "\n\n".join(sections) if sections else "No matching measure details retrieved."

    def _format_prompt(self, inputs: dict[str, Any]) -> str:
        query = str(inputs.get("input", "")).strip()
        lang = detect_query_language(query)
        history_text = str(inputs.get("history", "")).strip() or "Không có"
        library_context = str(inputs.get("library_context", "")).strip() or "Không có"
        context = (
            self.retrieve_context(query)
            if (self.vector_store is not None or self.measures_by_num)
            else "Chưa mở bản nhạc cụ thể (người dùng đang hỏi tư vấn chung / tìm bài trong kho)."
        )

        return self.prompt.format(
            score_overview=self.score_summary or "Chưa mở bản nhạc cụ thể.",
            context=context,
            library_context=library_context,
            history=history_text,
            input=query,
            lang_directive=_build_language_directive(lang),
        )

    def _build_cjk_retry_prompt(self, base_prompt: str, lang: str) -> str:
        if lang == "en":
            return (
                base_prompt
                + "\n\n[SYSTEM OVERRIDE: Your previous draft contained Chinese characters, which is FORBIDDEN. "
                "Rewrite the ENTIRE response strictly in 100% ENGLISH with ZERO Chinese characters!]\nEnglish response:"
            )
        return (
            base_prompt
            + "\n\n[CẢNH BÁO HỆ THỐNG: Bản nháp trước của bạn bị lẫn chữ Trung Quốc. "
            "HÃY VIẾT LẠI TOÀN BỘ CÂU TRẢ LỜI BẰNG 100% TIẾNG VIỆT TỰ NHIÊN, TUYỆT ĐỐI KHÔNG DÙNG BẤT KỲ CHỮ HÁN NÀO!]\n"
            "Câu trả lời hoàn toàn bằng Tiếng Việt:"
        )

    def invoke(self, inputs: dict[str, Any]) -> dict[str, str]:
        query = str(inputs.get("input", "")).strip()
        lang = detect_query_language(query)
        formatted = self._format_prompt(inputs)
        msg = self.llm.invoke(formatted)
        answer = msg.content if hasattr(msg, "content") else str(msg)

        if lang != "cjk" and contains_cjk(answer):
            retry_msg = self.llm.invoke(self._build_cjk_retry_prompt(formatted, lang))
            retry_ans = retry_msg.content if hasattr(retry_msg, "content") else str(retry_msg)
            answer = _strip_cjk(retry_ans) if contains_cjk(retry_ans) else retry_ans

        return {"answer": answer}

    def stream(self, inputs: dict[str, Any]):
        """
        Yield response text chunks as the local LLM generates tokens.
        Includes a lookahead CJK gatekeeper that intercepts Qwen Chinese-drift on the opening
        tokens before anything leaks to the UI and seamlessly retries in Vietnamese/English.
        """
        query = str(inputs.get("input", "")).strip()
        lang = detect_query_language(query)
        formatted = self._format_prompt(inputs)

        if not hasattr(self.llm, "stream"):
            res = self.invoke(inputs)
            if res["answer"]:
                yield res["answer"]
            return

        buffer = ""
        flushed = False
        cjk_tripped = False

        for chunk in self.llm.stream(formatted):
            delta = chunk.content if hasattr(chunk, "content") else str(chunk)
            if not delta:
                continue
            if lang != "cjk" and contains_cjk(delta):
                if not flushed:
                    cjk_tripped = True
                    break
                # Late mid-stream slip: strip extraneous CJK characters cleanly without breaking flow
                cleaned_delta = _strip_cjk(delta)
                if cleaned_delta:
                    yield cleaned_delta
                continue
            if not flushed:
                buffer += delta
                if lang == "cjk" or _LATIN_WORD_RE.search(buffer) or len(buffer) >= 48:
                    yield buffer
                    buffer = ""
                    flushed = True
            else:
                yield delta

        if not cjk_tripped:
            if buffer:
                yield buffer
            return

        # Early CJK drift intercepted before anything leaked to UI -> retry with hard override
        retry_prompt = self._build_cjk_retry_prompt(formatted, lang)
        retry_yielded_text = False
        for chunk in self.llm.stream(retry_prompt):
            delta = chunk.content if hasattr(chunk, "content") else str(chunk)
            if not delta:
                continue
            safe_delta = _strip_cjk(delta) if contains_cjk(delta) else delta
            if re.search(r"[A-Za-z0-9\u00C0-\u1EF9]", safe_delta):
                retry_yielded_text = True
            if safe_delta.strip() or retry_yielded_text:
                yield safe_delta
        if not retry_yielded_text:
            yield (
                "Xin lỗi, phản hồi nháp bị lệch ngôn ngữ nên đã được chặn. Bạn hãy bấm nút gửi lại nhé."
                if lang != "en"
                else "Sorry, the draft response drifted out of language and was blocked. Please retry."
            )


class _SystemLockedChatOllama:
    """
    Wraps ChatOllama so Ollama's default Alibaba Qwen system prompt ('You are Qwen...')
    is explicitly replaced by a Vietnamese/English Music Tutor SystemMessage.
    """

    def __init__(self, chat_ollama: Any, system_instruction: str):
        self._base = chat_ollama
        self._system_instruction = system_instruction

    def _to_messages(self, prompt_text: str):
        from langchain_core.messages import HumanMessage, SystemMessage

        return [
            SystemMessage(content=self._system_instruction),
            HumanMessage(content=prompt_text),
        ]

    def invoke(self, prompt_text: str):
        if hasattr(self._base, "invoke_locked"):
            return self._base.invoke_locked(self._system_instruction, prompt_text)
        return self._base.invoke(self._to_messages(prompt_text))

    def stream(self, prompt_text: str):
        if hasattr(self._base, "stream_locked"):
            yield from self._base.stream_locked(self._system_instruction, prompt_text)
            return
        yield from self._base.stream(self._to_messages(prompt_text))


class MusicTutorChatbot:
    def __init__(
        self,
        model_name: str = OLLAMA_MODEL_NAME,
        temperature: float = OLLAMA_TEMPERATURE,
        base_url: str | None = None,
        custom_llm: Any = None,
    ):
        import os
        from langchain_core.prompts import PromptTemplate

        self.model_name = model_name
        if custom_llm is not None:
            raw_llm = custom_llm
        else:
            from langchain_community.chat_models import ChatOllama

            resolved_base = (base_url or os.getenv("PIANO_AI_OLLAMA_BASE_URL", "")).strip()
            llm_kwargs: dict[str, Any] = {"model": model_name, "temperature": temperature}
            if resolved_base:
                llm_kwargs["base_url"] = resolved_base
            raw_llm = ChatOllama(**llm_kwargs)
        top_system_lock = (
            "Bạn là Gia sư Piano & Nhạc lý thông minh của ứng dụng Pianora Studio.\n"
            "QUY TẮC TỐI THƯỢNG: Luôn trả lời cùng ngôn ngữ với câu hỏi của người dùng "
            "(mặc định là TIẾNG VIỆT chuẩn, tự nhiên). "
            "TUYỆT ĐỐI NGHIÊM CẤM sinh chữ Hán hay tiếng Trung Quốc (Chinese / Hanzi) trong mọi câu trả lời."
        )
        self.llm = _SystemLockedChatOllama(raw_llm, top_system_lock)

        system_prompt = (
            "Hãy dựa vào Tổng quan bản nhạc, Ngữ cảnh ô nhịp (nếu đang mở bài) và Danh sách bài có sẵn trong Kho nhạc bên dưới để tư vấn chính xác.\n"
            "- Ký hiệu trường độ nốt: w (tròn), h (trắng), q (đen), e (móc đơn), 16th/32nd (móc kép/móc tam), '.' (chấm dôi), '~' (nối ngân tie).\n"
            "- Khi giải thích bản nhạc đang mở, luôn chỉ rõ Tay phải (RH), Tay trái (LH) và số Ô nhịp.\n"
            "- KHI GỢI Ý BÀI HÁT / TÌM BÀI TƯƠNG TỰ:\n"
            "  1) Ưu tiên gợi ý các bài phù hợp có trong mục 'Kho Bản Nhạc Pianora' bên dưới (giải thích rõ vì sao hợp về kiểu đệm tay trái, nhịp, độ khó hoặc cảm xúc), và BẮT BUỘC gắn thẻ [[song:SONG_ID|Tên Bài]] cho mỗi bài trong kho để giao diện hiện nút Tập ngay.\n"
            "  2) Có thể gợi ý thêm 1–3 bài nổi tiếng bên ngoài cùng phong cách (ghi rõ là bài ngoài kho).\n"
            "- Nếu thông tin ô nhịp chưa rõ, hãy nói thẳng và hướng dẫn dựa trên nhạc lý chuẩn.\n\n"
            "Tổng quan bản nhạc đang mở:\n{score_overview}\n\n"
            "Chi tiết ô nhịp liên quan:\n{context}\n\n"
            "Kho Bản Nhạc Pianora (Các bài phù hợp nhất):\n{library_context}\n\n"
            "Hội thoại gần đây:\n{history}\n\n"
            "Câu hỏi hiện tại:\n{input}\n\n"
            "{lang_directive}"
        )
        self.prompt = PromptTemplate.from_template(system_prompt)

    def get_qa_chain(
        self,
        vector_store,
        score_summary: str = "",
        measure_docs: list[dict[str, Any]] | None = None,
    ) -> HybridScoreSessionChain:
        """
        Build a hybrid retrieval chain combining exact measure lookup, global score overview,
        and Qdrant semantic search.
        """
        measures_by_num: dict[int, str] = {}
        if measure_docs:
            for doc in measure_docs:
                m_num = (doc.get("metadata") or {}).get("measure")
                if isinstance(m_num, int):
                    measures_by_num[m_num] = doc["text"]

        return HybridScoreSessionChain(
            llm=self.llm,
            prompt=self.prompt,
            vector_store=vector_store,
            score_summary=score_summary,
            measures_by_num=measures_by_num,
            top_k=RAG_TOP_K,
        )

    def _build_history_text(self, history: list[dict] | None, allow_cjk: bool = False) -> str:
        if not history:
            return ""
        recent = history[-6:]
        lines = []
        for m in recent:
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            if not allow_cjk and contains_cjk(content):
                # Drop or scrub prior Chinese-glitched turns so they never poison Qwen's next turn
                content = _strip_cjk(content).strip()
                if len(content) < 4:
                    continue
            lines.append(f"{m.get('role', 'user').capitalize()}: {content}")
        return "\n".join(lines)

    def get_answer(
        self,
        query: str,
        qa_chain: HybridScoreSessionChain | None = None,
        history: list[dict] | None = None,
        library_context: str = "",
    ) -> str:
        """
        Query the hybrid chain (or standalone catalog chain when no sheet is open).
        """
        chain = qa_chain or self.get_qa_chain(vector_store=None, score_summary="", measure_docs=None)
        history_text = self._build_history_text(history, allow_cjk=contains_cjk(query))
        response = chain.invoke(
            {
                "input": query,
                "history": history_text,
                "library_context": library_context,
            }
        )
        return response["answer"]

    def stream_answer(
        self,
        query: str,
        qa_chain: HybridScoreSessionChain | None = None,
        history: list[dict] | None = None,
        library_context: str = "",
    ):
        """
        Stream answer tokens progressively from the hybrid RAG chain (or standalone catalog chain).
        """
        chain = qa_chain or self.get_qa_chain(vector_store=None, score_summary="", measure_docs=None)
        history_text = self._build_history_text(history, allow_cjk=contains_cjk(query))
        yield from chain.stream(
            {
                "input": query,
                "history": history_text,
                "library_context": library_context,
            }
        )
