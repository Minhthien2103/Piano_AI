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
        history_text = str(inputs.get("history", "")).strip() or "None"
        context = self.retrieve_context(query)

        return self.prompt.format(
            score_overview=self.score_summary or "Not available.",
            context=context,
            history=history_text,
            input=query,
        )

    def invoke(self, inputs: dict[str, Any]) -> dict[str, str]:
        formatted = self._format_prompt(inputs)
        msg = self.llm.invoke(formatted)
        answer = msg.content if hasattr(msg, "content") else str(msg)
        return {"answer": answer}

    def stream(self, inputs: dict[str, Any]):
        """Yield response text chunks as the local LLM generates tokens."""
        formatted = self._format_prompt(inputs)
        if hasattr(self.llm, "stream"):
            for chunk in self.llm.stream(formatted):
                delta = chunk.content if hasattr(chunk, "content") else str(chunk)
                if delta:
                    yield delta
        else:
            msg = self.llm.invoke(formatted)
            answer = msg.content if hasattr(msg, "content") else str(msg)
            if answer:
                yield answer


class MusicTutorChatbot:
    def __init__(self, model_name: str = OLLAMA_MODEL_NAME, temperature: float = OLLAMA_TEMPERATURE):
        from langchain_community.chat_models import ChatOllama
        from langchain_core.prompts import PromptTemplate

        self.model_name = model_name
        self.llm = ChatOllama(model=model_name, temperature=temperature)

        system_prompt = (
            "You are an expert music theory tutor and piano teacher.\n"
            "Use BOTH the Global Score Overview and the Retrieved Measures below to answer accurately.\n"
            "- Note formatting: durations use w (whole), h (half), q (quarter), e (eighth), 16th/32nd, '.' for dotted, '~' for tied notes.\n"
            "- Be concrete about Right Hand (RH) vs Left Hand (LH) and measure numbers.\n"
            "- If a detail is missing or unclear (for example due to OMR errors), say so honestly and answer using general music theory.\n"
            "- IMPORTANT: Always answer in the exact same language as the user's question.\n\n"
            "Global Score Overview:\n{score_overview}\n\n"
            "Retrieved Score Context:\n{context}\n\n"
            "Recent Conversation:\n{history}\n\n"
            "Current Question:\n{input}"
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

    def _build_history_text(self, history: list[dict] | None) -> str:
        if not history:
            return ""
        recent = history[-6:]
        return "\n".join(
            f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}"
            for m in recent
            if m.get("content")
        )

    def get_answer(
        self,
        query: str,
        qa_chain: HybridScoreSessionChain,
        history: list[dict] | None = None,
    ) -> str:
        """
        Query the hybrid chain with clean separation between retrieval query and chat history.
        """
        history_text = self._build_history_text(history)
        response = qa_chain.invoke({"input": query, "history": history_text})
        return response["answer"]

    def stream_answer(
        self,
        query: str,
        qa_chain: HybridScoreSessionChain,
        history: list[dict] | None = None,
    ):
        """
        Stream answer tokens progressively from the hybrid RAG chain.
        """
        history_text = self._build_history_text(history)
        yield from qa_chain.stream({"input": query, "history": history_text})
