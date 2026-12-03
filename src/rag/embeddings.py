import importlib.util
import os
from typing import Any

try:
    from langchain_core.embeddings import Embeddings as _LangChainEmbeddings
except ImportError:  # Allows lightweight unit tests when langchain_core is absent
    _LangChainEmbeddings = object

from src.config import EMBEDDING_DEVICE, EMBEDDING_MODEL_NAME, VECTOR_COLLECTION_NAME


class _PrefixedEmbeddings(_LangChainEmbeddings):
    """
    Adapter inheriting langchain_core Embeddings that prepends asymmetric retrieval
    prefixes (e.g. E5's 'query: ' and 'passage: ') while keeping stored document text clean.
    """

    def __init__(self, base_embeddings: Any, query_prefix: str = "", passage_prefix: str = ""):
        self.base = base_embeddings
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.passage_prefix:
            texts = [
                t if t.startswith(self.passage_prefix) else f"{self.passage_prefix}{t}"
                for t in texts
            ]
        return self.base.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        if self.query_prefix and not text.startswith(self.query_prefix):
            text = f"{self.query_prefix}{text}"
        return self.base.embed_query(text)

    def __call__(self, text: str) -> list[float]:
        return self.embed_query(text)


def build_embedding_adapter(base_embeddings: Any, model_name: str):
    """Apply E5 asymmetric prefixes automatically for intfloat/*e5* models."""
    if "e5" in (model_name or "").lower():
        return _PrefixedEmbeddings(
            base_embeddings,
            query_prefix="query: ",
            passage_prefix="passage: ",
        )
    return base_embeddings


class DocumentEmbedder:
    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        device: str = EMBEDDING_DEVICE,
    ):
        # Keep sentence-transformers on PyTorch so transformers>=4.38 never sets TF_USE_LEGACY_KERAS="1"
        os.environ.setdefault("USE_TF", "0")
        from langchain_community.embeddings import HuggingFaceEmbeddings

        self.model_name = model_name
        self.device = (device or "cpu").strip().lower()
        kwargs = {"model_kwargs": {"device": self.device}} if self.device in ("cpu", "cuda") else {}
        base = HuggingFaceEmbeddings(model_name=self.model_name, **kwargs)
        if importlib.util.find_spec("tf_keras") is None:
            os.environ.pop("TF_USE_LEGACY_KERAS", None)
        self.embeddings = build_embedding_adapter(base, self.model_name)

    def embed_documents(
        self,
        documents: list[dict[str, Any]],
        collection_name: str = VECTOR_COLLECTION_NAME,
    ):
        """
        Embed structured score documents (text + metadata such as measure number)
        into an in-memory Qdrant vector database.
        """
        from langchain_community.vectorstores import Qdrant

        if not documents:
            documents = [{"text": "Empty score.", "metadata": {"chunk_type": "empty"}}]

        texts = [d["text"] for d in documents]
        metadatas = [d.get("metadata", {}) for d in documents]

        return Qdrant.from_texts(
            texts=texts,
            metadatas=metadatas,
            embedding=self.embeddings,
            location=":memory:",
            collection_name=collection_name,
            force_recreate=True,
        )

    def embed_chunks(
        self,
        chunks: list[str],
        collection_name: str = VECTOR_COLLECTION_NAME,
    ):
        """
        Backward-compatible wrapper for plain-text chunk embedding.
        """
        docs = [{"text": c, "metadata": {"chunk_type": "measure"}} for c in chunks]
        return self.embed_documents(docs, collection_name=collection_name)
