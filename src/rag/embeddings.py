import os
from langchain_community.vectorstores import Qdrant
from langchain_community.embeddings import HuggingFaceEmbeddings

class DocumentEmbedder:
    def __init__(self, persist_dir="data/vector_db"):
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        # Using a fast, local embedding model
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    def embed_chunks(self, chunks: list[str], collection_name: str = "music_score"):
        """
        Embeds the text chunks and stores them in a local Qdrant vector database.
        Returns the vector store object.
        """
        # For this MVP, we recreate the collection for each upload to keep things simple.
        # Using in-memory storage to prevent file lock crashes when uploading new songs.
        vector_store = Qdrant.from_texts(
            texts=chunks,
            embedding=self.embeddings,
            location=":memory:",
            collection_name=collection_name,
            force_recreate=True
        )
        return vector_store
