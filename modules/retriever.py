"""Retrieval helpers for RAG queries.

Retrieval means finding the most relevant indexed document chunks for a user
question. The question is converted into an embedding, then ChromaDB searches
for stored chunk embeddings that are closest in meaning.
"""

from pathlib import Path
from typing import Any

from modules.embeddings import EmbeddingClient
from modules.vector_store import VectorStore


class Retriever:
    """Find relevant chunks from the local ChromaDB vector store."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str,
        embedding_model_name: str,
        top_k: int,
    ) -> None:
        """Prepare retrieval dependencies."""

        self.top_k = top_k
        self.embedding_client = EmbeddingClient(model_name=embedding_model_name)
        self.vector_store = VectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )

    def retrieve(self, question: str) -> list[dict[str, Any]]:
        """Return top matching chunks for a question."""

        clean_question = question.strip()
        if not clean_question:
            return []

        # The question must use the same embedding model as the indexed chunks.
        # This keeps both vectors in the same "meaning space" for comparison.
        question_embeddings = self.embedding_client.embed_texts([clean_question])
        if not question_embeddings:
            return []

        vector_results = self.vector_store.search(
            query_embedding=question_embeddings[0],
            top_k=self.top_k,
        )
        keyword_results = self.vector_store.keyword_search(clean_question, limit=self.top_k)

        merged: dict[str, dict[str, Any]] = {}
        for result in keyword_results + vector_results:
            chunk_id = str(result.get("chunk_id", ""))
            if not chunk_id:
                continue
            existing = merged.get(chunk_id)
            if existing is None or float(result.get("similarity_score", 0.0)) > float(existing.get("similarity_score", 0.0)):
                merged[chunk_id] = result

        return sorted(
            merged.values(),
            key=lambda item: float(item.get("similarity_score", 0.0)),
            reverse=True,
        )[: self.top_k]
