"""Vector store helpers for local ChromaDB integration.

ChromaDB stores chunk text, metadata, and embeddings on disk. In a later phase,
the app can ask ChromaDB for chunks that are semantically close to a user
question.
"""

from pathlib import Path
from typing import Any


class VectorStore:
    """Persistent local ChromaDB store for indexed chunks."""

    def __init__(self, persist_directory: Path, collection_name: str = "rag_validation_chunks") -> None:
        """Connect to a persistent ChromaDB collection."""

        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("chromadb is not installed. Run: pip install chromadb") from exc

        try:
            self.client = chromadb.PersistentClient(path=str(self.persist_directory))
            self.collection = self.client.get_or_create_collection(name=self.collection_name)
        except Exception as exc:
            raise RuntimeError(f"Could not open ChromaDB collection '{self.collection_name}': {exc}") from exc

    def add_chunks(self, chunks: list[dict[str, Any]], embeddings: list[list[float]]) -> dict[str, int]:
        """Persist chunks and embeddings while skipping duplicate chunk IDs.

        Args:
            chunks: Chunk dictionaries from TextChunker.
            embeddings: Embedding vectors in the same order as chunks.

        Returns:
            Counts that the Streamlit UI can show to the user.
        """

        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")

        if not chunks:
            return {
                "requested": 0,
                "inserted": 0,
                "skipped_duplicates": 0,
                "total_indexed": self.count(),
            }

        ids = [str(chunk["chunk_id"]) for chunk in chunks]
        existing_ids = self._get_existing_ids(ids)

        new_ids: list[str] = []
        new_documents: list[str] = []
        new_metadatas: list[dict[str, Any]] = []
        new_embeddings: list[list[float]] = []
        skipped_duplicates = 0

        for chunk, embedding in zip(chunks, embeddings):
            chunk_id = str(chunk["chunk_id"])
            if chunk_id in existing_ids:
                skipped_duplicates += 1
                continue

            new_ids.append(chunk_id)
            new_documents.append(str(chunk["text"]))
            new_metadatas.append(self._metadata_for_chroma(chunk))
            new_embeddings.append(embedding)

        if new_ids:
            try:
                self.collection.add(
                    ids=new_ids,
                    documents=new_documents,
                    metadatas=new_metadatas,
                    embeddings=new_embeddings,
                )
            except Exception as exc:
                raise RuntimeError(f"Could not add chunks to ChromaDB: {exc}") from exc

        return {
            "requested": len(chunks),
            "inserted": len(new_ids),
            "skipped_duplicates": skipped_duplicates,
            "total_indexed": self.count(),
        }

    def count(self) -> int:
        """Return the number of chunks currently stored in ChromaDB."""

        try:
            return int(self.collection.count())
        except Exception as exc:
            raise RuntimeError(f"Could not count indexed chunks: {exc}") from exc

    def search(self, query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        """Search for chunks closest to a question embedding.

        ChromaDB returns distances. Smaller distance means closer match. The UI
        shows a simple similarity score by converting distance into 1 - distance.
        """

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.count() == 0:
            return []

        try:
            result = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise RuntimeError(f"Could not search ChromaDB: {exc}") from exc

        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        results: list[dict[str, Any]] = []
        for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
            similarity_score = min(1.0, max(0.0, 1.0 - float(distance)))
            results.append(
                {
                    "chunk_id": chunk_id,
                    "text": document or "",
                    "metadata": metadata or {},
                    "distance": float(distance),
                    "similarity_score": similarity_score,
                }
            )

        return results


    def keyword_search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Return chunks with strong lexical overlap for exact phrase-style questions."""

        clean_query = " ".join(str(query).lower().split())
        terms = [term for term in clean_query.replace('"', ' ').replace("'", ' ').split() if len(term) >= 4]
        if not terms or self.count() == 0:
            return []

        try:
            result = self.collection.get(include=["documents", "metadatas"])
        except Exception as exc:
            raise RuntimeError(f"Could not run keyword search in ChromaDB: {exc}") from exc

        matches: list[dict[str, Any]] = []
        for chunk_id, document, metadata in zip(
            result.get("ids", []),
            result.get("documents", []),
            result.get("metadatas", []),
        ):
            document_text = document or ""
            normalized_document = " ".join(document_text.lower().split())
            if not normalized_document:
                continue

            exact_bonus = 2.0 if clean_query and clean_query in normalized_document else 0.0
            term_hits = sum(1 for term in terms if term in normalized_document)
            if exact_bonus == 0.0 and term_hits < max(2, min(5, len(terms) // 3)):
                continue

            lexical_score = min(1.0, (term_hits / max(1, len(terms))) + exact_bonus)
            matches.append(
                {
                    "chunk_id": chunk_id,
                    "text": document_text,
                    "metadata": metadata or {},
                    "distance": 1.0 - lexical_score,
                    "similarity_score": lexical_score,
                    "retrieval_method": "keyword",
                }
            )

        matches.sort(key=lambda item: item.get("similarity_score", 0.0), reverse=True)
        return matches[:limit]

    def _get_existing_ids(self, ids: list[str]) -> set[str]:
        """Return chunk IDs that already exist in ChromaDB."""

        if not ids:
            return set()

        try:
            result = self.collection.get(ids=ids)
        except Exception as exc:
            raise RuntimeError(f"Could not check existing chunk IDs: {exc}") from exc

        return set(result.get("ids", []))

    def _metadata_for_chroma(self, chunk: dict[str, Any]) -> dict[str, Any]:
        """Convert chunk metadata into simple values ChromaDB can store."""

        metadata: dict[str, Any] = {}

        for key, value in chunk.items():
            if key == "text":
                continue

            if value is None:
                metadata[key] = ""
            elif isinstance(value, (str, int, float, bool)):
                metadata[key] = value
            else:
                metadata[key] = str(value)

        return metadata
