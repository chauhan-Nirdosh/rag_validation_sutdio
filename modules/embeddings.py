"""Embedding helpers for local vector search.

Embeddings are number lists that represent the meaning of text. Similar pieces
of text get similar vectors, which lets a vector database find useful context
for a future chatbot answer.
"""


class EmbeddingClient:
    """Create embeddings with a local Sentence Transformers model."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        """Load the embedding model.

        The first run may download the model from Hugging Face. After that, the
        model is cached locally by sentence-transformers.
        """

        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        """Lazy-load the model only when indexing is requested."""

        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Run: pip install sentence-transformers"
                ) from exc

            try:
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load embedding model '{self.model_name}'. "
                    "Check your internet connection for the first model download, then try again. "
                    f"Original error: {exc}"
                ) from exc

        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Convert text chunks into vectors.

        Args:
            texts: Plain text strings from chunk dictionaries.

        Returns:
            A list of embedding vectors, one vector per input text.
        """

        clean_texts = [text.strip() for text in texts if text and text.strip()]
        if not clean_texts:
            return []

        try:
            embeddings = self.model.encode(
                clean_texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Could not generate embeddings: {exc}") from exc

        return embeddings.tolist()
