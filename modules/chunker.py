"""Text chunking helpers for future RAG indexing.

The document loader returns extracted blocks such as PDF pages, spreadsheet
rows, slides, or OCR results. This module turns those blocks into smaller
overlapping chunks that are easier for a future embedding model to search.
"""

from typing import Any


class TextChunker:
    """Split extracted document blocks into metadata-rich text chunks."""

    def __init__(self, chunk_size: int = 900, chunk_overlap: int = 150) -> None:
        """Create a chunker with configurable chunk size and overlap.

        Args:
            chunk_size: Maximum number of characters in each chunk.
            chunk_overlap: Number of characters repeated from the previous chunk.
        """

        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_blocks(self, document_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Split extracted document blocks into chunks.

        Args:
            document_blocks: List of dictionaries returned by DocumentLoader.

        Returns:
            A list of chunk dictionaries. Each chunk preserves the source block
            metadata and adds chunk-specific metadata.
        """

        chunks: list[dict[str, Any]] = []

        for block_index, block in enumerate(document_blocks):
            text = str(block.get("text", "")).strip()
            if not text:
                continue

            source_metadata = {key: value for key, value in block.items() if key != "text"}
            text_chunks = self._split_text(text)

            for chunk_index, chunk_text in enumerate(text_chunks):
                chunk = dict(source_metadata)
                chunk["chunk_id"] = self._build_chunk_id(source_metadata, block_index, chunk_index)
                chunk["chunk_index"] = chunk_index
                chunk["character_count"] = len(chunk_text)
                chunk["text"] = chunk_text
                chunks.append(chunk)

        return chunks

    def split(self, text: str) -> list[str]:
        """Split plain text into chunks.

        This method is useful for simple tests. The app uses split_blocks so it
        can preserve document metadata.
        """

        return self._split_text(text)

    def _split_text(self, text: str) -> list[str]:
        """Split text with overlap while avoiding empty chunks."""

        normalized_text = " ".join(text.split())
        if not normalized_text:
            return []

        chunks: list[str] = []
        start = 0

        while start < len(normalized_text):
            end = min(start + self.chunk_size, len(normalized_text))

            # Prefer ending at a natural boundary when possible. This keeps
            # chunks readable without making the algorithm hard for beginners.
            if end < len(normalized_text):
                boundary = self._find_split_boundary(normalized_text, start, end)
                if boundary > start:
                    end = boundary

            chunk_text = normalized_text[start:end].strip()
            if chunk_text:
                chunks.append(chunk_text)

            if end >= len(normalized_text):
                break

            next_start = max(0, end - self.chunk_overlap)
            if next_start <= start:
                next_start = end
            start = next_start

        return chunks

    def _find_split_boundary(self, text: str, start: int, end: int) -> int:
        """Find a readable split point near the end of a chunk."""

        minimum_boundary = start + max(1, int(self.chunk_size * 0.5))
        search_text = text[minimum_boundary:end]

        for separator in [". ", "? ", "! ", "\n", "; ", ", ", " "]:
            position = search_text.rfind(separator)
            if position != -1:
                return minimum_boundary + position + len(separator)

        return end

    def _build_chunk_id(self, metadata: dict[str, Any], block_index: int, chunk_index: int) -> str:
        """Create a stable, readable chunk identifier."""

        file_name = str(metadata.get("file_name", "unknown_file")).replace(" ", "_")
        location_parts = [file_name, f"block_{block_index}", f"chunk_{chunk_index}"]

        for key in ["page_number", "slide_number", "sheet_name", "row_number", "image_name"]:
            if key in metadata:
                safe_value = str(metadata[key]).replace(" ", "_")
                location_parts.insert(1, f"{key}_{safe_value}")

        return "__".join(location_parts)
