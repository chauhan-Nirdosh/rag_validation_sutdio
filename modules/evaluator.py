"""Local credibility metrics for RAG answers.

These metrics are intentionally lightweight and free to run. They use local
embeddings, keyword overlap, citation checks, and sentence-level support checks.
No OpenAI or paid evaluation API is called here.
"""

from __future__ import annotations

import re
from typing import Any

from modules.embeddings import EmbeddingClient


class Evaluator:
    """Calculate local credibility metrics for each chatbot answer."""

    STOP_WORDS = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
    }

    def __init__(self, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        """Create an evaluator that uses the same local embedding family."""

        self.embedding_client = EmbeddingClient(model_name=embedding_model_name)

    def evaluate(
        self,
        question: str,
        answer: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Calculate all credibility metrics for one answer."""

        chunk_texts = [str(chunk.get("text", "")).strip() for chunk in retrieved_chunks if chunk.get("text")]
        answer_text = answer.strip()

        if not answer_text or not chunk_texts:
            return self._empty_metrics()

        retrieval_score = self._retrieval_score(retrieved_chunks)
        citation_coverage = self._citation_coverage(answer_text, len(chunk_texts))
        context_relevance = self._context_relevance(question, chunk_texts)
        support_details = self._answer_support(answer_text, retrieved_chunks)
        answer_support_score = support_details["score"]

        final_confidence = self._final_confidence(
            retrieval_score=retrieval_score,
            citation_coverage=citation_coverage,
            context_relevance=context_relevance,
            answer_support_score=answer_support_score,
        )
        hallucination_risk = self._hallucination_risk(
            final_confidence=final_confidence,
            unsupported_sentence_count=len(support_details["unsupported_sentences"]),
            citation_coverage=citation_coverage,
        )

        return {
            "retrieval_score": retrieval_score,
            "citation_coverage": citation_coverage,
            "context_relevance": context_relevance,
            "answer_support_score": answer_support_score,
            "hallucination_risk": hallucination_risk,
            "final_confidence_score": final_confidence,
            "unsupported_sentences": support_details["unsupported_sentences"],
            "sentence_verification": support_details["sentence_verification"],
            "used_chunk_ids": support_details["used_chunk_ids"],
            "explanations": {
                "retrieval_score": "Average similarity score of retrieved chunks.",
                "citation_coverage": "Checks whether the answer cites retrieved chunks using markers like [1].",
                "context_relevance": "Local semantic and keyword similarity between the question and retrieved chunks.",
                "answer_support_score": "Local sentence-by-sentence support of the answer against retrieved chunks.",
                "hallucination_risk": "Risk label based on confidence, citations, and unsupported answer sentences.",
                "final_confidence_score": "Weighted blend of retrieval, citation, relevance, and support scores.",
            },
        }

    def _retrieval_score(self, retrieved_chunks: list[dict[str, Any]]) -> float:
        """Average ChromaDB similarity score from retrieved chunks."""

        scores = [
            float(chunk.get("similarity_score", 0.0))
            for chunk in retrieved_chunks
            if isinstance(chunk.get("similarity_score"), (int, float))
        ]
        if not scores:
            return 0.0

        return self._clamp(sum(scores) / len(scores))

    def _citation_coverage(self, answer: str, retrieved_count: int) -> float:
        """Score citation presence and whether cited chunk numbers are valid."""

        cited_numbers = [int(value) for value in re.findall(r"\[(\d+)\]", answer)]
        if not cited_numbers or retrieved_count <= 0:
            return 0.0

        valid_citations = [number for number in cited_numbers if 1 <= number <= retrieved_count]
        if not valid_citations:
            return 0.0

        return self._clamp(len(set(valid_citations)) / min(retrieved_count, 3))

    def _context_relevance(self, question: str, chunk_texts: list[str]) -> float:
        """Blend semantic similarity and keyword overlap for question-context relevance."""

        if not question.strip() or not chunk_texts:
            return 0.0

        combined_context = " ".join(chunk_texts)
        semantic_score = self._semantic_similarity(question, combined_context)
        keyword_score = self._keyword_overlap(question, combined_context)
        return self._clamp((semantic_score * 0.75) + (keyword_score * 0.25))

    def _answer_support(self, answer: str, retrieved_chunks: list[dict[str, Any]]) -> dict[str, Any]:
        """Check whether each answer sentence is supported by retrieved chunks."""

        sentences = self._split_sentences(answer)
        if not sentences:
            return {
                "score": 0.0,
                "unsupported_sentences": [],
                "sentence_verification": [],
                "used_chunk_ids": [],
            }

        chunk_texts = [str(chunk.get("text", "")).strip() for chunk in retrieved_chunks if chunk.get("text")]
        support_scores: list[float] = []
        unsupported_sentences: list[str] = []
        sentence_verification: list[dict[str, Any]] = []
        used_chunk_ids: set[str] = set()

        for sentence in sentences:
            best_chunk = None
            best_score = 0.0
            best_semantic = 0.0
            best_keyword = 0.0

            for chunk in retrieved_chunks:
                chunk_text = str(chunk.get("text", "")).strip()
                if not chunk_text:
                    continue

                semantic_score = self._semantic_similarity(sentence, chunk_text)
                keyword_score = self._keyword_overlap(sentence, chunk_text)
                support_score = self._clamp((semantic_score * 0.8) + (keyword_score * 0.2))
                if support_score > best_score:
                    best_score = support_score
                    best_semantic = semantic_score
                    best_keyword = keyword_score
                    best_chunk = chunk

            support_score = best_score
            support_score = self._clamp((best_semantic * 0.8) + (best_keyword * 0.2))
            support_scores.append(support_score)

            if support_score >= 0.65:
                status = "Supported"
            elif support_score >= 0.45:
                status = "Weakly Supported"
            else:
                status = "Unsupported"
                unsupported_sentences.append(sentence)

            chunk_id = best_chunk.get("chunk_id") if best_chunk else None
            if chunk_id and status != "Unsupported":
                used_chunk_ids.add(str(chunk_id))

            sentence_verification.append(
                {
                    "sentence": sentence,
                    "status": status,
                    "support_score": support_score,
                    "best_chunk_id": chunk_id,
                    "best_source": self._source_label(best_chunk.get("metadata", {}) if best_chunk else {}),
                }
            )

        return {
            "score": self._clamp(sum(support_scores) / len(support_scores)),
            "unsupported_sentences": unsupported_sentences,
            "sentence_verification": sentence_verification,
            "used_chunk_ids": sorted(used_chunk_ids),
        }

    def _semantic_similarity(self, first_text: str, second_text: str) -> float:
        """Calculate cosine similarity with local sentence-transformers embeddings."""

        embeddings = self.embedding_client.embed_texts([first_text, second_text])
        if len(embeddings) != 2:
            return 0.0

        first_embedding, second_embedding = embeddings
        dot_product = sum(a * b for a, b in zip(first_embedding, second_embedding))
        first_norm = sum(a * a for a in first_embedding) ** 0.5
        second_norm = sum(b * b for b in second_embedding) ** 0.5

        if first_norm == 0 or second_norm == 0:
            return 0.0

        # Negative cosine means the texts are not semantically aligned, so we
        # treat it as zero support instead of giving it partial credit.
        cosine = dot_product / (first_norm * second_norm)
        return self._clamp(cosine)

    def _keyword_overlap(self, first_text: str, second_text: str) -> float:
        """Calculate simple keyword overlap after removing common stop words."""

        first_keywords = self._keywords(first_text)
        second_keywords = self._keywords(second_text)

        if not first_keywords or not second_keywords:
            return 0.0

        return len(first_keywords & second_keywords) / len(first_keywords)

    def _keywords(self, text: str) -> set[str]:
        """Extract basic keywords from text."""

        words = re.findall(r"[a-zA-Z0-9]+", text.lower())
        return {word for word in words if len(word) > 2 and word not in self.STOP_WORDS}

    def _split_sentences(self, answer: str) -> list[str]:
        """Split answer text into sentences without adding heavy dependencies."""

        answer_without_citations = re.sub(r"\[\d+\]", "", answer)
        cleaned_answer = re.sub(r"\s+", " ", answer_without_citations).strip()
        if not cleaned_answer:
            return []

        sentences = re.split(r"(?<=[.!?])\s+", cleaned_answer)
        return [sentence.strip() for sentence in sentences if sentence.strip()]

    def _final_confidence(
        self,
        retrieval_score: float,
        citation_coverage: float,
        context_relevance: float,
        answer_support_score: float,
    ) -> float:
        """Weighted confidence score from all local metrics."""

        return self._clamp(
            (retrieval_score * 0.20)
            + (citation_coverage * 0.20)
            + (context_relevance * 0.25)
            + (answer_support_score * 0.35)
        )

    def _hallucination_risk(
        self,
        final_confidence: float,
        unsupported_sentence_count: int,
        citation_coverage: float,
    ) -> str:
        """Turn local evidence signals into a simple Low/Medium/High label."""

        if unsupported_sentence_count >= 2:
            return "High"
        if unsupported_sentence_count == 1 and final_confidence < 0.70:
            return "High"
        if final_confidence >= 0.75 and unsupported_sentence_count == 0 and citation_coverage > 0:
            return "Low"
        if final_confidence >= 0.50 and unsupported_sentence_count <= 1:
            return "Medium"
        return "High"

    def _empty_metrics(self) -> dict[str, Any]:
        """Return a safe metric payload when answer or context is missing."""

        return {
            "retrieval_score": 0.0,
            "citation_coverage": 0.0,
            "context_relevance": 0.0,
            "answer_support_score": 0.0,
            "hallucination_risk": "High",
            "final_confidence_score": 0.0,
            "unsupported_sentences": [],
            "sentence_verification": [],
            "used_chunk_ids": [],
            "explanations": {
                "retrieval_score": "No retrieved chunks were available.",
                "citation_coverage": "No answer citations were found.",
                "context_relevance": "No context was available to compare with the question.",
                "answer_support_score": "No answer/context pair was available for support checking.",
                "hallucination_risk": "Risk is high when there is no supporting context.",
                "final_confidence_score": "Confidence is zero without answer support.",
            },
        }

    def _clamp(self, value: float) -> float:
        """Keep scores within the 0 to 1 range."""

        return max(0.0, min(1.0, value))

    def _source_label(self, metadata: dict[str, Any]) -> str:
        """Format sources according to the original document type."""

        file_type = str(metadata.get("file_type", "")).lower()
        file_name = str(metadata.get("file_name", "Unknown source"))

        if file_type == "pdf":
            return f"{file_name}, page {metadata.get('page_number', 'N/A')}"
        if file_type == "pptx":
            return f"{file_name}, slide {metadata.get('slide_number', 'N/A')}"
        if file_type == "xlsx":
            return (
                f"{file_name}, sheet {metadata.get('sheet_name', 'N/A')}, "
                f"row {metadata.get('row_number', 'N/A')}"
            )
        if file_type in {"png", "jpg", "jpeg"}:
            return str(metadata.get("image_name", file_name))
        if file_type == "docx":
            block = metadata.get("chunk_index", metadata.get("chunk_id", "N/A"))
            return f"{file_name}, block/section {block}"

        return file_name
