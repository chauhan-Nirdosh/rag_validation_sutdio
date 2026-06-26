"""OpenAI LLM client helpers.

This module is responsible only for answer generation. Document processing,
embeddings, ChromaDB indexing, and retrieval stay in their own modules.
"""

from __future__ import annotations

import time
import os
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs) -> bool:
        """Fallback when python-dotenv is not installed yet."""

        return False
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

from config import (
    APP_NAME,
    LLM_MODEL,
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_TIMEOUT_SECONDS,
    OPENROUTER_API_KEY,
    OPENROUTER_APP_TITLE,
    OPENROUTER_BASE_URL,
    OPENROUTER_HTTP_REFERER,
)
from modules.prompt_builder import NOT_FOUND_ANSWER, PromptBuilder


class LLMClientError(Exception):
    """Base error for friendly LLM messages in the Streamlit UI."""


class MissingAPIKeyError(LLMClientError):
    """Raised when no provider API key is configured."""


class InvalidAPIKeyError(LLMClientError):
    """Raised when the provider rejects the configured API key."""


class LLMRateLimitError(LLMClientError):
    """Raised when OpenAI rate limits the request."""


class LLMTimeoutError(LLMClientError):
    """Raised when OpenAI does not respond within the configured timeout."""


class LLMAPIError(LLMClientError):
    """Raised for other OpenAI API failures."""


class LLMClient:
    """Generate grounded answers with the OpenAI-compatible SDK."""

    def __init__(
        self,
        model: str = LLM_MODEL,
        api_key: str | None = None,
        timeout_seconds: int = OPENAI_TIMEOUT_SECONDS,
        provider: str = LLM_PROVIDER,
    ) -> None:
        """Create a provider client using environment-provided settings."""

        # Load .env here too so this module works in small scripts and tests,
        # not only when imported through config.py by Streamlit.
        project_dir = Path(__file__).resolve().parents[1]
        load_dotenv(project_dir / ".env", override=True)

        self.provider = (os.getenv("LLM_PROVIDER") or provider or "openrouter").strip().lower()
        self.model = os.getenv("LLM_MODEL") or os.getenv("OPENROUTER_MODEL" if self.provider == "openrouter" else "OPENAI_MODEL") or model
        self.api_key = api_key or self._api_key_from_environment()
        self.timeout_seconds = timeout_seconds
        self.client = None
        self.prompt_builder = PromptBuilder()

    def _api_key_from_environment(self) -> str:
        """Return the active provider API key."""

        if self.provider == "openrouter":
            return os.getenv("OPENROUTER_API_KEY", "") or OPENROUTER_API_KEY
        return os.getenv("OPENAI_API_KEY", "") or OPENAI_API_KEY

    def _client(self) -> OpenAI:
        """Create the OpenAI client only when an API call is needed."""

        placeholders = {"", "your_openai_api_key_here", "your_openrouter_api_key_here"}
        if not self.api_key or self.api_key.strip() in placeholders:
            key_name = "OPENROUTER_API_KEY" if self.provider == "openrouter" else "OPENAI_API_KEY"
            raise MissingAPIKeyError(
                f"Missing {self.provider.title()} API key. Add {key_name} to .env or set it as an environment variable."
            )

        if self.client is None:
            kwargs: dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout_seconds}
            if self.provider == "openrouter":
                kwargs["base_url"] = os.getenv("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL)
                kwargs["default_headers"] = {
                    "HTTP-Referer": os.getenv("OPENROUTER_HTTP_REFERER", OPENROUTER_HTTP_REFERER),
                    "X-OpenRouter-Title": os.getenv("OPENROUTER_APP_TITLE", OPENROUTER_APP_TITLE or APP_NAME),
                }
            self.client = OpenAI(**kwargs)

        return self.client

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        custom_instruction: str,
    ) -> dict[str, Any]:
        """Generate an answer using only retrieved document chunks.

        Args:
            question: User's question from the Streamlit chat input.
            retrieved_chunks: Chunks returned by ChromaDB retrieval.
            custom_instruction: User-provided behavior instructions from the UI.

        Returns:
            A dictionary with answer text, model name, token usage, latency, and citations.
        """

        clean_question = question.strip()
        if not clean_question:
            return self._empty_response(NOT_FOUND_ANSWER, 0.0)

        if not retrieved_chunks:
            return self._empty_response(NOT_FOUND_ANSWER, 0.0)

        context_text = self._format_context(retrieved_chunks)
        if not context_text:
            return self._empty_response(NOT_FOUND_ANSWER, 0.0)

        messages = self.prompt_builder.build_messages(
            question=clean_question,
            retrieved_chunks=retrieved_chunks,
            custom_instruction=custom_instruction,
        )
        final_prompt = self.prompt_builder.build_debug_prompt(
            question=clean_question,
            retrieved_chunks=retrieved_chunks,
            custom_instruction=custom_instruction,
        )

        start_time = time.perf_counter()

        try:
            response = self._client().chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
            )
        except AuthenticationError as exc:
            key_name = "OPENROUTER_API_KEY" if self.provider == "openrouter" else "OPENAI_API_KEY"
            raise InvalidAPIKeyError(f"{self.provider.title()} rejected the API key. Check {key_name} in your .env file.") from exc
        except RateLimitError as exc:
            raise LLMRateLimitError(f"{self.provider.title()} rate limit reached. Please wait and try again.") from exc
        except APITimeoutError as exc:
            raise LLMTimeoutError(f"{self.provider.title()} request timed out. Please try again.") from exc
        except APIConnectionError as exc:
            raise LLMAPIError(f"Could not connect to {self.provider.title()}: {exc}") from exc
        except APIError as exc:
            raise LLMAPIError(f"{self.provider.title()} API error: {exc}") from exc
        except OpenAIError as exc:
            raise LLMAPIError(f"{self.provider.title()} request failed: {exc}") from exc

        latency = time.perf_counter() - start_time
        answer = response.choices[0].message.content if response.choices else ""
        answer = (answer or "").strip() or NOT_FOUND_ANSWER

        return {
            "answer": answer,
            "model": response.model or self.model,
            "token_usage": self._token_usage(response),
            "latency": latency,
            "citations": self._build_citations(retrieved_chunks),
            "final_prompt": final_prompt,
        }

    def _format_context(self, retrieved_chunks: list[dict[str, Any]]) -> str:
        """Format retrieved chunks as numbered context for the model."""

        formatted_chunks: list[str] = []

        for index, chunk in enumerate(retrieved_chunks, start=1):
            metadata = chunk.get("metadata", {})
            source = self._source_label(metadata)
            text = str(chunk.get("text", "")).strip()
            if not text:
                continue

            formatted_chunks.append(f"[{index}] Source: {source}\n{text}")

        return "\n\n".join(formatted_chunks)

    def _source_label(self, metadata: dict[str, Any]) -> str:
        """Build a compact source label for citations."""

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

    def _build_citations(self, retrieved_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Create UI-friendly citation records from retrieved chunks."""

        citations: list[dict[str, Any]] = []

        for index, chunk in enumerate(retrieved_chunks, start=1):
            metadata = chunk.get("metadata", {})
            citations.append(
                {
                    "citation_id": index,
                    "source": self._source_label(metadata),
                    "similarity_score": chunk.get("similarity_score"),
                    "chunk_id": chunk.get("chunk_id"),
                }
            )

        return citations

    def _token_usage(self, response) -> dict[str, int] | None:
        """Extract token usage when the API response includes it."""

        usage = getattr(response, "usage", None)
        if usage is None:
            return None

        if hasattr(usage, "model_dump"):
            return usage.model_dump()

        return {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0),
            "completion_tokens": getattr(usage, "completion_tokens", 0),
            "total_tokens": getattr(usage, "total_tokens", 0),
        }

    def _empty_response(self, answer: str, latency: float) -> dict[str, Any]:
        """Return a normal response shape when no API call is needed."""

        return {
            "answer": answer,
            "model": self.model,
            "token_usage": None,
            "latency": latency,
            "citations": [],
            "final_prompt": "",
        }
