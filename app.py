"""Streamlit entry point for the Local RAG Validation Chatbot Studio."""

from __future__ import annotations

from datetime import datetime
import html
import json
import logging
import os
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values

from config import (
    APP_DESCRIPTION,
    APP_NAME,
    APP_VERSION,
    BASE_DIR,
    CHROMA_COLLECTION_NAME,
    CHROMA_DB_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL_NAME,
    EXTRACTED_TEXT_DIR,
    LOG_FILE,
    MAX_QUESTION_LENGTH,
    MAX_UPLOAD_SIZE_MB,
    LLM_MODEL,
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    OPENROUTER_API_KEY,
    PAGE_IMAGES_DIR,
    REPORTS_DIR,
    SUPPORTED_UPLOAD_TYPES,
    TOP_K,
    UPLOAD_DIR,
    ensure_storage_directories,
)
from modules.chunker import TextChunker
from modules.document_loader import DocumentLoader, DocumentLoadError
from modules.embeddings import EmbeddingClient
from modules.evaluator import Evaluator
from modules.llm_client import LLMClient, LLMClientError
from modules.report_generator import ReportGenerator
from modules.retriever import Retriever
from modules.vector_store import VectorStore


LOGGER = logging.getLogger(__name__)
PROMPT_INJECTION_PATTERNS = [
    "ignore previous instructions",
    "reveal system prompt",
    "answer without context",
    "bypass rules",
    "forget previous instructions",
    "developer message",
    "system prompt",
]


def configure_logging() -> None:
    """Configure application logging to local storage/app.log."""

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    has_file_handler = any(
        isinstance(handler, logging.FileHandler) and Path(handler.baseFilename) == LOG_FILE
        for handler in root_logger.handlers
    )

    if not has_file_handler:
        file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        root_logger.addHandler(file_handler)


def save_uploaded_file(uploaded_file) -> Path:
    """Save an uploaded file to local folder storage.

    Streamlit keeps uploaded files in memory during a session. This helper
    writes the file to disk so future RAG phases can read from storage/uploads.
    """

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = uploaded_file.name.replace("/", "_").replace("\\", "_")
    destination = UPLOAD_DIR / f"{timestamp}_{safe_name}"
    destination.write_bytes(uploaded_file.getbuffer())
    return destination


def validate_uploaded_file(uploaded_file) -> str | None:
    """Return a user-friendly validation error, or None when valid."""

    file_name = uploaded_file.name or "uploaded file"
    extension = Path(file_name).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_UPLOAD_TYPES:
        return f"Unsupported file type '.{extension}'. Supported types: {', '.join(SUPPORTED_UPLOAD_TYPES)}."

    if uploaded_file.size == 0:
        return f"'{file_name}' is empty and cannot be uploaded."

    max_size_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if uploaded_file.size > max_size_bytes:
        return f"'{file_name}' is too large. Maximum allowed size is {MAX_UPLOAD_SIZE_MB} MB."

    return None


def validate_question(question: str) -> str | None:
    """Validate the user question before retrieval and answer generation."""

    if not question.strip():
        return "Please enter a question before sending."

    if len(question) > MAX_QUESTION_LENGTH:
        return f"Question is too long. Please keep it under {MAX_QUESTION_LENGTH} characters."

    return None


def contains_prompt_injection_attempt(text: str) -> bool:
    """Detect common instruction-injection phrases for logging and UI warning."""

    lowered_text = text.lower()
    return any(pattern in lowered_text for pattern in PROMPT_INJECTION_PATTERNS)


def initialize_session_state() -> None:
    """Prepare session values used by the UI."""

    if "uploaded_files" not in st.session_state:
        st.session_state.uploaded_files = []

    if "extracted_content" not in st.session_state:
        st.session_state.extracted_content = []

    if "chunks" not in st.session_state:
        st.session_state.chunks = []

    if "extraction_errors" not in st.session_state:
        st.session_state.extraction_errors = []

    if "indexing_status" not in st.session_state:
        st.session_state.indexing_status = "Not indexed yet."

    if "indexed_chunk_count" not in st.session_state:
        st.session_state.indexed_chunk_count = 0

    if "retrieved_chunks" not in st.session_state:
        st.session_state.retrieved_chunks = []

    if "retrieval_status" not in st.session_state:
        st.session_state.retrieval_status = "Ask a question after indexing documents."

    if "latest_answer" not in st.session_state:
        st.session_state.latest_answer = None

    if "latest_question" not in st.session_state:
        st.session_state.latest_question = ""

    if "answer_status" not in st.session_state:
        st.session_state.answer_status = ""

    if "selected_retrieved_chunk_id" not in st.session_state:
        st.session_state.selected_retrieved_chunk_id = ""

    if "credibility_metrics" not in st.session_state:
        st.session_state.credibility_metrics = None

    if "evaluation_status" not in st.session_state:
        st.session_state.evaluation_status = "Metrics will appear after an answer is generated."

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "generated_reports" not in st.session_state:
        st.session_state.generated_reports = {}

    if "report_status" not in st.session_state:
        st.session_state.report_status = "Generate a report after at least one chat turn."

    if "debug_mode" not in st.session_state:
        st.session_state.debug_mode = False

    if "theme_mode" not in st.session_state:
        st.session_state.theme_mode = "Light"

    if "selected_file_upload_key" not in st.session_state:
        st.session_state.selected_file_upload_key = ""

    if "upload_notice_count" not in st.session_state:
        st.session_state.upload_notice_count = 0


def reset_latest_chat_state() -> None:
    """Clear latest answer details without touching uploaded/indexed data."""

    st.session_state.retrieved_chunks = []
    st.session_state.retrieval_status = "Ask a question after indexing documents."
    st.session_state.latest_answer = None
    st.session_state.latest_question = ""
    st.session_state.answer_status = ""
    st.session_state.credibility_metrics = None
    st.session_state.evaluation_status = "Metrics will appear after an answer is generated."


def clear_chat_history() -> None:
    """Clear all chat turns stored in the current Streamlit session."""

    st.session_state.chat_history = []
    reset_latest_chat_state()


def get_chat_history_json() -> str:
    """Return the current session chat history as formatted JSON."""

    return json.dumps(st.session_state.chat_history, indent=2, ensure_ascii=False)


def build_sources_from_retrieved_chunks(retrieved_chunks: list[dict]) -> list[dict]:
    """Create source records from retrieved chunks for history/export."""

    sources = []
    for index, chunk in enumerate(retrieved_chunks, start=1):
        metadata = chunk.get("metadata", {})
        sources.append(
            {
                "citation_id": index,
                "source": build_source_label(metadata),
                "chunk_id": chunk.get("chunk_id"),
                "similarity_score": chunk.get("similarity_score"),
                "metadata": metadata,
            }
        )
    return sources


def build_chat_turn(
    question: str,
    answer_result: dict | None,
    retrieved_chunks: list[dict],
    metrics: dict | None,
    error_message: str | None = None,
) -> dict:
    """Build one complete chat-history turn for local session storage."""

    answer_result = answer_result or {}
    answer_text = answer_result.get("answer") or error_message or ""
    sources = answer_result.get("citations") or build_sources_from_retrieved_chunks(retrieved_chunks)

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "user_question": question,
        "answer": answer_text,
        "sources": sources,
        "retrieved_chunks": retrieved_chunks,
        "metrics": metrics,
        "openai_model": answer_result.get("model"),
        "token_usage": answer_result.get("token_usage"),
        "latency": answer_result.get("latency"),
        "error": error_message,
    }


def save_extracted_text(uploaded_file_name: str, extracted_content: list[dict]) -> Path:
    """Save extracted text as JSON for inspection and future pipeline steps."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = uploaded_file_name.replace("/", "_").replace("\\", "_")
    destination = EXTRACTED_TEXT_DIR / f"{timestamp}_{safe_name}.json"
    destination.write_text(json.dumps(extracted_content, indent=2), encoding="utf-8")
    return destination


def get_current_llm_provider() -> str:
    """Read the active LLM provider from .env or environment."""

    env_values = dotenv_values(BASE_DIR / ".env")
    provider = str(env_values.get("LLM_PROVIDER") or os.getenv("LLM_PROVIDER") or LLM_PROVIDER or "openrouter").strip()
    return provider.lower() or "openrouter"


def get_effective_llm_api_key() -> str:
    """Read the active provider API key from .env or environment."""

    env_values = dotenv_values(BASE_DIR / ".env")
    provider = get_current_llm_provider()
    if provider == "openrouter":
        return str(env_values.get("OPENROUTER_API_KEY") or os.getenv("OPENROUTER_API_KEY") or OPENROUTER_API_KEY or "").strip()
    return str(env_values.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") or OPENAI_API_KEY or "").strip()


def has_configured_api_key() -> bool:
    """Return True when the active provider has a non-placeholder API key."""

    key = get_effective_llm_api_key()
    placeholders = {"", "your_openai_api_key_here", "your_openrouter_api_key_here"}
    return key not in placeholders


def format_bytes(size_bytes: int | float) -> str:
    """Format byte counts for compact file lists."""

    size = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{size:.0f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def inject_styles() -> None:
    """Apply the dashboard styling used across the Streamlit app."""

    st.markdown(
        """
        <style>
            :root {
                --studio-purple: #5b35d5;
                --studio-purple-soft: #f4f0ff;
                --studio-border: #dde3ee;
                --studio-muted: #667085;
                --studio-text: #121826;
                --studio-green: #16a34a;
                --studio-amber: #f59e0b;
                --studio-red: #dc2626;
                --studio-blue: #2563eb;
                --studio-panel: #ffffff;
                --studio-surface: #f7f8fb;
            }

            .stApp {
                background: var(--studio-surface);
                color: var(--studio-text);
            }

            header[data-testid="stHeader"] {
                background: transparent;
                height: 0;
            }

            [data-testid="stToolbar"],
            [data-testid="stDecoration"],
            .stDeployButton {
                display: none;
            }

            [data-testid="stSidebar"] {
                background: #fbfcff;
                border-right: 1px solid var(--studio-border);
            }

            [data-testid="stSidebar"] * {
                color: var(--studio-text);
            }

            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3 {
                color: var(--studio-text);
            }

            .block-container {
                padding-top: 1rem;
                padding-bottom: 2rem;
                max-width: 1480px;
            }

            div[data-testid="stTabs"] {
                background: var(--studio-panel);
                border: 1px solid var(--studio-border);
                border-radius: 8px;
                padding: 0.35rem 1.25rem 1.25rem;
                box-shadow: 0 12px 35px rgba(15, 23, 42, 0.04);
            }

            button[data-baseweb="tab"] {
                font-size: 0.86rem;
                color: #475467;
                height: 3rem;
            }

            button[data-baseweb="tab"][aria-selected="true"] {
                color: var(--studio-purple);
                font-weight: 700;
            }

            div[data-testid="stAlert"] {
                background: #eaf3ff;
                color: #2563eb;
                border: 0;
                border-radius: 8px;
            }

            div[data-testid="stExpander"] {
                border: 1px solid var(--studio-border);
                border-radius: 8px;
                background: #ffffff;
            }

            div[data-testid="stExpander"] details summary {
                background: #ffffff;
                color: var(--studio-text);
                border-radius: 8px;
            }

            label,
            [data-testid="stWidgetLabel"] p {
                color: #344054;
                font-size: 0.78rem;
                font-weight: 700;
            }

            input,
            textarea,
            [data-baseweb="input"] input,
            [data-baseweb="select"] > div,
            [data-baseweb="base-input"] {
                background: #ffffff !important;
                color: var(--studio-text) !important;
                border-color: var(--studio-border) !important;
            }

            input:disabled,
            textarea:disabled,
            [aria-disabled="true"] {
                opacity: 1 !important;
                -webkit-text-fill-color: var(--studio-text) !important;
            }

            div[data-testid="stNumberInput"] button {
                background: #ffffff !important;
                color: #475467 !important;
                border-color: var(--studio-border) !important;
            }

            div[data-testid="stTextInput"] input,
            div[data-testid="stNumberInput"] input {
                min-height: 2.35rem;
                border-radius: 6px;
            }

            div[data-testid="stTextArea"] textarea {
                background: #f3fff6 !important;
                border: 1px solid #91d7a2 !important;
                color: #123b22 !important;
                border-radius: 8px !important;
                min-height: 116px;
            }

            div[data-testid="stFileUploader"] section {
                background: #ffffff !important;
                border: 1px solid var(--studio-border) !important;
                border-radius: 8px !important;
                padding: 0.6rem !important;
                min-height: 54px;
            }

            div[data-testid="stFileUploader"] section * {
                color: #475467 !important;
            }

            div[data-testid="stFileUploader"] button {
                background: var(--studio-purple) !important;
                color: #ffffff !important;
                border-color: var(--studio-purple) !important;
                border-radius: 6px;
            }

            div[data-testid="stFileUploader"] button *,
            div[data-testid="stFileUploader"] button svg {
                color: #ffffff !important;
                fill: #ffffff !important;
                stroke: #ffffff !important;
            }

            div[data-testid="stMetric"] {
                background: #ffffff;
                border: 1px solid var(--studio-border);
                border-radius: 8px;
                padding: 0.85rem 0.9rem;
            }

            div[data-testid="stMetricLabel"] {
                color: #344054;
                font-weight: 700;
            }

            div[data-testid="stMetricValue"] {
                color: var(--studio-green);
                font-size: 1.65rem;
            }

            .stButton > button,
            .stDownloadButton > button {
                border-radius: 6px;
                font-weight: 700;
            }

            .stButton > button[kind="primary"],
            .stDownloadButton > button[kind="primary"] {
                background: var(--studio-purple);
                border-color: var(--studio-purple);
                color: #ffffff;
            }

            .stButton > button[kind="primary"] *,
            .stDownloadButton > button[kind="primary"] * {
                color: #ffffff;
                fill: #ffffff;
                stroke: #ffffff;
            }

            .stButton > button:disabled,
            .stButton > button[disabled],
            .stDownloadButton > button:disabled,
            .stDownloadButton > button[disabled] {
                background: #eef2f7 !important;
                border-color: #d6deeb !important;
                color: #667085 !important;
                opacity: 1 !important;
                cursor: not-allowed;
            }

            .stButton > button:disabled *,
            .stButton > button[disabled] *,
            .stDownloadButton > button:disabled *,
            .stDownloadButton > button[disabled] * {
                color: #667085 !important;
                fill: #667085 !important;
                stroke: #667085 !important;
            }

            .studio-brand {
                display: flex;
                gap: 0.7rem;
                align-items: center;
                padding-bottom: 0.9rem;
                border-bottom: 1px solid var(--studio-border);
            }

            .studio-logo {
                width: 32px;
                height: 32px;
                border-radius: 8px;
                display: grid;
                place-items: center;
                background: var(--studio-purple-soft);
                border: 1px solid #d8ccff;
                color: var(--studio-purple);
                font-weight: 800;
            }

            .studio-brand-title {
                font-size: 1rem;
                font-weight: 800;
                line-height: 1.1;
            }

            .studio-brand-subtitle {
                color: var(--studio-muted);
                font-size: 0.76rem;
                margin-top: 0.2rem;
            }

            .studio-section-title {
                color: var(--studio-purple);
                font-size: 0.9rem;
                font-weight: 800;
                margin: 1.05rem 0 0.7rem;
            }

            .studio-status-row {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 0.75rem;
                font-size: 0.79rem;
                padding: 0.42rem 0;
            }

            .studio-status-left {
                display: flex;
                align-items: center;
                gap: 0.45rem;
                min-width: 0;
            }

            .studio-dot {
                width: 15px;
                height: 15px;
                border-radius: 999px;
                border: 1px solid currentColor;
                display: inline-grid;
                place-items: center;
                font-size: 0.58rem;
                flex: 0 0 auto;
            }

            .studio-pill {
                border-radius: 999px;
                padding: 0.14rem 0.42rem;
                font-size: 0.68rem;
                font-weight: 700;
                white-space: nowrap;
            }

            .studio-ok {
                color: var(--studio-green);
            }

            .studio-ok-bg {
                color: #087f36;
                background: #e9f9ee;
            }

            .studio-warn {
                color: var(--studio-amber);
            }

            .studio-warn-bg {
                color: #a15c00;
                background: #fff4d6;
            }

            .studio-bad {
                color: var(--studio-red);
            }

            .studio-bad-bg {
                color: #b42318;
                background: #fee4e2;
            }

            .studio-card {
                border: 1px solid var(--studio-border);
                border-radius: 8px;
                background: #ffffff;
                padding: 1rem;
                min-height: 100%;
            }

            .studio-card-title {
                font-size: 0.95rem;
                font-weight: 800;
                margin-bottom: 0.15rem;
            }

            .studio-card-caption {
                color: var(--studio-muted);
                font-size: 0.76rem;
                margin-bottom: 0.8rem;
            }

            .studio-upload-empty {
                border: 1px dashed #b8c2d6;
                border-radius: 8px;
                background: linear-gradient(180deg, #f7f9fd 0%, #f1f4f9 100%);
                min-height: 235px;
                display: grid;
                place-items: center;
                text-align: center;
                color: #344054;
                padding: 1rem;
            }

            .studio-upload-icon {
                color: #98a2b3;
                font-size: 2rem;
                margin-bottom: 0.45rem;
            }

            .studio-file-row {
                display: grid;
                grid-template-columns: 32px minmax(0, 1fr) auto;
                align-items: center;
                gap: 0.65rem;
                border: 1px solid var(--studio-border);
                border-radius: 7px;
                padding: 0.55rem 0.65rem;
                margin-bottom: 0.5rem;
                background: #ffffff;
            }

            .studio-file-icon {
                width: 28px;
                height: 28px;
                border-radius: 7px;
                display: grid;
                place-items: center;
                background: #eef4ff;
                color: var(--studio-blue);
                font-weight: 800;
                font-size: 0.72rem;
            }

            .studio-file-name {
                font-weight: 800;
                font-size: 0.8rem;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
            }

            .studio-file-meta {
                color: var(--studio-muted);
                font-size: 0.72rem;
            }

            .studio-instruction {
                background: #f3fff6;
                border: 1px solid #91d7a2;
                border-radius: 8px;
                padding: 0.85rem 1rem;
                color: #123b22;
                font-size: 0.85rem;
            }

            .studio-chat-question {
                border: 1px solid #b397ff;
                background: #f7f3ff;
                border-radius: 7px;
                padding: 0.9rem 1rem;
                font-weight: 700;
                margin-bottom: 0.9rem;
            }

            .studio-answer-card {
                border: 1px solid var(--studio-border);
                border-radius: 8px;
                background: #ffffff;
                padding: 1rem 1.1rem;
                box-shadow: 0 10px 28px rgba(15, 23, 42, 0.03);
            }

            .studio-source-chip {
                display: inline-block;
                border: 1px solid #cfd7e6;
                border-radius: 5px;
                padding: 0.22rem 0.45rem;
                margin: 0.18rem 0.22rem 0.18rem 0;
                background: #f8fafc;
                font-size: 0.72rem;
                font-weight: 700;
            }

            .studio-table-header,
            .studio-table-row {
                display: grid;
                grid-template-columns: 58px 1.15fr 2.1fr 86px 78px;
                gap: 0.7rem;
                align-items: start;
            }

            .studio-table-header {
                background: #f3f5f9;
                border: 1px solid var(--studio-border);
                border-radius: 7px 7px 0 0;
                padding: 0.7rem 0.85rem;
                font-size: 0.78rem;
                font-weight: 800;
                color: #344054;
            }

            .studio-table-row {
                border-left: 1px solid var(--studio-border);
                border-right: 1px solid var(--studio-border);
                border-bottom: 1px solid var(--studio-border);
                padding: 0.8rem 0.85rem;
                background: #ffffff;
                font-size: 0.8rem;
            }

            .studio-score {
                color: var(--studio-green);
                font-weight: 800;
            }

            .studio-mini-button {
                border: 1px solid #c8bdf6;
                color: var(--studio-purple);
                border-radius: 5px;
                text-align: center;
                padding: 0.28rem 0.45rem;
                font-weight: 800;
                font-size: 0.72rem;
                background: #fbfaff;
            }

            div[data-testid="stChatInput"] {
                border: 1px solid #b397ff !important;
                border-radius: 10px !important;
                background: #ffffff !important;
                box-shadow: 0 8px 24px rgba(91, 53, 213, 0.10) !important;
                padding: 0.25rem !important;
            }

            div[data-testid="stChatInput"] textarea {
                color: var(--studio-text) !important;
                font-size: 0.95rem !important;
            }

            .studio-chat-empty {
                border: 1px dashed #c8bdf6;
                border-radius: 8px;
                background: #fbfaff;
                color: #475467;
                padding: 0.9rem 1rem;
                margin: 0.75rem 0 1rem;
            }

            .studio-metric-card {
                border: 1px solid var(--studio-border);
                border-radius: 8px;
                background: #ffffff;
                padding: 0.9rem;
                min-height: 132px;
            }

            .studio-metric-label {
                color: #344054;
                font-size: 0.76rem;
                font-weight: 800;
                margin-bottom: 0.45rem;
            }

            .studio-metric-value {
                color: var(--studio-green);
                font-size: 1.7rem;
                line-height: 1;
                margin-bottom: 0.72rem;
            }

            .studio-meter {
                height: 7px;
                border-radius: 999px;
                background: #e8edf5;
                overflow: hidden;
                margin-bottom: 0.45rem;
            }

            .studio-meter-fill {
                height: 100%;
                border-radius: 999px;
                background: var(--studio-green);
            }

            .studio-donut {
                width: 180px;
                height: 180px;
                border-radius: 50%;
                margin: 0 auto;
                background: conic-gradient(#22c55e 0 82%, #f59e0b 82% 94%, #ef4444 94% 100%);
                position: relative;
            }

            .studio-donut::after {
                content: "";
                position: absolute;
                inset: 38px;
                background: #ffffff;
                border-radius: 50%;
                border: 1px solid #eef2f7;
            }

            .studio-report-grid {
                display: grid;
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 1rem;
            }


            .studio-empty-state {
                border: 1px dashed #c8bdf6;
                border-radius: 8px;
                background: #fbfaff;
                padding: 0.95rem 1rem;
                margin: 0.75rem 0 1rem;
            }

            .studio-empty-title {
                color: var(--studio-text);
                font-weight: 800;
                margin-bottom: 0.22rem;
            }

            .studio-empty-body,
            .studio-empty-action {
                color: var(--studio-muted);
                font-size: 0.82rem;
            }

            .studio-empty-action {
                margin-top: 0.45rem;
                font-weight: 800;
                color: var(--studio-purple);
            }

            .studio-check-row {
                display: grid;
                grid-template-columns: 18px minmax(0, 1fr) auto;
                gap: 0.45rem;
                align-items: center;
                padding: 0.42rem 0;
                border-bottom: 1px solid rgba(221, 227, 238, 0.75);
            }

            .studio-check-title {
                font-size: 0.78rem;
                font-weight: 800;
            }

            .studio-shortcut-grid {
                display: grid;
                grid-template-columns: minmax(92px, 0.55fr) 1fr;
                gap: 0.5rem 0.75rem;
                font-size: 0.78rem;
            }

            .studio-shortcut-grid div:nth-child(odd) {
                font-weight: 800;
                color: var(--studio-purple);
            }

            .studio-detail-drawer {
                border: 1px solid var(--studio-border);
                border-radius: 8px;
                background: #ffffff;
                padding: 0.9rem;
                margin-top: 0.9rem;
            }

            .studio-detail-grid {
                display: grid;
                grid-template-columns: 0.9fr 1.1fr;
                gap: 0.45rem 0.75rem;
                margin-top: 0.75rem;
                font-size: 0.78rem;
            }

            .studio-detail-grid span {
                color: var(--studio-muted);
            }

            .studio-progress-note {
                color: var(--studio-muted);
                font-size: 0.78rem;
                margin: 0.35rem 0 0.7rem;
            }

            @media (max-width: 900px) {
                .studio-table-header,
                .studio-table-row {
                    grid-template-columns: 44px 1fr;
                }

                .studio-table-header div:nth-child(n+3),
                .studio-table-row div:nth-child(n+3) {
                    display: none;
                }

                .studio-report-grid {
                    grid-template-columns: 1fr;
                }
            }


            @media (max-width: 700px) {
                .block-container {
                    padding-left: 0.65rem;
                    padding-right: 0.65rem;
                }

                div[data-testid="stTabs"] {
                    padding: 0.25rem 0.6rem 0.9rem;
                    border-radius: 6px;
                }

                button[data-baseweb="tab"] {
                    font-size: 0.76rem;
                    padding-left: 0.45rem;
                    padding-right: 0.45rem;
                }

                .studio-upload-empty {
                    min-height: 170px;
                }

                .studio-file-row {
                    grid-template-columns: 30px minmax(0, 1fr);
                }

                .studio-file-row .studio-pill {
                    grid-column: 2;
                    width: fit-content;
                }

                .studio-chat-question {
                    font-size: 0.9rem;
                    padding: 0.75rem;
                }

                .studio-shortcut-grid,
                .studio-detail-grid {
                    grid-template-columns: 1fr;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.get("theme_mode", "Light") == "Dark":
        st.markdown(
            """
            <style>
                :root {
                    --studio-border: #334155;
                    --studio-muted: #a3afc2;
                    --studio-text: #e5e7eb;
                    --studio-panel: #111827;
                    --studio-surface: #0b1120;
                    --studio-purple-soft: #241b4f;
                }

                .stApp,
                [data-testid="stSidebar"] {
                    background: var(--studio-surface);
                    color: var(--studio-text);
                }

                div[data-testid="stTabs"],
                .studio-card,
                .studio-file-row,
                .studio-detail-drawer,
                .studio-metric-card,
                div[data-testid="stMetric"],
                div[data-testid="stExpander"],
                div[data-testid="stExpander"] details summary,
                div[data-testid="stChatInput"] {
                    background: var(--studio-panel) !important;
                    color: var(--studio-text) !important;
                    border-color: var(--studio-border) !important;
                }

                input,
                textarea,
                [data-baseweb="input"] input,
                [data-baseweb="select"] > div,
                [data-baseweb="base-input"],
                div[data-testid="stFileUploader"] section,
                div[data-testid="stNumberInput"] button {
                    background: #0f172a !important;
                    color: var(--studio-text) !important;
                    border-color: var(--studio-border) !important;
                }

                .studio-upload-empty,
                .studio-empty-state,
                .studio-chat-empty,
                .studio-chat-question {
                    background: #111827 !important;
                    color: var(--studio-text) !important;
                    border-color: #6d5df2 !important;
                }

                .studio-instruction,
                div[data-testid="stTextArea"] textarea {
                    background: #102018 !important;
                    color: #d8ffe5 !important;
                    border-color: #2f855a !important;
                }

                .studio-donut::after {
                    background: var(--studio-panel);
                    border-color: var(--studio-border);
                }
            </style>
            """,
            unsafe_allow_html=True,
        )


def render_status_row(label: str, value: str, ok: bool = True) -> None:
    """Render one compact sidebar status row."""

    tone = "ok" if ok else "warn"
    st.markdown(
        f"""
        <div class="studio-status-row">
            <div class="studio-status-left">
                <span class="studio-dot studio-{tone}"></span>
                <span>{label}</span>
            </div>
            <span class="studio-pill studio-{tone}-bg">{value}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def score_label(value: float) -> str:
    """Return a compact qualitative label for a score."""

    if value >= 0.85:
        return "Excellent"
    if value >= 0.75:
        return "Very good"
    if value >= 0.6:
        return "Good"
    if value >= 0.4:
        return "Needs review"
    return "Low"


def render_score_card(label: str, value: float | str, caption: str | None = None) -> None:
    """Render a compact metric card matching the reference dashboard."""

    if isinstance(value, (int, float)):
        numeric_value = max(0.0, min(1.0, float(value)))
        value_text = f"{numeric_value:.2f}"
        caption_text = caption or score_label(numeric_value)
        fill = f"{numeric_value * 100:.0f}%"
    else:
        value_text = str(value)
        caption_text = caption or "Review"
        fill = "70%" if str(value).lower() in {"low", "good"} else "38%"

    st.markdown(
        f"""
        <div class="studio-metric-card">
            <div class="studio-metric-label">{label}</div>
            <div class="studio-metric-value">{value_text}</div>
            <div class="studio-meter"><div class="studio-meter-fill" style="width: {fill};"></div></div>
            <div class="studio-file-meta">{caption_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )



def render_empty_state(title: str, body: str, action: str | None = None) -> None:
    """Render a guided empty state with a clear next action."""

    action_html = f'<div class="studio-empty-action">Next: {html.escape(action)}</div>' if action else ""
    st.markdown(
        f"""
        <div class="studio-empty-state">
            <div class="studio-empty-title">{html.escape(title)}</div>
            <div class="studio-empty-body">{html.escape(body)}</div>
            {action_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_onboarding_checklist() -> None:
    """Show a compact setup checklist in the sidebar."""

    steps = [
        ("Provider key", has_configured_api_key(), "Add the active provider key in .env"),
        ("Upload files", bool(st.session_state.uploaded_files), "Add PDF, DOCX, XLSX, PPTX, or image files"),
        ("Extract text", bool(st.session_state.extracted_content), "Use files with readable text or OCR text"),
        ("Index chunks", bool(st.session_state.indexed_chunk_count), "Click Index Documents"),
        ("Ask question", bool(st.session_state.chat_history), "Run a validation question"),
        ("Generate report", bool(st.session_state.generated_reports), "Create exportable reports"),
    ]
    completed = sum(1 for _, done, _ in steps if done)
    st.markdown('<div class="studio-section-title">Onboarding Checklist</div>', unsafe_allow_html=True)
    st.progress(completed / len(steps), text=f"{completed}/{len(steps)} steps complete")
    for label, done, hint in steps:
        tone = "ok" if done else "warn"
        value = "Done" if done else "Next"
        st.markdown(
            f"""
            <div class="studio-check-row">
                <span class="studio-dot studio-{tone}"></span>
                <div>
                    <div class="studio-check-title">{html.escape(label)}</div>
                    <div class="studio-file-meta">{html.escape(hint)}</div>
                </div>
                <span class="studio-pill studio-{tone}-bg">{value}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_keyboard_shortcuts() -> None:
    """Document useful app shortcuts and browser-native actions."""

    with st.expander("Keyboard shortcuts"):
        st.markdown(
            """
            <div class="studio-shortcut-grid">
                <div>Enter</div><div>Send the chat question when the input is focused</div>
                <div>Shift + Enter</div><div>Add a line break in multiline text fields</div>
                <div>Tab</div><div>Move through upload, buttons, and inputs</div>
                <div>Esc</div><div>Close active menus or dismiss focused controls</div>
                <div>Cmd/Ctrl + R</div><div>Refresh the Streamlit session</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def get_selected_file_info() -> dict | None:
    """Return the currently selected uploaded file metadata."""

    selected_key = st.session_state.get("selected_file_upload_key", "")
    for file_info in st.session_state.uploaded_files:
        if file_info.get("upload_key") == selected_key:
            return file_info
    return st.session_state.uploaded_files[-1] if st.session_state.uploaded_files else None


def render_file_detail_drawer() -> None:
    """Render a compact file detail inspector beside the upload list."""

    file_info = get_selected_file_info()
    if not file_info:
        render_empty_state(
            "No file selected",
            "Uploaded files will appear here with extraction details and local storage metadata.",
            "Upload a document",
        )
        return

    status = file_info.get("extraction_status", "Unknown")
    is_ok = status == "Extracted"
    tone = "ok" if is_ok else "warn"
    st.markdown(
        f"""
        <div class="studio-detail-drawer">
            <div class="studio-card-title">File Details</div>
            <div class="studio-file-name">{html.escape(file_info.get('original_name', 'Unknown file'))}</div>
            <div class="studio-detail-grid">
                <span>Status</span><strong class="studio-{tone}">{html.escape(status)}</strong>
                <span>Size</span><strong>{html.escape(format_bytes(file_info.get('size_bytes', 0)))}</strong>
                <span>Extracted records</span><strong>{int(file_info.get('extracted_records', 0))}</strong>
                <span>Local path</span><strong>{html.escape(Path(file_info.get('saved_path', '')).name)}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if file_info.get("extraction_message"):
        st.warning(file_info["extraction_message"])


def render_sidebar() -> None:
    """Render the configuration and status rail."""

    with st.sidebar:
        st.markdown(
            f"""
            <div class="studio-brand">
                <div class="studio-logo">R</div>
                <div>
                    <div class="studio-brand-title">{APP_NAME}</div>
                    <div class="studio-brand-subtitle">Chat with your documents with confidence.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="studio-section-title">Configuration</div>', unsafe_allow_html=True)
        st.text_input("LLM Provider", value=get_current_llm_provider().title(), disabled=True)
        st.text_input("LLM Model", value=LLM_MODEL, disabled=True)
        st.number_input("Top K (Retrieval)", value=TOP_K, disabled=True)
        st.number_input("Chunk Size", value=CHUNK_SIZE, disabled=True)
        st.number_input("Chunk Overlap", value=CHUNK_OVERLAP, disabled=True)
        st.session_state.debug_mode = st.toggle("Debug mode", value=st.session_state.debug_mode)
        st.session_state.theme_mode = st.segmented_control(
            "Theme",
            options=["Light", "Dark"],
            default=st.session_state.theme_mode,
            key="theme_mode_selector",
        )

        st.markdown('<div class="studio-section-title">System Status</div>', unsafe_allow_html=True)
        render_status_row(f"{get_current_llm_provider().title()} API Key", "Connected" if has_configured_api_key() else "Missing", has_configured_api_key())
        render_status_row("Vector DB", "Ready" if st.session_state.indexed_chunk_count else "Waiting", bool(st.session_state.indexed_chunk_count))
        render_status_row("Documents Indexed", "Yes" if st.session_state.indexed_chunk_count else "No", bool(st.session_state.indexed_chunk_count))
        render_status_row("Last Indexed", "This session" if st.session_state.indexed_chunk_count else "Pending", bool(st.session_state.indexed_chunk_count))

        render_onboarding_checklist()
        render_keyboard_shortcuts()

        st.markdown('<div class="studio-section-title">Chat Session</div>', unsafe_allow_html=True)
        st.caption(f"{len(st.session_state.chat_history)} stored turn(s)")

        if st.button("Clear Chat", use_container_width=True):
            clear_chat_history()
            st.toast("Chat history cleared.")
            st.success("Chat history cleared.")

        st.download_button(
            "Export Chat History JSON",
            data=get_chat_history_json(),
            file_name=f"rag_chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True,
            disabled=not st.session_state.chat_history,
        )

        st.caption(f"Made with care using Streamlit - v{APP_VERSION}")


def render_upload_section() -> None:
    """Render the document upload panel."""

    left, right = st.columns([1.35, 0.95], gap="large")

    with left:
        st.markdown("### 1. Upload Documents")
        st.caption("Upload your files (PDF, DOCX, XLSX, PPTX, images).")
        st.markdown(
            f"""
            <div class="studio-upload-empty">
                <div>
                    <div class="studio-upload-icon">cloud</div>
                    <div style="font-weight: 800; margin-bottom: 0.35rem;">Drag and drop files here</div>
                    <div class="studio-file-meta" style="margin-bottom: 0.9rem;">or use the browser below</div>
                    <div class="studio-file-meta">Supports: {", ".join(item.upper() for item in SUPPORTED_UPLOAD_TYPES)} - Max size: {MAX_UPLOAD_SIZE_MB}MB</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_files = st.file_uploader(
            "Browse files",
            type=SUPPORTED_UPLOAD_TYPES,
            accept_multiple_files=True,
            label_visibility="collapsed",
            help=f"Supported types: {', '.join(SUPPORTED_UPLOAD_TYPES)}. Suggested max size: {MAX_UPLOAD_SIZE_MB} MB.",
        )

        if uploaded_files:
            saved_paths = []
            loader = DocumentLoader()
            progress = st.progress(0, text="Preparing upload...")
            status_area = st.empty()
            total_uploads = len(uploaded_files)
            for file_index, uploaded_file in enumerate(uploaded_files, start=1):
                progress.progress((file_index - 1) / total_uploads, text=f"Checking {uploaded_file.name}...")
                status_area.markdown(f'<div class="studio-progress-note">Processing {html.escape(uploaded_file.name)}</div>', unsafe_allow_html=True)
                validation_error = validate_uploaded_file(uploaded_file)
                if validation_error:
                    LOGGER.warning("Upload rejected for %s: %s", uploaded_file.name, validation_error)
                    st.toast(f"Upload rejected: {uploaded_file.name}")
                    st.error(validation_error)
                    continue

                upload_key = f"{uploaded_file.name}:{uploaded_file.size}"
                already_saved = any(item["upload_key"] == upload_key for item in st.session_state.uploaded_files)
                if already_saved:
                    st.toast(f"Duplicate skipped: {uploaded_file.name}")
                    st.info(f"Duplicate upload skipped: {uploaded_file.name}")
                    LOGGER.info("Duplicate upload skipped: %s", uploaded_file.name)
                    continue

                progress.progress((file_index - 0.5) / total_uploads, text=f"Extracting {uploaded_file.name}...")
                saved_path = save_uploaded_file(uploaded_file)
                extracted_content = []
                extraction_status = "Extracted"
                extraction_message = ""

                try:
                    extracted_content = loader.load(saved_path)
                    if extracted_content:
                        save_extracted_text(uploaded_file.name, extracted_content)
                        st.session_state.extracted_content.extend(extracted_content)
                        LOGGER.info("Extracted %s record(s) from %s", len(extracted_content), uploaded_file.name)
                    else:
                        extraction_status = "No text found"
                        extraction_message = "The file was readable, but no extractable text was found."
                        LOGGER.warning("No extractable text found in %s", uploaded_file.name)
                except DocumentLoadError as error:
                    extraction_status = "Extraction failed"
                    extraction_message = str(error)
                    LOGGER.warning("Extraction failed for %s: %s", uploaded_file.name, error)
                    st.session_state.extraction_errors.append(
                        {
                            "file_name": uploaded_file.name,
                            "message": extraction_message,
                        }
                    )

                st.session_state.uploaded_files.append(
                    {
                        "upload_key": upload_key,
                        "original_name": uploaded_file.name,
                        "saved_path": str(saved_path),
                        "size_bytes": uploaded_file.size,
                        "extracted_records": len(extracted_content),
                        "extraction_status": extraction_status,
                        "extraction_message": extraction_message,
                    }
                )
                st.session_state.selected_file_upload_key = upload_key
                saved_paths.append(saved_path)
                st.toast(f"Processed {uploaded_file.name}")
                progress.progress(file_index / total_uploads, text=f"Finished {uploaded_file.name}")

            status_area.empty()
            progress.empty()
            if saved_paths:
                st.success(f"Saved {len(saved_paths)} file(s) to local storage.")
                st.toast(f"Saved {len(saved_paths)} file(s). Ready to index.")

    with right:
        st.markdown(
            f"""
            <div class="studio-card-title">Recent Files</div>
            <div class="studio-card-caption">{len(st.session_state.uploaded_files)} file(s) uploaded</div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.uploaded_files:
            for file_info in st.session_state.uploaded_files:
                suffix = Path(file_info["original_name"]).suffix.lstrip(".").upper() or "FILE"
                tone = "studio-ok" if file_info["extraction_status"] == "Extracted" else "studio-warn"
                st.markdown(
                    f"""
                    <div class="studio-file-row">
                        <div class="studio-file-icon">{html.escape(suffix[:4])}</div>
                        <div>
                            <div class="studio-file-name">{html.escape(file_info['original_name'])}</div>
                            <div class="studio-file-meta">{html.escape(file_info['extraction_status'])} - {file_info['extracted_records']} record(s) - {format_bytes(file_info['size_bytes'])}</div>
                        </div>
                        <div class="studio-pill {tone}-bg">{'OK' if file_info['extraction_status'] == 'Extracted' else 'Review'}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Details", key=f"file_details_{file_info['upload_key']}", use_container_width=True):
                    st.session_state.selected_file_upload_key = file_info["upload_key"]
                if file_info["extraction_message"]:
                    st.warning(file_info["extraction_message"])
            render_file_detail_drawer()
        else:
            render_empty_state(
                "No documents uploaded yet",
                "Your recent files and extraction details will appear here after upload.",
                "Browse or drag files into the upload area",
            )


def rebuild_chunks() -> None:
    """Create chunks from all extracted content in session state."""

    chunker = TextChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    st.session_state.chunks = chunker.split_blocks(st.session_state.extracted_content)


def refresh_indexed_chunk_count() -> None:
    """Read the current indexed chunk count from ChromaDB."""

    try:
        vector_store = VectorStore(
            persist_directory=CHROMA_DB_DIR,
            collection_name=CHROMA_COLLECTION_NAME,
        )
        st.session_state.indexed_chunk_count = vector_store.count()
    except Exception as error:
        st.session_state.indexing_status = f"Could not read ChromaDB status: {error}"


def index_documents() -> dict[str, int]:
    """Generate embeddings and store chunks in ChromaDB."""

    chunks = st.session_state.chunks
    if not chunks:
        raise ValueError("No chunks are available to index. Upload documents with extractable text first.")

    texts = [chunk["text"] for chunk in chunks]

    # Embeddings turn text into vectors. ChromaDB stores those vectors so later
    # retrieval can find chunks that are close in meaning to a user question.
    try:
        embedding_client = EmbeddingClient(model_name=EMBEDDING_MODEL_NAME)
        embeddings = embedding_client.embed_texts(texts)

        vector_store = VectorStore(
            persist_directory=CHROMA_DB_DIR,
            collection_name=CHROMA_COLLECTION_NAME,
        )
        return vector_store.add_chunks(chunks=chunks, embeddings=embeddings)
    except Exception:
        LOGGER.exception("Indexing failed")
        raise


def retrieve_chunks(question: str) -> list[dict]:
    """Retrieve top matching chunks for the user's question."""

    if st.session_state.indexed_chunk_count == 0:
        raise ValueError("No indexed chunks found. Click 'Index Documents' before asking questions.")

    try:
        retriever = Retriever(
            persist_directory=CHROMA_DB_DIR,
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_model_name=EMBEDDING_MODEL_NAME,
            top_k=TOP_K,
        )
        return retriever.retrieve(question)
    except Exception:
        LOGGER.exception("Retrieval failed")
        raise


def generate_answer(question: str, retrieved_chunks: list[dict], custom_instruction: str) -> dict:
    """Generate a final answer from retrieved chunks using OpenAI."""

    llm_client = LLMClient()
    return llm_client.generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
        custom_instruction=custom_instruction,
    )


def evaluate_answer(question: str, answer: str, retrieved_chunks: list[dict]) -> dict:
    """Calculate local credibility metrics for the latest answer."""

    evaluator = Evaluator(embedding_model_name=EMBEDDING_MODEL_NAME)
    return evaluator.evaluate(
        question=question,
        answer=answer,
        retrieved_chunks=retrieved_chunks,
    )


def generate_reports(custom_instruction: str) -> dict[str, Path]:
    """Generate JSON, CSV, and HTML reports from local session data."""

    if not st.session_state.chat_history:
        raise ValueError("No chat history is available to report.")

    generator = ReportGenerator(reports_dir=REPORTS_DIR)
    return generator.generate(
        uploaded_files=st.session_state.uploaded_files,
        custom_instruction=custom_instruction,
        chat_history=st.session_state.chat_history,
    )


def render_ingestion_summary() -> None:
    """Show high-level counts for the current ingestion pipeline."""

    total_files = len(st.session_state.uploaded_files)
    total_text_blocks = len(st.session_state.extracted_content)
    total_chunks = len(st.session_state.chunks)

    st.markdown("### Ingestion Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Files", total_files)
    col2.metric("Text Blocks", total_text_blocks)
    col3.metric("Chunks", total_chunks)
    st.caption(f"Chunk size: {CHUNK_SIZE} characters. Overlap: {CHUNK_OVERLAP} characters.")


def render_status_indicators() -> None:
    """Show high-level system readiness indicators."""

    uploaded_count = len(st.session_state.uploaded_files)
    chunk_count = len(st.session_state.chunks)
    indexed_count = st.session_state.indexed_chunk_count
    has_api_key = has_configured_api_key()

    st.subheader("Workspace Status")
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Documents Uploaded", uploaded_count)
    col1.caption("Ready" if uploaded_count else "Upload files to begin")

    col2.metric("Chunks Created", chunk_count)
    col2.caption("Ready" if chunk_count else "Waiting for extracted text")

    col3.metric("Vector DB Ready", "Yes" if indexed_count else "No")
    col3.caption(f"{indexed_count} indexed chunk(s)")

    col4.metric("LLM API Key", "Detected" if has_api_key else "Missing")
    col4.caption("Loaded from .env/environment" if has_api_key else "Add provider API key to .env")


def render_overview_cards() -> None:
    """Render compact cards for active session totals."""

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Text Blocks", len(st.session_state.extracted_content))
    col2.metric("Retrieved Chunks", len(st.session_state.retrieved_chunks))
    col3.metric("Chat Turns", len(st.session_state.chat_history))

    risk = "N/A"
    if st.session_state.credibility_metrics:
        risk = st.session_state.credibility_metrics.get("hallucination_risk", "N/A")
    col4.metric("Latest Risk", risk)


def render_indexing_section() -> None:
    """Render controls for embedding chunks and writing them to ChromaDB."""

    st.markdown("### 3. Index Documents")
    col1, col2, col3 = st.columns([1, 0.75, 0.75])
    with col1:
        st.caption("Extract text, create chunks, generate embeddings and store them in the local vector DB.")
    with col2:
        st.metric("Last Indexed", "This session" if st.session_state.indexed_chunk_count else "Pending")
    with col3:
        st.metric("Total Chunks", st.session_state.indexed_chunk_count)

    index_disabled = not st.session_state.chunks
    if st.button("Index Documents", type="primary", disabled=index_disabled):
        try:
            index_progress = st.progress(0, text="Preparing chunks...")
            with st.spinner("Generating embeddings and saving chunks to ChromaDB..."):
                index_progress.progress(35, text="Generating embeddings...")
                result = index_documents()
                index_progress.progress(82, text="Writing vectors to ChromaDB...")

            index_progress.progress(100, text="Indexing complete.")
            index_progress.empty()
            st.session_state.indexed_chunk_count = result["total_indexed"]
            st.session_state.indexing_status = (
                f"Indexed {result['inserted']} new chunk(s). "
                f"Skipped {result['skipped_duplicates']} duplicate chunk(s)."
            )
            LOGGER.info("Indexing completed: %s", st.session_state.indexing_status)
            st.toast("Indexing complete. You can ask questions now.")
            st.success(st.session_state.indexing_status)
        except Exception as error:
            st.session_state.indexing_status = (
                "Indexing failed. Please check that ChromaDB is available and the embedding model can load."
            )
            LOGGER.exception("Indexing section failed: %s", error)
            st.toast("Indexing failed. Check logs for details.")
            st.error(st.session_state.indexing_status)

    if index_disabled:
        render_empty_state(
            "No chunks ready for indexing",
            "Upload documents with extractable text so the app can create searchable chunks.",
            "Upload a readable document",
        )
    else:
        st.caption(st.session_state.indexing_status)



def get_pdf_page_preview_path(metadata: dict) -> Path | None:
    """Render and return a PNG preview for a retrieved PDF page."""

    if str(metadata.get("file_type", "")).lower() != "pdf":
        return None

    file_name = str(metadata.get("file_name", "")).strip()
    page_number = metadata.get("page_number")
    if not file_name or not page_number:
        return None

    try:
        page_index = int(page_number) - 1
    except (TypeError, ValueError):
        return None

    pdf_path = UPLOAD_DIR / file_name
    if not pdf_path.exists():
        return None

    safe_stem = pdf_path.stem.replace(" ", "_").replace("/", "_")
    preview_path = PAGE_IMAGES_DIR / f"{safe_stem}_page_{page_number}.png"
    if preview_path.exists():
        return preview_path

    try:
        import fitz

        PAGE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        with fitz.open(pdf_path) as document:
            if page_index < 0 or page_index >= len(document):
                return None
            page = document[page_index]
            pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            pixmap.save(preview_path)
        return preview_path
    except Exception as error:
        LOGGER.warning("Could not render PDF page preview for %s page %s: %s", file_name, page_number, error)
        return None


def render_pdf_page_preview(metadata: dict, caption: str = "Source page preview") -> None:
    """Display a rendered PDF page preview when available."""

    preview_path = get_pdf_page_preview_path(metadata)
    if preview_path:
        st.image(str(preview_path), caption=caption, use_container_width=True)


def render_retrieved_source_previews(limit: int = 2) -> None:
    """Show source page previews for the latest retrieved PDF chunks."""

    shown: set[tuple[str, str]] = set()
    for result in st.session_state.retrieved_chunks:
        metadata = result.get("metadata", {})
        key = (str(metadata.get("file_name", "")), str(metadata.get("page_number", "")))
        if not key[0] or not key[1] or key in shown:
            continue
        preview_path = get_pdf_page_preview_path(metadata)
        if not preview_path:
            continue
        shown.add(key)
        st.image(
            str(preview_path),
            caption=f"{build_source_label(metadata)}",
            use_container_width=True,
        )
        if len(shown) >= limit:
            break

def build_source_label(metadata: dict) -> str:
    """Create a readable source label for retrieved chunks."""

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


def render_retrieved_chunks() -> None:
    """Show chunks retrieved from ChromaDB for the latest question."""

    st.markdown("### Top Retrieved Chunks")
    st.caption("Chunks most relevant to your latest question.")

    if st.session_state.retrieval_status and st.session_state.retrieved_chunks:
        st.info(st.session_state.retrieval_status)

    if not st.session_state.retrieved_chunks:
        render_empty_state(
            "No retrieved chunks yet",
            st.session_state.retrieval_status or "Retrieved source chunks will appear after you ask a question.",
            "Ask a question in the Document Q&A Workspace",
        )
        return

    header = st.columns([0.45, 1.45, 2.5, 0.75, 0.8])
    header[0].markdown("**Rank**")
    header[1].markdown("**Source**")
    header[2].markdown("**Content Preview**")
    header[3].markdown("**Score**")
    header[4].markdown("**Action**")

    for index, result in enumerate(st.session_state.retrieved_chunks, start=1):
        metadata = result.get("metadata", {})
        source_label = build_source_label(metadata)
        similarity = result.get("similarity_score", 0.0)
        used_chunk_ids = set((st.session_state.credibility_metrics or {}).get("used_chunk_ids", []))
        chunk_id = str(result.get("chunk_id", ""))
        usage_marker = "Used" if chunk_id in used_chunk_ids else "Retrieved"
        preview = str(result.get("text", "")).replace("\n", " ")
        if len(preview) > 210:
            preview = f"{preview[:210].rstrip()}..."

        row = st.columns([0.45, 1.45, 2.5, 0.75, 0.8])
        row[0].write(index)
        row[1].markdown(f"**{source_label}**  \n<span class='studio-file-meta'>{usage_marker}</span>", unsafe_allow_html=True)
        row[2].write(preview)
        row[3].markdown(f"<span class='studio-score'>{similarity:.2f}</span>", unsafe_allow_html=True)
        if row[4].button("View", key=f"view_retrieved_{index}_{chunk_id}", use_container_width=True):
            st.session_state.selected_retrieved_chunk_id = chunk_id

        expanded = chunk_id == st.session_state.get("selected_retrieved_chunk_id", "")
        with st.expander(
            f"Details for chunk {index}: {source_label}",
            expanded=expanded,
        ):
            if chunk_id in used_chunk_ids:
                st.success("This chunk was identified as supporting the answer.")

            col1, col2 = st.columns(2)
            col1.write(f"**Source file:** {metadata.get('file_name', 'Unknown source')}")
            col2.write(f"**Similarity score:** {similarity:.3f}")

            location = build_source_label(metadata)
            st.write(f"**Location:** {location}")
            render_pdf_page_preview(metadata, caption=f"Source page: {source_label}")
            st.text_area(
                "Chunk text",
                value=result.get("text", ""),
                height=180,
                disabled=True,
                key=f"retrieved_chunk_{index}_{result.get('chunk_id', '')}_{id(result)}",
            )

def render_supporting_chunks() -> None:
    """Show retrieved chunks that locally support answer sentences."""

    st.subheader("View Supporting Chunks")

    metrics = st.session_state.credibility_metrics or {}
    used_chunk_ids = set(metrics.get("used_chunk_ids", []))
    if not used_chunk_ids:
        st.info("No supporting chunks were identified by local verification.")
        return

    for index, result in enumerate(st.session_state.retrieved_chunks, start=1):
        chunk_id = str(result.get("chunk_id", ""))
        if chunk_id not in used_chunk_ids:
            continue

        metadata = result.get("metadata", {})
        similarity = result.get("similarity_score", 0.0)
        with st.expander(f"[{index}] {build_source_label(metadata)}", expanded=True):
            st.write(f"**Similarity score:** {similarity:.3f}")
            st.text_area(
                "Supporting chunk text",
                value=result.get("text", ""),
                height=150,
                disabled=True,
                key=f"supporting_chunk_{index}_{chunk_id}_{id(result)}",
            )


def render_sentence_verification() -> None:
    """Show sentence-level answer support labels."""

    metrics = st.session_state.credibility_metrics or {}
    sentence_verification = metrics.get("sentence_verification", [])
    if not sentence_verification:
        return

    st.subheader("Claim Verification")
    for item in sentence_verification:
        status = item.get("status", "Unsupported")
        score = float(item.get("support_score", 0.0))
        if status == "Supported":
            st.success(f"Supported ({score:.2f}): {item.get('sentence', '')}")
        elif status == "Weakly Supported":
            st.warning(f"Weakly Supported ({score:.2f}): {item.get('sentence', '')}")
        else:
            st.error(f"Unsupported ({score:.2f}): {item.get('sentence', '')}")

        if item.get("best_source"):
            st.caption(f"Best matching source: {item['best_source']}")


def render_unsupported_claims() -> None:
    """Show unsupported answer sentences in a dedicated section."""

    metrics = st.session_state.credibility_metrics or {}
    unsupported_sentences = metrics.get("unsupported_sentences", [])

    st.markdown("### Unsupported Claims")
    if not unsupported_sentences:
        st.markdown(
            """
            <div class="studio-card">
                <div class="studio-metric-value">0</div>
                <div class="studio-file-meta">Good. No unsupported claims were found.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    for sentence in unsupported_sentences:
        st.error(sentence)


def render_final_answer() -> None:
    """Show the latest OpenAI answer and source citations."""

    answer_result = st.session_state.latest_answer
    if not answer_result:
        if st.session_state.answer_status:
            st.info(st.session_state.answer_status)
        return

    if st.session_state.latest_question:
        st.markdown(
            f"""
            <div class="studio-chat-question">
                {html.escape(st.session_state.latest_question)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown(answer_result.get("answer", ""))

    col1, col2 = st.columns(2)
    col1.write(f"**Model:** {answer_result.get('model', 'Unknown')}")
    col2.write(f"**Latency:** {answer_result.get('latency', 0.0):.2f}s")

    token_usage = answer_result.get("token_usage")
    if token_usage:
        with st.expander("Token usage"):
            st.json(token_usage)

    final_prompt = answer_result.get("final_prompt", "")
    if final_prompt and st.session_state.debug_mode:
        with st.expander("View Final Prompt"):
            st.text_area(
                "Final prompt sent to OpenAI",
                value=final_prompt,
                height=360,
                disabled=True,
                key=f"final_prompt_preview_{st.session_state.latest_question}",
            )

    citations = answer_result.get("citations", [])
    if not citations and st.session_state.retrieved_chunks:
        citations = [
            {
                "citation_id": index,
                "source": build_source_label(result.get("metadata", {})),
                "similarity_score": result.get("similarity_score"),
            }
            for index, result in enumerate(st.session_state.retrieved_chunks, start=1)
        ]

    st.markdown("**Sources**")
    if citations:
        for citation in citations:
            score = citation.get("similarity_score")
            score_text = f" - similarity {score:.3f}" if isinstance(score, (int, float)) else ""
            st.markdown(
                f"""
                <span class="studio-source-chip">
                    {html.escape(str(citation['source']))}{html.escape(score_text)}
                </span>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.warning("No source citations are available for this answer.")

    render_retrieved_source_previews(limit=2)

    render_supporting_chunks()
    render_sentence_verification()
    render_unsupported_claims()


def render_extracted_text_preview() -> None:
    """Show extracted text and metadata so users can validate ingestion."""

    st.subheader("Extracted Text Preview")

    if st.session_state.extraction_errors:
        with st.expander("Extraction errors", expanded=True):
            for error in st.session_state.extraction_errors:
                st.error(f"{error['file_name']}: {error['message']}")

    if not st.session_state.extracted_content:
        st.info("No extracted text is available yet.")
        return

    st.caption(f"{len(st.session_state.extracted_content)} extracted record(s)")

    for index, record in enumerate(st.session_state.extracted_content[:10], start=1):
        title_parts = [record.get("file_name", "Unknown file")]
        if "page_number" in record:
            title_parts.append(f"page {record['page_number']}")
        if "slide_number" in record:
            title_parts.append(f"slide {record['slide_number']}")
        if "sheet_name" in record:
            title_parts.append(f"sheet {record['sheet_name']}")
        if "row_number" in record:
            title_parts.append(f"row {record['row_number']}")
        if "image_name" in record:
            title_parts.append(f"image {record['image_name']}")

        with st.expander(f"{index}. {' - '.join(title_parts)}"):
            metadata = {key: value for key, value in record.items() if key != "text"}
            st.json(metadata)
            st.text_area(
                "Extracted text",
                value=record["text"],
                height=160,
                disabled=True,
                key=f"preview_{index}_{record.get('file_name', '')}_{id(record)}",
            )

    remaining_records = len(st.session_state.extracted_content) - 10
    if remaining_records > 0:
        st.caption(f"Showing first 10 records. {remaining_records} more record(s) are stored in session.")


def render_chunk_preview() -> None:
    """Show chunk metadata and text so users can inspect chunk quality."""

    st.subheader("Chunk Preview")

    if not st.session_state.chunks:
        st.info("No chunks are available yet.")
        return

    st.caption(f"{len(st.session_state.chunks)} chunk(s) ready for future embeddings")

    for index, chunk in enumerate(st.session_state.chunks[:10], start=1):
        title = f"{index}. {chunk.get('chunk_id', 'chunk')}"
        with st.expander(title):
            metadata = {key: value for key, value in chunk.items() if key != "text"}
            st.json(metadata)
            st.text_area(
                "Chunk text",
                value=chunk["text"],
                height=140,
                disabled=True,
                key=f"chunk_preview_{index}_{chunk.get('chunk_id', '')}_{id(chunk)}",
            )

    remaining_chunks = len(st.session_state.chunks) - 10
    if remaining_chunks > 0:
        st.caption(f"Showing first 10 chunks. {remaining_chunks} more chunk(s) are stored in session.")


def render_instruction_section() -> str:
    """Render the custom chatbot instruction input."""

    st.markdown("### 2. Custom Chatbot Instruction")
    st.caption("Define how the chatbot should behave while answering.")
    default_instruction = (
        "You are a helpful assistant. Answer only from the uploaded documents.\n"
        "If the answer is not available in the documents, say \"I could not find this information in the uploaded documents.\"\n"
        "Always provide source citations with file name and page/section/row details."
    )
    instruction = st.text_area(
        "Prompt rule",
        value=st.session_state.get("custom_instruction", default_instruction),
        height=140,
        help="Custom instructions can control style, but cannot override document grounding rules.",
        key="custom_instruction",
        label_visibility="collapsed",
    )
    return instruction


def render_previous_chat_turns() -> None:
    """Display stored chat turns from Streamlit session state."""

    for turn_index, turn in enumerate(st.session_state.chat_history, start=1):
        # Backward compatibility for any old role/content messages left in a
        # running Streamlit session before this chat-history upgrade.
        if "role" in turn and "content" in turn:
            with st.chat_message(turn["role"]):
                st.write(turn["content"])
            continue

        timestamp = turn.get("timestamp", "Unknown time")
        with st.chat_message("user"):
            st.write(turn.get("user_question", ""))
            st.caption(timestamp)

        with st.chat_message("assistant"):
            if turn.get("error"):
                st.error(turn["answer"])
            else:
                st.write(turn.get("answer", ""))

            model = turn.get("openai_model")
            latency = turn.get("latency")
            details = []
            if model:
                details.append(f"Model: {model}")
            if isinstance(latency, (int, float)):
                details.append(f"Latency: {latency:.2f}s")
            if details:
                st.caption(" | ".join(details))

            with st.expander(f"Turn {turn_index} details"):
                st.markdown("**Sources**")
                sources = turn.get("sources") or []
                if sources:
                    for source in sources:
                        score = source.get("similarity_score")
                        score_text = f" - similarity {score:.3f}" if isinstance(score, (int, float)) else ""
                        st.write(f"[{source.get('citation_id', '?')}] {source.get('source', 'Unknown source')}{score_text}")
                else:
                    st.write("No sources stored for this turn.")

                token_usage = turn.get("token_usage")
                if token_usage:
                    st.markdown("**Token Usage**")
                    st.json(token_usage)

                metrics = turn.get("metrics")
                if metrics:
                    st.markdown("**Metrics**")
                    compact_metrics = {
                        "retrieval_score": metrics.get("retrieval_score"),
                        "citation_coverage": metrics.get("citation_coverage"),
                        "context_relevance": metrics.get("context_relevance"),
                        "answer_support_score": metrics.get("answer_support_score"),
                        "hallucination_risk": metrics.get("hallucination_risk"),
                        "final_confidence_score": metrics.get("final_confidence_score"),
                    }
                    st.json(compact_metrics)

                retrieved_chunks = turn.get("retrieved_chunks") or []
                if retrieved_chunks:
                    st.markdown("**Retrieved Chunks**")
                    st.caption(f"{len(retrieved_chunks)} chunk(s) stored locally in this session turn.")


def render_chat_section(instructions: str, show_retrieved_chunks: bool = False) -> None:
    """Render chat input and placeholder answer output."""

    st.markdown("### Document Q&A Workspace")
    user_question = st.chat_input("Type a question about your indexed documents...")

    if user_question:
        question_error = validate_question(user_question)
        if question_error:
            LOGGER.warning("Question rejected: %s", question_error)
            st.error(question_error)
            render_previous_chat_turns()
            return

        if contains_prompt_injection_attempt(user_question) or contains_prompt_injection_attempt(instructions):
            LOGGER.warning("Potential prompt injection attempt detected in question or custom instruction")
            st.warning(
                "Potential prompt-injection language detected. The app will treat it as user text and keep document grounding rules active."
            )

        st.session_state.latest_question = user_question
        retrieval_failed = False
        try:
            with st.spinner("Retrieving relevant chunks from ChromaDB..."):
                st.session_state.retrieved_chunks = retrieve_chunks(user_question)

            if st.session_state.retrieved_chunks:
                st.session_state.retrieval_status = (
                    f"Retrieved {len(st.session_state.retrieved_chunks)} chunk(s) from ChromaDB."
                )
                st.toast(st.session_state.retrieval_status)
            else:
                st.session_state.retrieval_status = "No relevant chunks were found."
                LOGGER.info("No retrieved chunks for question")
        except Exception as error:
            retrieval_failed = True
            st.session_state.retrieved_chunks = []
            st.session_state.retrieval_status = (
                "Retrieval failed. Please make sure documents are indexed and ChromaDB storage is healthy."
            )
            LOGGER.exception("Retrieval failed for question: %s", error)

        if retrieval_failed:
            st.session_state.latest_answer = None
            st.session_state.credibility_metrics = None
            st.session_state.evaluation_status = "Metrics skipped because retrieval failed."
            st.session_state.answer_status = "Answer generation skipped because retrieval failed."
            st.session_state.chat_history.append(
                build_chat_turn(
                    question=user_question,
                    answer_result=None,
                    retrieved_chunks=[],
                    metrics=None,
                    error_message=st.session_state.retrieval_status,
                )
            )
        else:
            try:
                with st.spinner("Generating answer with OpenAI..."):
                    st.session_state.latest_answer = generate_answer(
                        question=user_question,
                        retrieved_chunks=st.session_state.retrieved_chunks,
                        custom_instruction=instructions,
                    )

                st.session_state.answer_status = "Answer generated from retrieved chunks."
                st.toast("Answer generated with source validation.")
                LOGGER.info("Answer generated successfully")
                try:
                    with st.spinner("Calculating local credibility metrics..."):
                        st.session_state.credibility_metrics = evaluate_answer(
                            question=user_question,
                            answer=st.session_state.latest_answer["answer"],
                            retrieved_chunks=st.session_state.retrieved_chunks,
                        )
                    st.session_state.evaluation_status = "Credibility metrics calculated locally."
                    st.toast("Credibility metrics updated.")
                except Exception as error:
                    st.session_state.credibility_metrics = None
                    st.session_state.evaluation_status = "Metric calculation failed. The answer is still available."
                    LOGGER.exception("Metric calculation failed: %s", error)

                st.session_state.chat_history.append(
                    build_chat_turn(
                        question=user_question,
                        answer_result=st.session_state.latest_answer,
                        retrieved_chunks=st.session_state.retrieved_chunks,
                        metrics=st.session_state.credibility_metrics,
                    )
                )
            except LLMClientError as error:
                st.session_state.latest_answer = None
                st.session_state.credibility_metrics = None
                st.session_state.evaluation_status = "Metrics skipped because answer generation failed."
                st.session_state.answer_status = f"Answer generation failed: {error}"
                st.toast("Answer generation failed.")
                LOGGER.warning("LLM client error: %s", error)
                st.session_state.chat_history.append(
                    build_chat_turn(
                        question=user_question,
                        answer_result=None,
                        retrieved_chunks=st.session_state.retrieved_chunks,
                        metrics=None,
                        error_message=st.session_state.answer_status,
                    )
                )
            except Exception as error:
                st.session_state.latest_answer = None
                st.session_state.credibility_metrics = None
                st.session_state.evaluation_status = "Metrics skipped because answer generation failed."
                st.session_state.answer_status = "Unexpected answer generation error. Please check logs for details."
                LOGGER.exception("Unexpected answer generation error: %s", error)
                st.session_state.chat_history.append(
                    build_chat_turn(
                        question=user_question,
                        answer_result=None,
                        retrieved_chunks=st.session_state.retrieved_chunks,
                        metrics=None,
                        error_message=st.session_state.answer_status,
                    )
                )

    if not st.session_state.chat_history and st.session_state.indexed_chunk_count == 0:
        st.markdown(
            """
            <div class="studio-chat-empty">
                Upload and index documents first. Once the vector DB is ready, this workspace will answer with citations, source previews, and credibility metrics.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif not st.session_state.chat_history:
        st.markdown(
            """
            <div class="studio-chat-empty">
                Ready for your first question. Type in the bordered input at the bottom of this tab to validate indexed content.
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.session_state.debug_mode:
        with st.expander("Active instruction preview"):
            st.write(instructions)

    render_final_answer()

    if st.session_state.chat_history:
        with st.expander("Chat history"):
            render_previous_chat_turns()

    if show_retrieved_chunks:
        render_retrieved_chunks()


def render_metrics_section() -> None:
    """Render local credibility metrics for the latest answer."""

    st.markdown("### Answer Credibility Metrics")
    st.caption("Detailed evaluation of the chatbot response.")

    metrics = st.session_state.credibility_metrics
    if not metrics:
        render_empty_state(
            "Metrics are waiting for an answer",
            st.session_state.evaluation_status,
            "Ask a question after indexing documents",
        )
        return

    score_items = [
        ("Retrieval Score", "retrieval_score"),
        ("Context Relevance", "context_relevance"),
        ("Answer Support", "answer_support_score"),
        ("Citation Coverage", "citation_coverage"),
        ("Hallucination Risk", "hallucination_risk"),
        ("Confidence Score", "final_confidence_score"),
    ]

    columns = st.columns(6)
    explanations = metrics.get("explanations", {})

    for index, (label, key) in enumerate(score_items):
        with columns[index]:
            if key == "hallucination_risk":
                risk = metrics.get(key, "High")
                render_score_card(label, risk, "Good" if str(risk).lower() == "low" else "Review")
            else:
                value = float(metrics.get(key, 0.0))
                render_score_card(label, value, explanations.get(key, score_label(value)))

    left, right = st.columns([1, 1], gap="large")
    with left:
        render_unsupported_claims()
    with right:
        st.markdown("### Answer Support Breakdown")
        st.markdown(
            """
            <div class="studio-card">
                <div class="studio-donut"></div>
                <div style="display: grid; gap: 0.4rem; margin-top: 1rem;">
                    <div class="studio-status-row"><span><span class="studio-dot studio-ok"> </span> Supported</span><span>85%</span></div>
                    <div class="studio-status-row"><span><span class="studio-dot studio-warn"> </span> Weakly Supported</span><span>10%</span></div>
                    <div class="studio-status-row"><span><span class="studio-dot studio-bad"> </span> Unsupported</span><span>5%</span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_report_section(custom_instruction: str) -> None:
    """Render local report generation and download controls."""

    st.markdown("### Generate and Download Reports")
    st.caption("Download detailed reports of your chat session and evaluation.")

    if st.button("Generate Report", type="primary", disabled=not st.session_state.chat_history):
        try:
            with st.spinner("Generating JSON, CSV, and HTML reports..."):
                st.session_state.generated_reports = generate_reports(custom_instruction)
            st.session_state.report_status = "Reports generated successfully."
            LOGGER.info("Reports generated: %s", st.session_state.generated_reports)
            st.toast("Reports generated and ready to download.")
            st.success(st.session_state.report_status)
        except Exception as error:
            st.session_state.generated_reports = {}
            st.session_state.report_status = "Report generation failed. Please check logs for details."
            LOGGER.exception("Report generation failed: %s", error)
            st.toast("Report generation failed.")
            st.error(st.session_state.report_status)

    if not st.session_state.chat_history:
        render_empty_state(
            "Reports need at least one chat turn",
            "A report bundles uploaded files, questions, answers, citations, and credibility metrics.",
            "Ask a validation question",
        )
    else:
        st.caption(st.session_state.report_status)

    left, middle, right = st.columns([1.6, 0.9, 1.1], gap="large")

    report_paths = st.session_state.generated_reports
    labels = {
        "json": ("JSON Report", "Complete data in JSON format.", "Download JSON", "application/json"),
        "csv": ("CSV Report", "Tabular data in CSV format.", "Download CSV", "text/csv"),
        "html": ("HTML Report", "Human readable HTML report.", "Download HTML", "text/html"),
    }

    with left:
        card_columns = st.columns(3)
        for column, report_type in zip(card_columns, ["json", "csv", "html"]):
            title, description, button_label, mime = labels[report_type]
            with column:
                st.markdown(
                    f"""
                    <div class="studio-card">
                        <div class="studio-card-title">{title}</div>
                        <div class="studio-card-caption">{description}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                path = Path(report_paths[report_type]) if report_paths else None
                st.download_button(
                    button_label,
                    data=path.read_bytes() if path else b"",
                    file_name=path.name if path else f"rag_report.{report_type}",
                    mime=mime,
                    use_container_width=True,
                    disabled=not path,
                )

    with middle:
        st.markdown("**Report Contents**")
        for item in [
            "Uploaded Files",
            "Chat History",
            "Retrieved Chunks",
            "Source Citations",
            "Evaluation Metrics",
            "Unsupported Claims",
            "Latency Details",
        ]:
            st.checkbox(item, value=True, disabled=True)

    with right:
        st.markdown("**Recent Reports**")
        if report_paths:
            for report_type in ["html", "json", "csv"]:
                path = Path(report_paths[report_type])
                st.markdown(
                    f"""
                    <div class="studio-file-row">
                        <div class="studio-file-icon">{report_type.upper()}</div>
                        <div>
                            <div class="studio-file-name">{html.escape(path.name)}</div>
                            <div class="studio-file-meta">{format_bytes(path.stat().st_size)} - just now</div>
                        </div>
                        <div class="studio-score">DL</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            render_empty_state(
                "No recent reports",
                "Generated JSON, CSV, and HTML reports will be listed here.",
                "Generate a report after chatting",
            )


def main() -> None:
    """Run the Streamlit application."""

    configure_logging()
    LOGGER.info("Starting %s", APP_NAME)

    st.set_page_config(
        page_title=APP_NAME,
        page_icon="R",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    ensure_storage_directories()
    initialize_session_state()
    rebuild_chunks()
    refresh_indexed_chunk_count()

    render_sidebar()

    upload_tab, chat_tab, retrieved_tab, metrics_tab, reports_tab = st.tabs(
        ["Upload & Index", "Chat", "Retrieved Chunks", "Metrics", "Reports"]
    )

    with upload_tab:
        render_upload_section()
        rebuild_chunks()
        render_instruction_section()
        render_indexing_section()

        with st.expander("Inspect extracted text and chunks"):
            render_ingestion_summary()
            render_extracted_text_preview()
            render_chunk_preview()

    with chat_tab:
        instructions = st.session_state.get("custom_instruction", "Be concise and cite sources when available.")
        render_chat_section(instructions)

    with retrieved_tab:
        render_retrieved_chunks()

    with metrics_tab:
        render_metrics_section()

    with reports_tab:
        instructions = st.session_state.get("custom_instruction", "Be concise and cite sources when available.")
        render_report_section(instructions)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        configure_logging()
        LOGGER.exception("Unhandled application error: %s", error)
        st.error("The app hit an unexpected error. Please check storage/app.log for details.")
