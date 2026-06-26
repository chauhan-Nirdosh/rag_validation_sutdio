"""Application configuration for the RAG Validation Chatbot Studio.

This file keeps paths and display settings in one place so beginners can
change the project without hunting through the Streamlit app.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs) -> bool:
        """Fallback when python-dotenv is not installed yet."""

        return False


APP_NAME = "Local RAG Validation Chatbot Studio"
APP_VERSION = "0.1.0"
APP_DESCRIPTION = "A local Streamlit workspace for validating RAG chatbot behavior."

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

STORAGE_DIR = BASE_DIR / "storage"
UPLOAD_DIR = STORAGE_DIR / "uploads"
CHROMA_DB_DIR = STORAGE_DIR / "chroma_db"
EXTRACTED_TEXT_DIR = STORAGE_DIR / "extracted_text"
REPORTS_DIR = STORAGE_DIR / "reports"
PAGE_IMAGES_DIR = STORAGE_DIR / "page_images"
LOG_FILE = STORAGE_DIR / "app.log"

SUPPORTED_UPLOAD_TYPES = ["pdf", "docx", "xlsx", "pptx", "png", "jpg", "jpeg"]
MAX_UPLOAD_SIZE_MB = 200
MAX_QUESTION_LENGTH = 4000
OPENAI_TIMEOUT_SECONDS = 60
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_COLLECTION_NAME = "rag_validation_chunks"
TOP_K = 5
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openrouter").strip().lower()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
LLM_MODEL = os.getenv("LLM_MODEL", OPENROUTER_MODEL if LLM_PROVIDER == "openrouter" else OPENAI_MODEL)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_HTTP_REFERER = os.getenv("OPENROUTER_HTTP_REFERER", "http://127.0.0.1:8501")
OPENROUTER_APP_TITLE = os.getenv("OPENROUTER_APP_TITLE", APP_NAME)


def ensure_storage_directories() -> None:
    """Create local storage folders if they do not already exist."""

    for directory in [UPLOAD_DIR, CHROMA_DB_DIR, EXTRACTED_TEXT_DIR, REPORTS_DIR, PAGE_IMAGES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
