"""Lightweight production sanity checks for the local RAG studio."""

from __future__ import annotations

import importlib
from pathlib import Path

from config import ensure_storage_directories

REQUIRED_MODULES = [
    "streamlit",
    "openai",
    "chromadb",
    "sentence_transformers",
    "fitz",
    "docx",
    "openpyxl",
    "pptx",
    "PIL",
    "pytesseract",
    "pandas",
]


def main() -> None:
    """Verify imports and local writable directories."""

    for module_name in REQUIRED_MODULES:
        importlib.import_module(module_name)

    ensure_storage_directories()
    for directory in ["storage/uploads", "storage/chroma_db", "storage/extracted_text", "storage/reports"]:
        path = Path(directory)
        if not path.exists() or not path.is_dir():
            raise RuntimeError(f"Missing storage directory: {path}")

    print("Healthcheck passed.")


if __name__ == "__main__":
    main()
