# Local RAG Validation Chatbot Studio

A local Streamlit app for validating Retrieval-Augmented Generation behavior. The studio stores uploaded documents, extracted text, vector data, reports, and logs on your machine while using OpenRouter or OpenAI only for answer generation.

## What It Does

- Upload and index PDF, DOCX, XLSX, PPTX, PNG, JPG, and JPEG files.
- Extract text locally, with optional OCR through Tesseract.
- Chunk documents with configurable size and overlap.
- Build local embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Store vectors in a persistent local ChromaDB database.
- Ask grounded questions with source citations and supporting chunks.
- Review local credibility metrics and unsupported-claim checks.
- Export session history and reports as JSON, CSV, and HTML.

## Project Layout

```text
rag_validation_studio/
|-- app.py
|-- config.py
|-- healthcheck.py
|-- requirements.txt
|-- requirements.lock
|-- README.md
|-- .env.example
|-- .streamlit/
|   `-- config.toml
|-- modules/
|   |-- document_loader.py
|   |-- chunker.py
|   |-- embeddings.py
|   |-- vector_store.py
|   |-- retriever.py
|   |-- prompt_builder.py
|   |-- llm_client.py
|   |-- evaluator.py
|   `-- report_generator.py
`-- storage/
    |-- uploads/
    |-- extracted_text/
    |-- page_images/
    |-- chroma_db/
    `-- reports/
```

## Requirements

- Python 3.10 or newer.
- An OpenRouter API key or an OpenAI API key.
- Internet access for the first dependency install.
- Internet access the first time the embedding model is downloaded from Hugging Face.
- Optional: Tesseract OCR for extracting text from image-only files.

## Setup On Windows PowerShell

Run these commands from the project folder:

```powershell
python -m venv .venv_win
.\.venv_win\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and add your real API key. For OpenRouter:

```text
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=openai/gpt-4o-mini
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_HTTP_REFERER=http://127.0.0.1:8501
OPENROUTER_APP_TITLE=Local RAG Validation Chatbot Studio
```

Start the app:

```powershell
.\.venv_win\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open:

```text
http://127.0.0.1:8501
```

## Setup On macOS Or Linux

Run these commands from the project folder:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and add your real API key, then start the app:

```bash
./.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

If you are on a Unix-like system, you can also use the included launcher:

```bash
./run.sh
```

## Health Checks

Before sharing or deploying changes, run:

Windows PowerShell:

```powershell
.\.venv_win\Scripts\python.exe healthcheck.py
.\.venv_win\Scripts\python.exe -m py_compile app.py config.py healthcheck.py modules\document_loader.py modules\chunker.py modules\embeddings.py modules\vector_store.py modules\retriever.py modules\prompt_builder.py modules\llm_client.py modules\evaluator.py modules\report_generator.py
```

macOS or Linux:

```bash
./.venv/bin/python healthcheck.py
./.venv/bin/python -m py_compile app.py config.py healthcheck.py modules/*.py
```

For reproducible installs, use the lock file instead of `requirements.txt`:

```powershell
.\.venv_win\Scripts\python.exe -m pip install -r requirements.lock
```

```bash
./.venv/bin/python -m pip install -r requirements.lock
```

## OCR Setup

The Python dependency `pytesseract` is included, but image OCR also requires the Tesseract application.

Windows:

1. Install Tesseract OCR.
2. Add the Tesseract install folder to your `PATH`.
3. Confirm it works:

```powershell
tesseract --version
```

macOS:

```bash
brew install tesseract
tesseract --version
```

Ubuntu or Debian:

```bash
sudo apt-get install tesseract-ocr
tesseract --version
```

## Typical Workflow

1. Start the app and open `http://127.0.0.1:8501`.
2. Upload supported files in the Upload & Index tab.
3. Review extracted text and generated chunks.
4. Click Index Documents to create embeddings and store chunks in ChromaDB.
5. Ask questions in the Chat tab.
6. Review citations, supporting chunks, metrics, and unsupported claims.
7. Generate JSON, CSV, or HTML reports in the Reports tab.

## Local Data And Security

Never commit `.env`, API keys, uploaded documents, extracted text, ChromaDB files, reports, logs, model caches, or local virtual environments. These files can contain secrets or private document content.

The repository `.gitignore` is configured to keep these local-only files out of version control:

- `.env` and other local environment files.
- Streamlit secrets.
- Python virtual environments, including `.venv/` and `.venv_win/`.
- Uploaded files and extracted document text under `storage/`.
- ChromaDB databases and generated reports.
- Application logs and Streamlit debug logs.
- Local model caches such as Hugging Face and Torch caches.
- Common key, certificate, database, archive, and temporary files.

Keep `.env.example` committed because it contains placeholders only.

## Troubleshooting

Missing provider API key:
Make sure `.env` exists in the project folder and contains the correct key for `LLM_PROVIDER`. Restart Streamlit after editing `.env`.

Browser says connection refused:
The Streamlit process is not running. Start it again with the command for your operating system and check `streamlit.err.log` if it exits.

Port already in use:
Start on another port:

```powershell
.\.venv_win\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

Invalid provider key:
Create a fresh key, update `.env`, and restart the app.

Embedding model download issue:
The first indexing or metric run downloads `sentence-transformers/all-MiniLM-L6-v2`. Check your internet connection and try again. Later runs can use the local cache.

ChromaDB issue:
Check `storage/app.log` for the exact error. If the local collection is corrupted and you do not need the old index, stop the app, move or delete `storage/chroma_db/`, then re-index documents.

OCR issue:
Install the Tesseract application, not only the Python package. Confirm `tesseract --version` works in your terminal.

File extraction issue:
Confirm the file extension is supported and that the file is not empty, password-protected, corrupted, or image-only without OCR support.

## Notes

- No Docker is required.
- No external database server is required.
- Uploaded files, extracted text, ChromaDB data, reports, and logs stay local.
- Credibility metrics are calculated locally.
- Custom instructions can control style, but they cannot override document grounding or prompt-injection protections.
