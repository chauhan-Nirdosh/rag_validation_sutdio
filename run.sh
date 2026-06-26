#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "Virtual environment not found. Run: python3 -m venv .venv" >&2
  exit 1
fi

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example. Add OPENAI_API_KEY before using chat generation."
fi

exec .venv/bin/python -m streamlit run app.py   --server.address 127.0.0.1   --server.port "${PORT:-8501}"   --server.headless true
