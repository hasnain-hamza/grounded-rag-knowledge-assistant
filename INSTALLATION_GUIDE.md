# Installation Guide

## Requirements
Python 3.11+ (or Docker). No API key is required.

## Local
```bash
git clone <repository-url>
cd grounded-rag-knowledge-assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000 (UI) or http://127.0.0.1:8000/docs (API).
Demo against the running server: `python scripts/demo.py`.

## Docker
```bash
docker compose up --build
```

## Optional LLM synthesis
```bash
export LLM_API_KEY=...            # OpenAI, Groq, or any compatible API
export LLM_BASE_URL=https://api.openai.com/v1
export LLM_MODEL=gpt-4o-mini
uvicorn app.main:app
```

## Optional API-key auth
```bash
export API_KEY=choose-a-strong-secret
```

## Tests
```bash
pip install -r requirements-dev.txt
python -m pytest -q
ruff check app tests scripts
```

## Troubleshooting
- Port in use: `uvicorn app.main:app --port 8001`
- Answers refuse: index a relevant document first, or lower `MIN_RELEVANCE`.
- Scanned PDF with no text layer: OCR is not included; upload a text PDF.
