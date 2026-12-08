# Grounded RAG Knowledge Assistant

A production-style Retrieval-Augmented Generation (RAG) system that answers
questions **only from your documents**, cites every claim, and refuses when the
evidence is too weak — instead of hallucinating.

Built as an AI Engineering portfolio project: document ingestion (text /
Markdown / PDF), sentence-aware chunking, hybrid TF-IDF vector retrieval,
grounded extractive answers with an optional OpenAI-compatible LLM synthesis
mode, a tool-using agent, conversation memory, retrieval evaluation
(precision@k / recall@k / MRR), optional API-key auth, Docker, and CI.

## Problem and solution

Teams bury answers in handbooks, policies and support docs. Generic chatbots
invent plausible answers. This system indexes your documents, retrieves the
most relevant chunks, and answers strictly from that evidence with numbered
citations like `[1]` — or says it does not have enough evidence.

## Key features

- **Ingestion**: JSON text, or `.txt` / `.md` / `.pdf` upload (size-limited, type-checked, deduplicated by content hash)
- **Chunking**: sentence-aware splitting with overlap so answers spanning boundaries stay retrievable
- **Retrieval**: TF-IDF vectors (unigrams + bigrams, sublinear TF) with cosine similarity plus exact-phrase / term-coverage hybrid bonus — fully offline, no API key needed, deterministic for testing
- **Grounded generation**: extractive cited answers by default; optional LLM synthesis (any OpenAI-compatible API) constrained to the numbered evidence, with automatic fallback
- **Hallucination guardrail**: relevance threshold → explicit refusal, `grounded: false`
- **Agent**: routes requests to `search_documents`, `summarize_document` or `list_documents` tools and returns an auditable tool trace
- **Memory**: conversations and messages persisted in SQLite
- **Evaluation**: `POST /evaluate` reports precision@k, recall@k and MRR against labelled cases
- **Security**: optional `X-API-Key` auth (constant-time compare), input validation, upload limits, secrets only from environment variables
- **Ops**: FastAPI + OpenAPI docs, health endpoint, Dockerfile, docker-compose, GitHub Actions CI, 23 automated tests

## Architecture

```mermaid
flowchart LR
    UI[Web UI] --> API[FastAPI]
    API --> ING[Ingestion<br/>txt/md/pdf]
    ING --> CH[Sentence chunker]
    CH --> DB[(SQLite<br/>documents, chunks,<br/>conversations)]
    DB --> IDX[TF-IDF vector index]
    API --> AG[Agent router]
    AG --> RET[Hybrid retrieval]
    IDX --> RET
    RET --> GEN[Grounded generation<br/>extractive or LLM]
    GEN --> ANS[Cited answer<br/>or refusal]
    API --> EV[Evaluation<br/>P@k / R@k / MRR]
```

See [PROJECT_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md) for component
responsibilities, schema and design trade-offs.

## Technology stack

Python 3.11+ · FastAPI · Pydantic · scikit-learn · NumPy · pypdf · SQLite ·
httpx · pytest · Ruff · Docker · GitHub Actions. Details in
[TECH_STACK.md](TECH_STACK.md).

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the UI, or http://127.0.0.1:8000/docs for the
interactive API. Then run the end-to-end demo in a second terminal:

```bash
python scripts/demo.py
```

Docker alternative: `docker compose up --build`.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_PATH` | `data/knowledge.db` | SQLite database location |
| `API_KEY` | unset | If set, required as `X-API-Key` on data endpoints |
| `LLM_API_KEY` | unset | Enables LLM synthesis (OpenAI-compatible) |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | LLM endpoint |
| `LLM_MODEL` | `gpt-4o-mini` | LLM model name |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `900` / `150` | Chunking parameters |
| `MIN_RELEVANCE` | `0.08` | Refusal threshold for retrieval confidence |
| `MAX_UPLOAD_BYTES` | `5242880` | Upload size limit |

Copy `.env.example` for reference. Never commit real secrets.

## API examples

```bash
# Index a document
curl -X POST localhost:8000/documents -H 'Content-Type: application/json' \
  -d '{"title":"Refund Policy","text":"Customers may request a full refund within 30 days of purchase. Refunds go to the original payment method."}'

# Ask a grounded question
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"Within how many days can I request a refund?"}'
# -> {"answer":"Customers may request a full refund within 30 days of purchase. [1]",
#     "citations":[{"index":1,"title":"Refund Policy","score":0.42,...}],
#     "grounded":true,"mode":"extractive","conversation_id":"..."}

# Agent (summarize / list / search, with tool trace)
curl -X POST localhost:8000/agent -H 'Content-Type: application/json' \
  -d '{"message":"Summarize the refund policy"}'
```

Full reference: [API_DOCUMENTATION.md](API_DOCUMENTATION.md).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
ruff check app tests scripts
```

23 tests cover chunking, ingestion, deduplication, cited answers, refusal on
weak evidence, conversation memory, agent routing, evaluation maths, API-key
auth, invalid inputs, uploads, and LLM-failure fallback. See
[TESTING_REPORT.md](TESTING_REPORT.md).

## Future improvements

- Dense embeddings (sentence-transformers / pgvector / Qdrant) behind the
  existing `VectorIndex` interface, with hybrid dense + lexical fusion
- Cross-encoder reranking and per-tenant document isolation
- Streaming answers, OCR for scanned PDFs, and a React frontend
- Scheduled re-indexing and answer-quality feedback loop

## License

MIT — see [LICENSE](LICENSE).
