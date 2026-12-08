# Testing Report

Date: 2026-12-08 · Python 3.12 · Clean virtual environment, dependencies
installed from `requirements-dev.txt`.

## Results
- **pytest: 23 passed, 0 failed** (`python -m pytest -q`)
- **Ruff: all checks passed** (`ruff check app tests scripts`)
- **Secret scan: clean** (no API keys, tokens or hardcoded passwords)
- **Startup + end-to-end demo: passed** — server started with Uvicorn,
  `/health` returned ok, `scripts/demo.py` indexed both sample documents,
  answered leave/refund questions with citations, and correctly refused an
  out-of-scope question.

## Coverage by area
| Area | What is tested |
|---|---|
| Chunking | normalization, sentence splitting, size/overlap, over-long sentences, invalid parameters |
| Ingestion/API | create/list/get/delete, deduplication, upload accept/reject, stats |
| RAG | cited grounded answer, refusal on weak/no evidence, conversation memory |
| Agent | routing, search/list/summarize tools, summary shortening |
| Evaluation | precision@k, recall@k, MRR maths and `/evaluate` endpoint |
| Security | API-key auth (missing/wrong/correct), invalid input rejection (422) |
| LLM mode | unreachable LLM endpoint falls back to extractive answers (no fake output) |

## Bugs found and fixed during development
1. Ruff B008 on the upload endpoint — switched to `Annotated[UploadFile, File(...)]`.
2. Demo script failed behind proxy environment variables — now uses
   `httpx.Client(trust_env=False)` for the local server.
3. Markdown heading markers (`#`) leaked into extracted answers — stripped
   during text normalization.

## Limitations
- No live LLM was tested (no API key available); the LLM path is covered by
  the failure-fallback test and shares the same evidence/citation contract.
- Docker image was not built in the development environment; the Dockerfile
  and compose file follow the same install/run commands verified locally.
- TF-IDF retrieval is lexical; semantic/synonym matching needs dense
  embeddings (planned behind the `VectorIndex` interface).
