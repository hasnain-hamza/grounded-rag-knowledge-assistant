# Project Architecture

## Problem
Answers are buried in internal documents; generic chatbots hallucinate.
## Solution
Index documents, retrieve evidence, answer only from that evidence with
citations, and refuse when retrieval confidence is low.

## Components
| Component | File | Responsibility |
|---|---|---|
| API + UI | `app/main.py`, `app/static/index.html` | HTTP endpoints, auth, error handling, web UI |
| Config | `app/config.py` | Environment variables and secrets |
| Ingestion | `app/ingest.py` | `.txt/.md/.pdf` text extraction, type checks |
| Chunking | `app/chunking.py` | Sentence-aware chunks with overlap |
| Persistence | `app/db.py` | SQLite: documents, chunks, conversations, messages |
| Vector index | `app/vector_store.py` | TF-IDF vectors, hybrid scoring, top-k search |
| Generation | `app/rag.py` | Extractive cited answers, optional LLM synthesis, refusal |
| Agent | `app/agent.py` | Tool routing (search / summarize / list), extractive summary |
| Evaluation | `app/evaluation.py` | Precision@k, recall@k, MRR |
| Schemas | `app/models.py` | Pydantic validation for every request |

## AI pipeline
1. Extract text → normalize → sentence-aware chunking (900 chars, 150 overlap).
2. Store chunks in SQLite; rebuild the TF-IDF index (1–2 grams, sublinear TF).
3. Query → cosine similarity + exact-phrase/term-coverage bonus → top-k evidence.
4. If top score < `MIN_RELEVANCE`, refuse (`grounded: false`).
5. Otherwise generate: extractive sentence selection with `[n]` citations, or
   LLM synthesis constrained to numbered evidence (fallback to extractive).
6. Persist user/assistant messages for conversation memory.

## Database schema
- `documents(id, title, source, content_hash UNIQUE, char_count, chunk_count, created_at)`
- `chunks(id, document_id FK CASCADE, position, text)`
- `conversations(id, created_at)`
- `messages(id, conversation_id FK CASCADE, role, content, created_at)`

SQLite is the zero-config default; the schema is standard relational SQL and
ports to PostgreSQL by changing only the connection layer in `app/db.py`.

## Design trade-offs
- **TF-IDF vs dense embeddings**: TF-IDF runs offline with no API key, is
  deterministic (reproducible tests/evaluation) and is a strong lexical
  baseline. `VectorIndex` exposes only `rebuild`/`search`, so dense embeddings
  (sentence-transformers, pgvector, Qdrant) can replace it without touching
  the RAG layer. Weakness: synonym/semantic matching — noted as future work.
- **Extractive default**: guarantees every sentence comes from evidence.
  LLM mode improves fluency but is optional and evidence-constrained.
- **Deterministic agent routing**: testable and auditable via tool traces;
  an LLM planner can replace `route()` later.

## Security and error handling
Secrets only from environment variables; optional API-key auth with
constant-time comparison; upload size/type limits; Pydantic validation on all
inputs; deduplication by SHA-256 content hash; generic 500 responses with
server-side logging; LLM failures degrade to extractive mode, never fake data.
