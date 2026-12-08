# API Documentation

Base URL: `http://127.0.0.1:8000` · Interactive docs: `/docs`
If `API_KEY` is set, send `X-API-Key: <key>` on every endpoint except `/` and `/health`.

| Method | Path | Description |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/health` | Status, version, indexed chunks, LLM enabled |
| POST | `/documents` | Index text: `{title, text, source?}` → 201, `created:false` if duplicate |
| POST | `/documents/upload` | Multipart `.txt/.md/.pdf` upload → 201; 413 too large, 415 bad type |
| GET | `/documents` | List documents |
| GET | `/documents/{id}` | Document + its chunks; 404 if missing |
| DELETE | `/documents/{id}` | Delete document and chunks, rebuild index |
| POST | `/query` | `{question, top_k?, conversation_id?}` → cited answer or refusal |
| POST | `/agent` | `{message, document_id?, conversation_id?}` → answer + `tool_trace` |
| POST | `/evaluate` | `{cases:[{question, relevant_document_ids}], k}` → P@k/R@k/MRR |
| GET | `/stats` | Document/chunk/conversation/message counts |

## Query response
```json
{
  "answer": "Customers may request a full refund within 30 days of purchase. [1]",
  "citations": [{"index": 1, "document_id": "...", "title": "Refund Policy",
                 "chunk_id": "...-0", "score": 0.42, "excerpt": "..."}],
  "confidence": 0.42,
  "grounded": true,
  "mode": "extractive",
  "conversation_id": "..."
}
```
`mode` is `extractive`, `llm`, or `refusal` (weak evidence, `grounded:false`).

## Errors
422 validation · 401 bad/missing API key · 404 missing document ·
413 upload too large · 415 unsupported file · 500 generic internal error.
