# Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | AI ecosystem, readability |
| API | FastAPI + Uvicorn | Typed, async-ready, automatic OpenAPI docs |
| Validation | Pydantic v2 | Strict request schemas |
| Retrieval | scikit-learn TF-IDF + cosine | Offline, deterministic, no key required |
| PDF parsing | pypdf | Pure-Python extraction |
| Database | SQLite (PostgreSQL-portable schema) | Zero-config, transactional |
| LLM (optional) | Any OpenAI-compatible API via httpx | Vendor-neutral synthesis |
| Frontend | Static HTML/JS served by FastAPI | No build step, responsive |
| Tests | pytest + FastAPI TestClient | Unit, API, integration, security |
| Lint | Ruff | Fast, strict defaults |
| Deployment | Docker + docker-compose | Reproducible runtime, healthcheck |
| CI | GitHub Actions | Lint + full test suite on push/PR |
