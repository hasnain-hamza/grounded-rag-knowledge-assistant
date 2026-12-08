"""FastAPI application: ingestion, grounded query, agent, evaluation, UI."""

from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from . import __version__
from .agent import route, summarize_text
from .chunking import chunk_text, normalize_text
from .config import Settings
from .db import Database
from .evaluation import aggregate, retrieval_metrics
from .ingest import UnsupportedFileError, extract_text
from .models import AgentRequest, DocumentCreate, EvalRequest, QueryRequest
from .rag import answer_question
from .vector_store import VectorIndex

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static" / "index.html"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    db = Database(settings.database_path)
    index = VectorIndex()
    index.rebuild(db.all_chunks())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info("Indexed %s chunks", index.size)
        yield
        db.close()

    app = FastAPI(
        title="Grounded RAG Knowledge Assistant",
        version=__version__,
        description="Document ingestion, hybrid retrieval, cited answers, "
        "tool-using agent and retrieval evaluation.",
        lifespan=lifespan,
    )
    app.state.settings, app.state.db, app.state.index = settings, db, index

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        # Auth is opt-in: set API_KEY to require it on every data endpoint.
        if settings.api_key and not (
            x_api_key and secrets.compare_digest(x_api_key, settings.api_key)
        ):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    protected = [Depends(require_api_key)]

    @app.exception_handler(Exception)
    async def unhandled(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    def ingest(title: str, source: str, text: str) -> dict:
        cleaned = normalize_text(text)
        if len(cleaned) < 20:
            raise HTTPException(422, "Document text is too short (minimum 20 characters)")
        chunks = chunk_text(cleaned, settings.chunk_size, settings.chunk_overlap)
        document, created = db.add_document(title.strip(), source, cleaned, chunks)
        if created:
            index.rebuild(db.all_chunks())
        return {**document, "created": created}

    # -- public ----------------------------------------------------------
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> str:
        return STATIC.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "indexed_chunks": index.size,
                "llm_enabled": bool(settings.llm_api_key)}

    # -- documents -------------------------------------------------------
    @app.post("/documents", status_code=201, dependencies=protected)
    def create_document(payload: DocumentCreate) -> dict:
        return ingest(payload.title, payload.source, payload.text)

    @app.post("/documents/upload", status_code=201, dependencies=protected)
    async def upload_document(file: Annotated[UploadFile, File(...)]) -> dict:
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, f"File exceeds {settings.max_upload_bytes} bytes")
        try:
            text = extract_text(file.filename or "upload", data)
        except UnsupportedFileError as exc:
            raise HTTPException(415, str(exc)) from exc
        return ingest(Path(file.filename or "Untitled").stem, "upload", text)

    @app.get("/documents", dependencies=protected)
    def list_documents() -> list[dict]:
        return db.list_documents()

    @app.get("/documents/{document_id}", dependencies=protected)
    def get_document(document_id: str) -> dict:
        document = db.get_document(document_id)
        if not document:
            raise HTTPException(404, "Document not found")
        return {**document, "chunks": db.document_chunks(document_id)}

    @app.delete("/documents/{document_id}", dependencies=protected)
    def delete_document(document_id: str) -> dict:
        if not db.delete_document(document_id):
            raise HTTPException(404, "Document not found")
        index.rebuild(db.all_chunks())
        return {"deleted": document_id}

    # -- query / agent ---------------------------------------------------
    def run_query(question: str, top_k: int, conversation_id: str | None) -> dict:
        history = db.history(conversation_id) if conversation_id else []
        evidence = index.search(question, top_k=top_k)
        result = answer_question(settings, question, evidence, history)
        conversation_id = db.add_message(conversation_id, "user", question)
        db.add_message(conversation_id, "assistant", result["answer"])
        return {**result, "conversation_id": conversation_id}

    @app.post("/query", dependencies=protected)
    def query(payload: QueryRequest) -> dict:
        return run_query(payload.question, payload.top_k, payload.conversation_id)

    @app.post("/agent", dependencies=protected)
    def agent(payload: AgentRequest) -> dict:
        tool = route(payload.message)
        trace = [{"tool": tool, "input": payload.message}]
        if tool == "list_documents":
            docs = db.list_documents()
            answer = (
                "Indexed documents: " + ", ".join(d["title"] for d in docs)
                if docs else "No documents are indexed yet."
            )
            return {"answer": answer, "tool_trace": trace, "citations": [],
                    "documents": docs}
        if tool == "summarize_document":
            document = None
            if payload.document_id:
                document = db.get_document(payload.document_id)
            else:  # best-matching document for the request text
                hits = index.search(payload.message, top_k=1)
                if hits:
                    document = db.get_document(hits[0]["document_id"])
            if not document:
                raise HTTPException(404, "No document found to summarize")
            text = " ".join(c["text"] for c in db.document_chunks(document["id"]))
            return {
                "answer": summarize_text(text),
                "tool_trace": trace,
                "citations": [{"index": 1, "document_id": document["id"],
                               "title": document["title"]}],
                "document_id": document["id"],
            }
        result = run_query(payload.message, 5, payload.conversation_id)
        return {**result, "tool_trace": trace}

    # -- evaluation / stats ----------------------------------------------
    @app.post("/evaluate", dependencies=protected)
    def evaluate(payload: EvalRequest) -> dict:
        per_case = []
        for case in payload.cases:
            hits = index.search(case.question, top_k=payload.k)
            retrieved_doc_ids = list(dict.fromkeys(h["document_id"] for h in hits))
            metrics = retrieval_metrics(
                retrieved_doc_ids, case.relevant_document_ids, payload.k
            )
            per_case.append({"question": case.question,
                             "retrieved_document_ids": retrieved_doc_ids, **metrics})
        return {"k": payload.k, "summary": aggregate(per_case), "cases": per_case}

    @app.get("/stats", dependencies=protected)
    def stats() -> dict:
        return {**db.stats(), "indexed_chunks": index.size,
                "llm_enabled": bool(settings.llm_api_key)}

    return app


app = create_app()
