"""API request/response schemas with validation."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=20, max_length=500_000)
    source: str = Field(default="text", max_length=100)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    conversation_id: str | None = None


class AgentRequest(BaseModel):
    message: str = Field(min_length=3, max_length=2000)
    document_id: str | None = None
    conversation_id: str | None = None


class EvalCase(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    relevant_document_ids: list[str] = Field(min_length=1)


class EvalRequest(BaseModel):
    cases: list[EvalCase] = Field(min_length=1, max_length=100)
    k: int = Field(default=5, ge=1, le=20)
