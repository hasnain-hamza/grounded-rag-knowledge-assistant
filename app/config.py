"""Environment-based configuration. Secrets are read from the environment only."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    database_path: Path = Path(os.getenv("DATABASE_PATH", "data/knowledge.db"))
    api_key: str | None = os.getenv("API_KEY") or None
    # Optional OpenAI-compatible LLM (OpenAI, Groq, Together, local servers...).
    # Without a key the system answers extractively from retrieved evidence.
    llm_api_key: str | None = os.getenv("LLM_API_KEY") or None
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    min_relevance: float = float(os.getenv("MIN_RELEVANCE", "0.08"))
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            database_path=Path(os.getenv("DATABASE_PATH", "data/knowledge.db")),
            api_key=os.getenv("API_KEY") or None,
            llm_api_key=os.getenv("LLM_API_KEY") or None,
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            chunk_size=int(os.getenv("CHUNK_SIZE", "900")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
            min_relevance=float(os.getenv("MIN_RELEVANCE", "0.08")),
            max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024))),
        )
