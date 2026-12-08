"""SQLite persistence for documents, chunks and conversations.

SQLite is the zero-config default so the project runs anywhere. The schema is
plain relational SQL and ports directly to PostgreSQL; only the connection
layer would change.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'text',
    content_hash TEXT NOT NULL UNIQUE,
    char_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Database:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if self.path.parent != Path(""):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- documents -------------------------------------------------------
    def add_document(
        self, title: str, source: str, text: str, chunks: list[str]
    ) -> tuple[dict, bool]:
        """Insert a document. Returns (document, created); dedupes by hash."""
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM documents WHERE content_hash = ?", (digest,)
            ).fetchone()
            if existing:
                return dict(existing), False
            doc_id = uuid.uuid4().hex[:16]
            self._conn.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
                (doc_id, title, source, digest, len(text), len(chunks), _now()),
            )
            self._conn.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                [
                    (f"{doc_id}-{i}", doc_id, i, chunk)
                    for i, chunk in enumerate(chunks)
                ],
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM documents WHERE id = ?", (doc_id,)
            ).fetchone()
            return dict(row), True

    def list_documents(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM documents ORDER BY created_at, title"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_document(self, document_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        return dict(row) if row else None

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM documents WHERE id = ?", (document_id,)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def all_chunks(self) -> list[dict]:
        rows = self._conn.execute(
            """SELECT c.id, c.document_id, c.position, c.text, d.title
               FROM chunks c JOIN documents d ON d.id = c.document_id
               ORDER BY d.created_at, c.position"""
        ).fetchall()
        return [dict(r) for r in rows]

    def document_chunks(self, document_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM chunks WHERE document_id = ? ORDER BY position",
            (document_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # -- conversations ---------------------------------------------------
    def add_message(self, conversation_id: str | None, role: str, content: str) -> str:
        with self._lock:
            if not conversation_id or not self._conn.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone():
                conversation_id = uuid.uuid4().hex[:16]
                self._conn.execute(
                    "INSERT INTO conversations VALUES (?, ?)", (conversation_id, _now())
                )
            self._conn.execute(
                "INSERT INTO messages VALUES (?, ?, ?, ?, ?)",
                (uuid.uuid4().hex, conversation_id, role, content, _now()),
            )
            self._conn.commit()
            return conversation_id

    def history(self, conversation_id: str, limit: int = 6) -> list[dict]:
        rows = self._conn.execute(
            """SELECT role, content FROM messages WHERE conversation_id = ?
               ORDER BY created_at DESC, rowid DESC LIMIT ?""",
            (conversation_id, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def stats(self) -> dict:
        def count(table: str) -> int:
            return self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

        return {
            "documents": count("documents"),
            "chunks": count("chunks"),
            "conversations": count("conversations"),
            "messages": count("messages"),
        }
