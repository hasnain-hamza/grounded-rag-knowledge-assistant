"""TF-IDF vector index over stored chunks.

Why TF-IDF instead of a hosted embedding model? It runs offline with no API
key, is deterministic (so tests and evaluation are reproducible), and is a
strong lexical baseline. The ``VectorIndex`` interface is intentionally small
so a dense embedder (sentence-transformers, OpenAI, pgvector, Qdrant) can be
swapped in behind ``rebuild``/``search`` without touching the RAG layer.
Hybrid scoring adds a small exact-phrase bonus on top of cosine similarity.
"""

from __future__ import annotations

import re
import threading

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


class VectorIndex:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._chunks: list[dict] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None

    def rebuild(self, chunks: list[dict]) -> None:
        with self._lock:
            self._chunks = list(chunks)
            if not chunks:
                self._vectorizer, self._matrix = None, None
                return
            self._vectorizer = TfidfVectorizer(
                lowercase=True, stop_words="english", ngram_range=(1, 2),
                sublinear_tf=True, min_df=1,
            )
            self._matrix = self._vectorizer.fit_transform(
                [c["text"] for c in self._chunks]
            )

    @property
    def size(self) -> int:
        return len(self._chunks)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return up to top_k chunks with a relevance score in [0, 1]."""
        with self._lock:
            if self._vectorizer is None or self._matrix is None or not query.strip():
                return []
            query_vec = self._vectorizer.transform([query])
            scores = cosine_similarity(query_vec, self._matrix).flatten()
            query_tokens = _tokens(query)
            phrase = query.strip().lower()
            results = []
            for idx, score in enumerate(scores):
                if score <= 0:
                    continue
                chunk = self._chunks[idx]
                # Hybrid bonus: exact phrase and query-term coverage.
                bonus = 0.0
                if len(phrase) > 12 and phrase in chunk["text"].lower():
                    bonus += 0.05
                if query_tokens:
                    coverage = len(query_tokens & _tokens(chunk["text"])) / len(
                        query_tokens
                    )
                    bonus += 0.05 * coverage
                results.append({**chunk, "score": round(min(1.0, float(score) + bonus), 4)})
            results.sort(key=lambda r: r["score"], reverse=True)
            return results[:top_k]
