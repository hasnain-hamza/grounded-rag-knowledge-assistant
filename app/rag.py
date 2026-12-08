"""Grounded answer generation over retrieved evidence.

Two generation modes, both grounded in the same retrieved chunks:
- extractive (default, offline): selects the most query-relevant sentences
  from the evidence and cites each one. Nothing is invented.
- llm (when LLM_API_KEY is set): an OpenAI-compatible chat model synthesises
  an answer from the numbered evidence only; any failure falls back to
  extractive mode instead of failing the request.

If retrieval confidence is below ``min_relevance`` the system refuses rather
than guessing -- the main hallucination guardrail.
"""

from __future__ import annotations

import logging
import re

import httpx

from .chunking import split_sentences
from .config import Settings

logger = logging.getLogger(__name__)
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "is", "are", "what", "how", "why", "when", "where",
    "who", "does", "do", "in", "on", "of", "to", "for", "and", "or",
}


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD.findall(text.lower()) if t not in _STOP and len(t) > 2}


def extractive_answer(question: str, evidence: list[dict], max_sentences: int = 4) -> str:
    query_tokens = _content_tokens(question)
    scored: list[tuple[float, int, str]] = []
    for cite_no, chunk in enumerate(evidence, start=1):
        for sentence in split_sentences(chunk["text"]):
            overlap = len(query_tokens & _content_tokens(sentence))
            if overlap:
                scored.append((overlap + chunk["score"], cite_no, sentence))
    if not scored:  # evidence exists but no sentence overlaps: quote the top chunk
        first = split_sentences(evidence[0]["text"])
        return f"{first[0]} [1]" if first else evidence[0]["text"][:300] + " [1]"
    scored.sort(key=lambda item: item[0], reverse=True)
    chosen, seen = [], set()
    for _, cite_no, sentence in scored:
        key = sentence.lower()[:80]
        if key in seen:
            continue
        seen.add(key)
        chosen.append(f"{sentence} [{cite_no}]")
        if len(chosen) >= max_sentences:
            break
    return " ".join(chosen)


def llm_answer(settings: Settings, question: str, evidence: list[dict],
               history: list[dict]) -> str | None:
    context = "\n\n".join(
        f"[{i}] ({c['title']}) {c['text']}" for i, c in enumerate(evidence, start=1)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "Answer only from the numbered evidence. Cite every claim like [1]. "
                "If the evidence does not answer the question, say so plainly. "
                "Never invent facts, numbers or sources."
            ),
        },
        *history[-4:],
        {"role": "user", "content": f"Evidence:\n{context}\n\nQuestion: {question}"},
    ]
    try:
        response = httpx.post(
            f"{settings.llm_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
            json={"model": settings.llm_model, "messages": messages, "temperature": 0.1},
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:  # network, auth, malformed payload -> fall back
        logger.warning("LLM generation failed, using extractive mode: %s", exc)
        return None


def answer_question(settings: Settings, question: str, evidence: list[dict],
                    history: list[dict] | None = None) -> dict:
    history = history or []
    citations = [
        {
            "index": i,
            "document_id": c["document_id"],
            "title": c["title"],
            "chunk_id": c["id"],
            "score": c["score"],
            "excerpt": c["text"][:280],
        }
        for i, c in enumerate(evidence, start=1)
    ]
    top_score = evidence[0]["score"] if evidence else 0.0
    if not evidence or top_score < settings.min_relevance:
        return {
            "answer": (
                "I don't have enough evidence in the indexed documents to answer "
                "that reliably. Try adding a relevant document or rephrasing."
            ),
            "citations": [],
            "confidence": round(top_score, 4),
            "grounded": False,
            "mode": "refusal",
        }
    if settings.llm_api_key:
        generated = llm_answer(settings, question, evidence, history)
        if generated:
            return {
                "answer": generated, "citations": citations,
                "confidence": round(top_score, 4), "grounded": True, "mode": "llm",
            }
    return {
        "answer": extractive_answer(question, evidence),
        "citations": citations,
        "confidence": round(top_score, 4),
        "grounded": True,
        "mode": "extractive",
    }
