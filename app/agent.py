"""A small tool-using agent: routes a request to a tool and traces the call.

Tools: search_documents (grounded Q&A), summarize_document, list_documents.
Routing is deterministic intent matching, which keeps behaviour testable;
the trace makes every tool decision auditable in the API response.
"""

from __future__ import annotations

import re

from .chunking import split_sentences

_SUMMARIZE = re.compile(r"\b(summari[sz]e|summary|overview|tl;?dr)\b", re.I)
_LIST = re.compile(r"\b(list|show|which|what documents|available documents)\b", re.I)


def summarize_text(text: str, max_sentences: int = 5) -> str:
    """Extractive summary: sentences ranked by term frequency in the document."""
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return " ".join(sentences)
    freq: dict[str, int] = {}
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) > 3:
            freq[word] = freq.get(word, 0) + 1
    ranked = sorted(
        enumerate(sentences),
        key=lambda pair: sum(freq.get(w, 0) for w in re.findall(r"[a-z0-9]+", pair[1].lower())),
        reverse=True,
    )[:max_sentences]
    return " ".join(sentence for _, sentence in sorted(ranked))


def route(message: str) -> str:
    if _SUMMARIZE.search(message):
        return "summarize_document"
    if _LIST.search(message) and "document" in message.lower():
        return "list_documents"
    return "search_documents"
