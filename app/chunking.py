"""Sentence-aware text chunking with overlap."""

from __future__ import annotations

import re

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])|\n{2,}")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\x00", " ")
    text = re.sub(r"(?m)^#{1,6}\s+", "", text)  # markdown heading markers
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE.split(normalize_text(text)) if p.strip()]
    return parts


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Split text into chunks of at most ~chunk_size chars, on sentence bounds.

    Overlap carries trailing sentences into the next chunk so an answer that
    straddles a boundary is still retrievable. A single over-long sentence is
    hard-split as a last resort.
    """
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    cleaned = normalize_text(text)
    if not cleaned:
        return []

    units: list[str] = []
    for sentence in split_sentences(cleaned):
        while len(sentence) > chunk_size:
            units.append(sentence[:chunk_size].strip())
            sentence = sentence[chunk_size:].strip()
        if sentence:
            units.append(sentence)

    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for unit in units:
        extra = len(unit) + (1 if current else 0)
        if current and length + extra > chunk_size:
            chunks.append(" ".join(current))
            # Seed the next chunk with trailing units up to the overlap budget.
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
            current, length = tail, tail_len
            extra = len(unit) + (1 if current else 0)
        current.append(unit)
        length += extra
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if c.strip()]
