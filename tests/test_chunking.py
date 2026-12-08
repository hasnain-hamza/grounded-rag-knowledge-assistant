import pytest

from app.chunking import chunk_text, normalize_text, split_sentences


def test_normalize_collapses_whitespace():
    assert normalize_text("a  b\r\n\r\n\r\nc") == "a b\n\nc"


def test_split_sentences():
    assert split_sentences("One here. Two there! Three?") == [
        "One here.", "Two there!", "Three?",
    ]


def test_empty_text_gives_no_chunks():
    assert chunk_text("   ") == []


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} explains topic {i} in detail." for i in range(40))
    chunks = chunk_text(text, chunk_size=300, overlap=80)
    assert len(chunks) > 3
    assert all(len(c) <= 380 for c in chunks)  # overlap seed + one sentence
    assert "Sentence number 0" in chunks[0]


def test_overlong_sentence_is_hard_split():
    chunks = chunk_text("word " * 400, chunk_size=200, overlap=0)
    assert len(chunks) > 5


def test_invalid_chunk_parameters():
    with pytest.raises(ValueError):
        chunk_text("hello world, this is text", chunk_size=50)
    with pytest.raises(ValueError):
        chunk_text("hello world, this is text", chunk_size=200, overlap=200)
