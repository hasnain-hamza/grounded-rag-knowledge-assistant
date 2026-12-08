from tests.conftest import REFUND


def test_health_and_home(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    home = client.get("/")
    assert home.status_code == 200
    assert "Grounded RAG" in home.text


def test_create_list_get_delete_document(client, seeded):
    docs = client.get("/documents").json()
    assert {d["title"] for d in docs} == {"Refund Policy", "Shipping Guide"}
    doc_id = seeded["refund"]["id"]
    detail = client.get(f"/documents/{doc_id}").json()
    assert detail["chunks"] and "refund" in detail["chunks"][0]["text"].lower()
    assert client.delete(f"/documents/{doc_id}").status_code == 200
    assert client.get(f"/documents/{doc_id}").status_code == 404
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_duplicate_document_is_deduped(client):
    first = client.post("/documents", json={"title": "A", "text": REFUND}).json()
    second = client.post("/documents", json={"title": "B", "text": REFUND}).json()
    assert first["created"] is True
    assert second["created"] is False
    assert first["id"] == second["id"]


def test_query_returns_cited_grounded_answer(client, seeded):
    result = client.post(
        "/query", json={"question": "Within how many days can I request a refund?"}
    ).json()
    assert result["grounded"] is True
    assert result["mode"] == "extractive"
    assert "30 days" in result["answer"]
    assert "[1]" in result["answer"]
    assert result["citations"][0]["title"] == "Refund Policy"
    assert result["conversation_id"]


def test_query_refuses_without_evidence(client, seeded):
    result = client.post(
        "/query", json={"question": "What is the capital city of Mars colony?"}
    ).json()
    assert result["grounded"] is False
    assert result["mode"] == "refusal"
    assert result["citations"] == []


def test_query_on_empty_index_refuses(client):
    result = client.post("/query", json={"question": "Anything at all here?"}).json()
    assert result["grounded"] is False


def test_conversation_memory_is_stored(client, seeded):
    first = client.post(
        "/query", json={"question": "How long does express shipping take?"}
    ).json()
    second = client.post(
        "/query",
        json={"question": "And standard shipping?",
              "conversation_id": first["conversation_id"]},
    ).json()
    assert second["conversation_id"] == first["conversation_id"]
    assert client.get("/stats").json()["messages"] == 4


def test_invalid_inputs_are_rejected(client):
    assert client.post("/documents", json={"title": "", "text": REFUND}).status_code == 422
    assert client.post("/documents", json={"title": "X", "text": "short"}).status_code == 422
    assert client.post("/query", json={"question": "hi"}).status_code == 422
    assert client.post(
        "/query", json={"question": "valid question?", "top_k": 99}
    ).status_code == 422


def test_upload_text_and_reject_bad_type(client):
    ok = client.post(
        "/documents/upload",
        files={"file": ("notes.md", b"# Notes\n" + REFUND.encode(), "text/markdown")},
    )
    assert ok.status_code == 201
    bad = client.post(
        "/documents/upload",
        files={"file": ("evil.exe", b"MZ binary content here padding", "application/x")},
    )
    assert bad.status_code == 415


def test_stats(client, seeded):
    stats = client.get("/stats").json()
    assert stats["documents"] == 2
    assert stats["chunks"] >= 2
    assert stats["indexed_chunks"] == stats["chunks"]
