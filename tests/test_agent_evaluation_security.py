from fastapi.testclient import TestClient

from app.agent import route, summarize_text
from app.config import Settings
from app.evaluation import aggregate, retrieval_metrics
from app.main import create_app
from tests.conftest import REFUND


def test_agent_routing():
    assert route("Please summarize this document") == "summarize_document"
    assert route("List the available documents") == "list_documents"
    assert route("What is the refund window?") == "search_documents"


def test_agent_search_and_list_and_summarize(client, seeded):
    search = client.post("/agent", json={"message": "How fast is express shipping?"}).json()
    assert search["tool_trace"][0]["tool"] == "search_documents"
    assert search["citations"]

    listing = client.post("/agent", json={"message": "List documents"}).json()
    assert listing["tool_trace"][0]["tool"] == "list_documents"
    assert "Refund Policy" in listing["answer"]

    summary = client.post(
        "/agent",
        json={"message": "Summarize this", "document_id": seeded["refund"]["id"]},
    ).json()
    assert summary["tool_trace"][0]["tool"] == "summarize_document"
    assert "refund" in summary["answer"].lower()


def test_summarize_text_shortens():
    text = " ".join(f"Topic {i} matters for the whole system design." for i in range(20))
    assert len(summarize_text(text, max_sentences=3).split(". ")) <= 3


def test_retrieval_metrics_math():
    metrics = retrieval_metrics(["a", "b", "c"], ["b", "d"], k=3)
    assert metrics["precision_at_k"] == round(1 / 3, 4)
    assert metrics["recall_at_k"] == 0.5
    assert metrics["reciprocal_rank"] == 0.5
    summary = aggregate([metrics, metrics])
    assert summary["mrr"] == 0.5 and summary["cases"] == 2
    assert aggregate([])["cases"] == 0


def test_evaluate_endpoint(client, seeded):
    result = client.post(
        "/evaluate",
        json={
            "k": 2,
            "cases": [
                {"question": "refund within how many days",
                 "relevant_document_ids": [seeded["refund"]["id"]]},
                {"question": "express shipping delivery time",
                 "relevant_document_ids": [seeded["shipping"]["id"]]},
            ],
        },
    ).json()
    assert result["summary"]["cases"] == 2
    assert result["summary"]["recall_at_k"] == 1.0
    assert result["summary"]["mrr"] == 1.0


def test_api_key_auth_when_configured(tmp_path):
    settings = Settings(database_path=tmp_path / "secure.db", api_key="test-secret")
    with TestClient(create_app(settings)) as secure:
        assert secure.get("/health").status_code == 200  # health stays public
        assert secure.get("/documents").status_code == 401
        assert secure.get(
            "/documents", headers={"X-API-Key": "wrong"}
        ).status_code == 401
        assert secure.get(
            "/documents", headers={"X-API-Key": "test-secret"}
        ).status_code == 200
        created = secure.post(
            "/documents",
            json={"title": "Refund Policy", "text": REFUND},
            headers={"X-API-Key": "test-secret"},
        )
        assert created.status_code == 201


def test_llm_failure_falls_back_to_extractive(tmp_path, monkeypatch):
    settings = Settings(
        database_path=tmp_path / "llm.db",
        llm_api_key="fake-key-for-test",
        llm_base_url="https://invalid.example.invalid/v1",
    )
    with TestClient(create_app(settings)) as llm_client:
        llm_client.post("/documents", json={"title": "Refund Policy", "text": REFUND})
        result = llm_client.post(
            "/query", json={"question": "Within how many days can I get a refund?"}
        ).json()
    assert result["grounded"] is True
    assert result["mode"] == "extractive"  # mocked by unreachable endpoint, no fake answer
    assert "30 days" in result["answer"]
