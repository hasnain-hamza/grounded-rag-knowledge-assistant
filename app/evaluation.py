"""Retrieval evaluation: precision@k, recall@k, MRR and citation coverage."""

from __future__ import annotations


def retrieval_metrics(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> dict:
    top = retrieved_ids[:k]
    relevant = set(relevant_ids)
    hits = [doc_id for doc_id in top if doc_id in relevant]
    precision = len(hits) / k if k else 0.0
    recall = len(set(hits)) / len(relevant) if relevant else 0.0
    reciprocal_rank = 0.0
    for rank, doc_id in enumerate(top, start=1):
        if doc_id in relevant:
            reciprocal_rank = 1.0 / rank
            break
    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "reciprocal_rank": round(reciprocal_rank, 4),
        "hits": len(set(hits)),
    }


def aggregate(cases: list[dict]) -> dict:
    if not cases:
        return {"cases": 0, "precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0}
    n = len(cases)
    return {
        "cases": n,
        "precision_at_k": round(sum(c["precision_at_k"] for c in cases) / n, 4),
        "recall_at_k": round(sum(c["recall_at_k"] for c in cases) / n, 4),
        "mrr": round(sum(c["reciprocal_rank"] for c in cases) / n, 4),
    }
