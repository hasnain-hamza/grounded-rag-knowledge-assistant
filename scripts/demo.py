"""End-to-end demo against a running server:  python scripts/demo.py [base_url]"""

import sys
from pathlib import Path

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def main() -> None:
    client = httpx.Client(trust_env=False, timeout=30.0)  # ignore proxy env for local server
    for path in sorted(Path("sample_docs").glob("*.md")):
        r = client.post(f"{BASE}/documents", json={
            "title": path.stem, "text": path.read_text(encoding="utf-8"),
            "source": "sample",
        })
        r.raise_for_status()
        print("Indexed:", path.name, "->", r.json()["chunk_count"], "chunks")
    for question in [
        "How many days of paid annual leave do employees receive?",
        "Within how many days can a customer request a refund?",
        "What is the weather on Mars today?",
    ]:
        r = client.post(f"{BASE}/query", json={"question": question})
        r.raise_for_status()
        data = r.json()
        print(f"\nQ: {question}\nA: {data['answer']}")
        print("   grounded:", data["grounded"], "| mode:", data["mode"],
              "| confidence:", data["confidence"])


if __name__ == "__main__":
    main()
