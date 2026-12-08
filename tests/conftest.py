import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

REFUND = (
    "Our refund policy allows customers to request a full refund within "
    "30 days of purchase. Refunds are processed to the original payment "
    "method within five business days. Digital downloads are refundable "
    "only if the file has not been downloaded."
)
SHIPPING = (
    "Standard shipping takes three to five business days inside the country. "
    "Express shipping delivers the next business day for orders placed "
    "before 2 pm. International shipping is available to forty countries."
)


@pytest.fixture()
def client(tmp_path):
    settings = Settings(database_path=tmp_path / "test.db")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture()
def seeded(client):
    refund = client.post(
        "/documents", json={"title": "Refund Policy", "text": REFUND}
    ).json()
    shipping = client.post(
        "/documents", json={"title": "Shipping Guide", "text": SHIPPING}
    ).json()
    return {"refund": refund, "shipping": shipping}
