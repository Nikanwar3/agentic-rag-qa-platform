from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import ADMIN_HEADERS

client = TestClient(app)

SAMPLE_TEXT = (
    "Employees may work remotely up to five days a week with manager approval. "
    "Health insurance eligibility begins after 90 days of employment."
)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "healthy"}


def test_ingest_query_history_analytics_flow():
    ingest_resp = client.post("/documents/ingest", json={"text": SAMPLE_TEXT}, headers=ADMIN_HEADERS)
    assert ingest_resp.status_code == 200
    body = ingest_resp.json()
    assert body["num_chunks"] >= 1
    document_id = body["document_id"]

    query_resp = client.post("/query", json={
        "document_id": document_id,
        "question": "How many days a week can employees work remotely?",
    }, headers=ADMIN_HEADERS)
    assert query_resp.status_code == 200
    qbody = query_resp.json()
    assert qbody["answer"]
    assert qbody["latency_ms"] > 0
    assert qbody["query_id"] > 0
    assert qbody["prompt_tokens"] > 0
    assert qbody["cost_usd"] >= 0
    assert 0.0 <= qbody["groundedness_score"] <= 1.0

    history_resp = client.get("/history", headers=ADMIN_HEADERS)
    assert history_resp.status_code == 200
    assert any(q["document_id"] == document_id for q in history_resp.json()["queries"])

    analytics_resp = client.get("/analytics", headers=ADMIN_HEADERS)
    assert analytics_resp.status_code == 200
    assert analytics_resp.json()["summary"]["total_queries"] >= 1


def test_query_unknown_document_returns_404():
    resp = client.post(
        "/query", json={"document_id": "does-not-exist", "question": "Anything?"}, headers=ADMIN_HEADERS,
    )
    assert resp.status_code == 404


def test_ingest_requires_source():
    resp = client.post("/documents/ingest", json={}, headers=ADMIN_HEADERS)
    assert resp.status_code == 422


def test_endpoints_require_authentication():
    assert client.post("/documents/ingest", json={"text": SAMPLE_TEXT}).status_code == 401
    assert client.get("/history").status_code == 401
    assert client.get("/analytics").status_code == 401
    assert client.post("/query", json={"document_id": "x", "question": "y"}).status_code == 401


def test_invalid_api_key_is_rejected():
    resp = client.get("/history", headers={"X-API-Key": "not-a-real-key"})
    assert resp.status_code == 401
