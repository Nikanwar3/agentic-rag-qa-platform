"""Human feedback / answer rating: POST /feedback and GET /feedback/{query_id}."""

from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import ADMIN_HEADERS

client = TestClient(app)

SAMPLE_TEXT = "Employees may work remotely up to five days a week with manager approval."


def _ingest_and_query() -> int:
    ingest_resp = client.post("/documents/ingest", json={"text": SAMPLE_TEXT}, headers=ADMIN_HEADERS)
    document_id = ingest_resp.json()["document_id"]
    query_resp = client.post(
        "/query", json={"document_id": document_id, "question": "How many remote days?"}, headers=ADMIN_HEADERS,
    )
    return query_resp.json()["query_id"]


def test_submit_thumbs_feedback():
    query_id = _ingest_and_query()
    resp = client.post(
        "/feedback", json={"query_id": query_id, "thumbs_up": True, "comment": "Spot on"}, headers=ADMIN_HEADERS,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["thumbs_up"] is True
    assert body["comment"] == "Spot on"


def test_submit_star_rating_feedback():
    query_id = _ingest_and_query()
    resp = client.post("/feedback", json={"query_id": query_id, "rating": 4}, headers=ADMIN_HEADERS)
    assert resp.status_code == 200
    assert resp.json()["rating"] == 4


def test_feedback_requires_a_signal():
    query_id = _ingest_and_query()
    resp = client.post("/feedback", json={"query_id": query_id}, headers=ADMIN_HEADERS)
    assert resp.status_code == 422


def test_feedback_rejects_out_of_range_rating():
    query_id = _ingest_and_query()
    resp = client.post("/feedback", json={"query_id": query_id, "rating": 7}, headers=ADMIN_HEADERS)
    assert resp.status_code == 422


def test_feedback_unknown_query_id_returns_404():
    resp = client.post("/feedback", json={"query_id": 999999, "thumbs_up": False}, headers=ADMIN_HEADERS)
    assert resp.status_code == 404


def test_list_feedback_for_query():
    query_id = _ingest_and_query()
    client.post("/feedback", json={"query_id": query_id, "thumbs_up": True}, headers=ADMIN_HEADERS)
    client.post("/feedback", json={"query_id": query_id, "rating": 2, "comment": "meh"}, headers=ADMIN_HEADERS)

    resp = client.get(f"/feedback/{query_id}", headers=ADMIN_HEADERS)
    assert resp.status_code == 200
    entries = resp.json()["feedback"]
    assert len(entries) == 2
