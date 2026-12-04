"""Document deletion, redaction, and retention sweeps (app/retention.py)."""

from fastapi.testclient import TestClient

from app import database, retention
from app.main import app
from tests.conftest import ADMIN_HEADERS

client = TestClient(app)

SAMPLE_TEXT = "Employees may work remotely up to five days a week with manager approval."


def _ingest() -> str:
    resp = client.post("/documents/ingest", json={"text": SAMPLE_TEXT}, headers=ADMIN_HEADERS)
    return resp.json()["document_id"]


def test_delete_document_removes_sql_row_and_blocks_future_queries():
    document_id = _ingest()
    assert database.get_document(document_id) is not None

    resp = client.delete(f"/documents/{document_id}", headers=ADMIN_HEADERS)
    assert resp.status_code == 200
    assert resp.json()["deleted"] is True

    assert database.get_document(document_id) is None
    status_resp = client.get(f"/documents/{document_id}/status", headers=ADMIN_HEADERS)
    assert status_resp.status_code == 404


def test_delete_unknown_document_returns_404():
    resp = client.delete("/documents/does-not-exist", headers=ADMIN_HEADERS)
    assert resp.status_code == 404


def test_delete_requires_write_access():
    owner_resp = client.post("/users", json={"username": "retention-owner", "role": "editor"}, headers=ADMIN_HEADERS)
    owner = owner_resp.json()
    stranger_resp = client.post(
        "/users", json={"username": "retention-stranger", "role": "editor"}, headers=ADMIN_HEADERS,
    )
    stranger = stranger_resp.json()

    ingest_resp = client.post(
        "/documents/ingest", json={"text": SAMPLE_TEXT}, headers={"X-API-Key": owner["api_key"]},
    )
    document_id = ingest_resp.json()["document_id"]

    resp = client.delete(f"/documents/{document_id}", headers={"X-API-Key": stranger["api_key"]})
    assert resp.status_code == 403


def test_redact_document_scrubs_content_but_keeps_row():
    document_id = _ingest()
    query_resp = client.post(
        "/query", json={"document_id": document_id, "question": "How many remote days?"}, headers=ADMIN_HEADERS,
    )
    assert query_resp.status_code == 200

    resp = client.post(f"/documents/{document_id}/redact", headers=ADMIN_HEADERS)
    assert resp.status_code == 200
    assert resp.json()["redacted"] is True

    doc = database.get_document(document_id)
    assert doc is not None
    assert doc["status"] == "redacted"
    assert doc["source_ref"] == "[REDACTED]"

    history = database.get_recent_queries(limit=50)
    matching = [q for q in history if q["document_id"] == document_id]
    assert matching
    assert all(q["question"] == "[REDACTED]" and q["answer"] == "[REDACTED]" for q in matching)


def test_redact_requires_admin():
    owner_resp = client.post("/users", json={"username": "redact-owner", "role": "editor"}, headers=ADMIN_HEADERS)
    owner = owner_resp.json()
    ingest_resp = client.post(
        "/documents/ingest", json={"text": SAMPLE_TEXT}, headers={"X-API-Key": owner["api_key"]},
    )
    document_id = ingest_resp.json()["document_id"]

    resp = client.post(f"/documents/{document_id}/redact", headers={"X-API-Key": owner["api_key"]})
    assert resp.status_code == 403


def test_retention_sweep_purges_documents_older_than_cutoff():
    document_id = _ingest()
    assert database.get_document(document_id) is not None

    # retention_days=-1 pushes the cutoff into the future, so every existing
    # document counts as "expired" regardless of its actual created_at --
    # a deterministic way to exercise the sweep without sleeping in a test.
    purged = retention.run_retention_sweep(retention_days=-1)

    assert document_id in purged
    assert database.get_document(document_id) is None


def test_retention_sweep_is_a_no_op_when_unconfigured():
    document_id = _ingest()
    purged = retention.run_retention_sweep(retention_days=None)
    assert purged == []
    assert database.get_document(document_id) is not None


def test_retention_endpoint_requires_admin():
    editor_resp = client.post("/users", json={"username": "retention-editor", "role": "editor"}, headers=ADMIN_HEADERS)
    editor = editor_resp.json()
    resp = client.post("/admin/retention/run", headers={"X-API-Key": editor["api_key"]})
    assert resp.status_code == 403
