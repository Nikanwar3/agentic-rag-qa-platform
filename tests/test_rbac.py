"""RBAC + per-document access control: role hierarchy enforcement on
app/main.py endpoints, and document-level ownership/ACL enforcement in the
retrieval path (app/auth.py)."""

from fastapi.testclient import TestClient

from app.main import app
from tests.conftest import ADMIN_HEADERS

client = TestClient(app)

SAMPLE_TEXT = "Employees may work remotely up to five days a week with manager approval."


def _create_user(username: str, role: str) -> dict:
    resp = client.post("/users", json={"username": username, "role": role}, headers=ADMIN_HEADERS)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_only_admin_can_create_users():
    editor = _create_user("editor-cannot-create-users", "editor")
    resp = client.post(
        "/users", json={"username": "nope", "role": "viewer"}, headers={"X-API-Key": editor["api_key"]},
    )
    assert resp.status_code == 403


def test_viewer_cannot_ingest_documents():
    viewer = _create_user("viewer-cannot-ingest", "viewer")
    resp = client.post(
        "/documents/ingest", json={"text": SAMPLE_TEXT}, headers={"X-API-Key": viewer["api_key"]},
    )
    assert resp.status_code == 403


def test_editor_can_ingest_documents():
    editor = _create_user("editor-can-ingest", "editor")
    resp = client.post(
        "/documents/ingest", json={"text": SAMPLE_TEXT}, headers={"X-API-Key": editor["api_key"]},
    )
    assert resp.status_code == 200


def test_non_owner_without_acl_grant_is_denied_access():
    owner = _create_user("doc-owner", "editor")
    stranger = _create_user("doc-stranger", "editor")

    ingest_resp = client.post(
        "/documents/ingest", json={"text": SAMPLE_TEXT}, headers={"X-API-Key": owner["api_key"]},
    )
    document_id = ingest_resp.json()["document_id"]

    status_resp = client.get(
        f"/documents/{document_id}/status", headers={"X-API-Key": stranger["api_key"]},
    )
    assert status_resp.status_code == 403

    query_resp = client.post(
        "/query", json={"document_id": document_id, "question": "anything?"},
        headers={"X-API-Key": stranger["api_key"]},
    )
    assert query_resp.status_code == 403


def test_acl_grant_allows_read_access():
    owner = _create_user("doc-owner-2", "editor")
    grantee = _create_user("doc-grantee", "viewer")

    ingest_resp = client.post(
        "/documents/ingest", json={"text": SAMPLE_TEXT}, headers={"X-API-Key": owner["api_key"]},
    )
    document_id = ingest_resp.json()["document_id"]

    # Denied before the grant.
    assert client.get(
        f"/documents/{document_id}/status", headers={"X-API-Key": grantee["api_key"]},
    ).status_code == 403

    grant_resp = client.post(
        f"/documents/{document_id}/acl",
        json={"user_id": grantee["id"], "permission": "read"},
        headers={"X-API-Key": owner["api_key"]},
    )
    assert grant_resp.status_code == 200

    # Allowed after the grant.
    status_resp = client.get(
        f"/documents/{document_id}/status", headers={"X-API-Key": grantee["api_key"]},
    )
    assert status_resp.status_code == 200

    # Read-only grant must not permit delete (which requires write).
    delete_resp = client.delete(f"/documents/{document_id}", headers={"X-API-Key": grantee["api_key"]})
    assert delete_resp.status_code == 403


def test_admin_can_access_any_document():
    owner = _create_user("doc-owner-3", "editor")
    ingest_resp = client.post(
        "/documents/ingest", json={"text": SAMPLE_TEXT}, headers={"X-API-Key": owner["api_key"]},
    )
    document_id = ingest_resp.json()["document_id"]

    resp = client.get(f"/documents/{document_id}/status", headers=ADMIN_HEADERS)
    assert resp.status_code == 200
