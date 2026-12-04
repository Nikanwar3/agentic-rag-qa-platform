"""
Tests for the async-ingestion path: a FakeProducer stands in for a real
Kafka broker (none is available in CI/local dev by default -- see
app/kafka_producer.py's mock-mode fallback), while the actual consumer
logic (app/kafka_consumer.process_message) runs for real.
"""

from fastapi.testclient import TestClient

from app import kafka_producer
from app.kafka_consumer import process_message
from app.main import app
from tests.conftest import ADMIN_HEADERS

client = TestClient(app)

SAMPLE_TEXT = (
    "Employees may work remotely up to five days a week with manager approval. "
    "Health insurance eligibility begins after 90 days of employment."
)


class FakeProducer:
    def __init__(self):
        self.sent = []

    def send(self, topic, value):
        self.sent.append((topic, value))

    def flush(self):
        pass


def test_publish_ingestion_event_disabled_by_default():
    # conftest.py never sets KAFKA_BOOTSTRAP_SERVERS, so the producer is
    # disabled and the API must fall back to synchronous indexing.
    assert kafka_producer.publish_ingestion_event("doc-x", ["a chunk"]) is False


def test_ingest_without_kafka_is_immediately_ready():
    resp = client.post("/documents/ingest", json={"text": SAMPLE_TEXT}, headers=ADMIN_HEADERS)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"

    status_resp = client.get(f"/documents/{body['document_id']}/status", headers=ADMIN_HEADERS)
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "ready"


def test_async_ingestion_flow_via_fake_kafka(monkeypatch):
    fake = FakeProducer()
    monkeypatch.setattr(kafka_producer, "_get_producer", lambda: fake)

    ingest_resp = client.post("/documents/ingest", json={"text": SAMPLE_TEXT}, headers=ADMIN_HEADERS)
    assert ingest_resp.status_code == 200
    body = ingest_resp.json()
    assert body["status"] == "processing"
    document_id = body["document_id"]

    # Document isn't indexed yet -- querying it must fail, not silently
    # return an empty/garbage answer.
    query_resp = client.post("/query", json={
        "document_id": document_id,
        "question": "How many days a week can employees work remotely?",
    }, headers=ADMIN_HEADERS)
    assert query_resp.status_code == 409

    assert len(fake.sent) == 1
    topic, payload = fake.sent[0]
    assert topic == "document-ingestion-requests"
    assert payload["document_id"] == document_id

    # Simulate the worker consuming that same event.
    process_message(payload)

    status_resp = client.get(f"/documents/{document_id}/status", headers=ADMIN_HEADERS)
    assert status_resp.json()["status"] == "ready"

    query_resp = client.post("/query", json={
        "document_id": document_id,
        "question": "How many days a week can employees work remotely?",
    }, headers=ADMIN_HEADERS)
    assert query_resp.status_code == 200
    assert query_resp.json()["answer"]


def test_query_unknown_document_still_returns_404(monkeypatch):
    resp = client.post(
        "/query", json={"document_id": "does-not-exist", "question": "Anything?"}, headers=ADMIN_HEADERS,
    )
    assert resp.status_code == 404
