"""
Kafka producer for the document-ingestion pipeline: the API hands off the
(slow, CPU-bound) embedding + FAISS indexing step to app/kafka_consumer.py
instead of doing it in the request thread.

Degrades to a no-op when KAFKA_BOOTSTRAP_SERVERS isn't set, so the app still
runs (and indexes synchronously) with zero external services -- same
mock-mode philosophy as app/llm_client.py.
"""

import json

from app.config import settings

_producer = None


def _get_producer():
    global _producer
    if _producer is None and settings.kafka_bootstrap_servers:
        from kafka import KafkaProducer

        _producer = KafkaProducer(
            bootstrap_servers=settings.kafka_bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
    return _producer


def publish_ingestion_event(document_id: str, chunks: list[str]) -> bool:
    """Hand the chunked document off to Kafka for async indexing.

    Returns True if the event was published (caller should NOT build the
    index itself), False if Kafka is disabled (caller must index inline).
    """
    producer = _get_producer()
    if producer is None:
        return False
    producer.send(settings.kafka_ingestion_topic, {"document_id": document_id, "chunks": chunks})
    producer.flush()
    return True


def publish_completion_event(document_id: str, status: str) -> None:
    """Best-effort notification that a document finished (or failed)
    indexing -- consumed by anything downstream (e.g. a notifier) that
    wants to react without polling /documents/{id}/status."""
    producer = _get_producer()
    if producer is None:
        return
    producer.send(settings.kafka_completed_topic, {"document_id": document_id, "status": status})
    producer.flush()
