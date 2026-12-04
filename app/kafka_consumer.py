"""
Standalone ingestion worker: consumes document-ingestion-requests and does
the embedding + FAISS indexing that app/main.py's /documents/ingest handed
off instead of doing inline. Run as its own process, alongside the API:

    python -m app.kafka_consumer

Horizontally scalable -- every worker joins the same consumer group, so
Kafka spreads partitions (and therefore documents) across however many of
these are running.
"""

import json
import logging

from app.config import settings
from app.database import init_db, update_document_status
from app.kafka_producer import publish_completion_event
from app.vector_store import build_and_persist_index

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def process_message(payload: dict) -> None:
    document_id = payload["document_id"]
    chunks = payload["chunks"]
    try:
        build_and_persist_index(document_id, chunks)
        update_document_status(document_id, "ready")
        publish_completion_event(document_id, "ready")
        logger.info("indexed document_id=%s (%d chunks)", document_id, len(chunks))
    except Exception:
        update_document_status(document_id, "failed")
        publish_completion_event(document_id, "failed")
        logger.exception("failed to index document_id=%s", document_id)


def run() -> None:
    if not settings.kafka_bootstrap_servers:
        raise RuntimeError("KAFKA_BOOTSTRAP_SERVERS must be set to run the ingestion worker")

    from kafka import KafkaConsumer

    init_db()
    consumer = KafkaConsumer(
        settings.kafka_ingestion_topic,
        bootstrap_servers=settings.kafka_bootstrap_servers,
        group_id="agentic-rag-ingestion-workers",
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        auto_offset_reset="earliest",
    )
    logger.info("listening on topic=%r ...", settings.kafka_ingestion_topic)
    for message in consumer:
        process_message(message.value)


if __name__ == "__main__":
    run()
