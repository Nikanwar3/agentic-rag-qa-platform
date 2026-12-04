"""
Document deletion, retention, and privacy controls.

Two distinct operations, both exposed via app/main.py:
  - delete_document(): a hard delete -- removes the document (and its query
    history) from SQL and removes its FAISS index/chunks from disk. Used by
    `DELETE /documents/{id}` and by the retention sweep.
  - redact_document(): a soft "right to be forgotten" -- scrubs stored text
    (source reference, logged questions/answers) and removes the vector
    index so the content is no longer queryable, but keeps the row (and
    query counts) for analytics integrity. Used by `POST /documents/{id}/redact`.

run_retention_sweep() finds documents older than RETENTION_DAYS and hard-
deletes them; it's invoked by `POST /admin/retention/run`, meant to be hit
periodically by an external scheduler (cron, a GitHub Actions scheduled
workflow, etc.) since this project has no in-process job scheduler.
"""

import logging

from app import database, vector_store
from app.config import settings

logger = logging.getLogger(__name__)


def delete_document(document_id: str) -> bool:
    """Returns False if the document doesn't exist, True if it was deleted."""
    if database.get_document(document_id) is None:
        return False
    vector_store.delete_index(document_id)
    database.delete_document_row(document_id)
    logger.info("deleted document_id=%s", document_id)
    return True


def redact_document(document_id: str) -> bool:
    if database.get_document(document_id) is None:
        return False
    vector_store.delete_index(document_id)
    database.redact_document_row(document_id)
    logger.info("redacted document_id=%s", document_id)
    return True


def run_retention_sweep(retention_days: int | None = None) -> list[str]:
    """Hard-delete every document older than `retention_days` (falls back to
    settings.retention_days). Returns the ids that were purged. A no-op,
    returning an empty list, when no retention period is configured."""
    retention_days = retention_days if retention_days is not None else settings.retention_days
    if not retention_days:
        return []

    expired_ids = database.list_expired_document_ids(retention_days)
    for document_id in expired_ids:
        delete_document(document_id)
    if expired_ids:
        logger.info("retention sweep purged %d document(s) older than %d days", len(expired_ids), retention_days)
    return expired_ids
