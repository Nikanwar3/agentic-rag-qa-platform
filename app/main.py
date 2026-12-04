"""
FastAPI application: ingest a document, ask agentic RAG questions against
it, and inspect SQL-backed history/analytics. Every /query call is also
logged as an MLflow run (see app/mlflow_tracker.py).

Every document-touching endpoint is behind RBAC (app/auth.py): callers
authenticate with an `X-API-Key` header, and access to a specific document
requires ownership, an explicit ACL grant, or the admin role.
"""

import os
import time

from fastapi import Depends, FastAPI, HTTPException

from app import auth, cost_tracking, database, kafka_producer, mlflow_tracker, retention
from app.agent import answer_question
from app.auth import CurrentUser
from app.config import settings
from app.database import (
    get_analytics,
    get_document_status,
    get_recent_queries,
    init_db,
    log_document,
    log_query,
    update_document_status,
)
from app.document_processor import (
    chunk_text,
    download_to_tempfile,
    extract_text_from_document,
)
from app.evaluation import hallucination
from app.schemas import (
    AclGrantRequest,
    FeedbackRequest,
    FeedbackResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    UserCreateRequest,
    UserResponse,
)
from app.vector_store import build_and_persist_index

app = FastAPI(title="Agentic RAG QA Platform")
init_db()


# ---------------------------------------------------------------------------
# Users / RBAC administration
# ---------------------------------------------------------------------------

@app.post("/users", response_model=UserResponse)
async def create_user(req: UserCreateRequest, _admin: CurrentUser = Depends(auth.require_role("admin"))):
    user = database.create_user(req.username, req.role)
    return UserResponse(**user)


@app.get("/users/me", response_model=UserResponse)
async def whoami(user: CurrentUser = Depends(auth.get_current_user)):
    return UserResponse(id=user.id, username=user.username, role=user.role)


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

@app.post("/documents/ingest", response_model=IngestResponse)
async def ingest_document(req: IngestRequest, user: CurrentUser = Depends(auth.require_role("editor"))):
    if req.source_url:
        tmp_path = download_to_tempfile(req.source_url)
        try:
            text = extract_text_from_document(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        source_type, source_ref = "url", req.source_url
    else:
        text = req.text
        source_type, source_ref = "text", "inline"

    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="No text could be extracted from the document")

    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise HTTPException(status_code=400, detail="No chunks produced from document text")

    document_id = log_document(source_type, source_ref, len(chunks), status="processing", owner_id=user.id)

    if kafka_producer.publish_ingestion_event(document_id, chunks):
        # Embedding + FAISS indexing happens off the request thread, in
        # app/kafka_consumer.py -- the caller polls /documents/{id}/status.
        status = "processing"
    else:
        build_and_persist_index(document_id, chunks)
        status = "ready"
        update_document_status(document_id, status)

    return IngestResponse(document_id=document_id, num_chunks=len(chunks), status=status)


@app.get("/documents/{document_id}/status")
async def document_status(document_id: str, user: CurrentUser = Depends(auth.get_current_user)):
    status = get_document_status(document_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Unknown document_id")
    auth.require_document_access(document_id, user)
    return {"document_id": document_id, "status": status}


@app.post("/documents/{document_id}/acl")
async def grant_document_acl(document_id: str, req: AclGrantRequest, user: CurrentUser = Depends(auth.get_current_user)):
    if get_document_status(document_id) is None:
        raise HTTPException(status_code=404, detail="Unknown document_id")
    auth.require_document_access(document_id, user, require_write=True)
    if database.get_user(req.user_id) is None:
        raise HTTPException(status_code=404, detail="Unknown user_id")
    database.grant_document_access(document_id, req.user_id, req.permission)
    return {"document_id": document_id, "user_id": req.user_id, "permission": req.permission}


@app.delete("/documents/{document_id}")
async def delete_document(document_id: str, user: CurrentUser = Depends(auth.get_current_user)):
    if get_document_status(document_id) is None:
        raise HTTPException(status_code=404, detail="Unknown document_id")
    auth.require_document_access(document_id, user, require_write=True)
    retention.delete_document(document_id)
    return {"document_id": document_id, "deleted": True}


@app.post("/documents/{document_id}/redact")
async def redact_document(document_id: str, _admin: CurrentUser = Depends(auth.require_role("admin"))):
    if not retention.redact_document(document_id):
        raise HTTPException(status_code=404, detail="Unknown document_id")
    return {"document_id": document_id, "redacted": True}


@app.post("/admin/retention/run")
async def run_retention(_admin: CurrentUser = Depends(auth.require_role("admin"))):
    purged = retention.run_retention_sweep()
    return {"purged_document_ids": purged, "retention_days": settings.retention_days}


# ---------------------------------------------------------------------------
# Querying
# ---------------------------------------------------------------------------

@app.post("/query", response_model=QueryResponse)
async def query_document(req: QueryRequest, user: CurrentUser = Depends(auth.get_current_user)):
    status = get_document_status(req.document_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Unknown document_id")
    auth.require_document_access(req.document_id, user)
    if status != "ready":
        raise HTTPException(status_code=409, detail=f"Document is not ready for querying (status={status})")

    start = time.time()

    with mlflow_tracker.start_run(run_name=f"query-{req.document_id[:8]}"):
        mlflow_tracker.log_params({
            "document_id": req.document_id,
            "embedding_model": settings.embedding_model,
            "llm_model": settings.llm_model,
            "chunk_size": settings.chunk_size,
            "top_k": req.top_k or settings.top_k,
        })

        with cost_tracking.track() as usage_entries:
            try:
                result = await answer_question(req.document_id, req.question, req.top_k)
            except ValueError as e:
                raise HTTPException(status_code=404, detail=str(e))

        latency_ms = (time.time() - start) * 1000
        usage = cost_tracking.summarize(usage_entries)
        groundedness = hallucination.flag_hallucinations(result["answer"], result["context"])

        mlflow_tracker.log_metrics({
            "latency_ms": latency_ms,
            "retrieval_attempts": result["retrieval_attempts"],
            "query_rewritten": int(result["query_rewritten"]),
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "cost_usd": usage["cost_usd"],
            "groundedness_score": groundedness["groundedness_score"],
        })

    query_id = log_query(
        document_id=req.document_id,
        question=req.question,
        answer=result["answer"],
        retrieval_attempts=result["retrieval_attempts"],
        query_rewritten=result["query_rewritten"],
        latency_ms=latency_ms,
        user_id=user.id,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        cost_usd=usage["cost_usd"],
        groundedness_score=groundedness["groundedness_score"],
        unsupported_claims=groundedness["num_unsupported"],
    )

    return QueryResponse(
        query_id=query_id,
        answer=result["answer"],
        retrieval_attempts=result["retrieval_attempts"],
        query_rewritten=result["query_rewritten"],
        latency_ms=latency_ms,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        cost_usd=usage["cost_usd"],
        groundedness_score=groundedness["groundedness_score"],
        unsupported_claims=groundedness["unsupported_claims"],
    )


# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------

@app.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(req: FeedbackRequest, user: CurrentUser = Depends(auth.get_current_user)):
    if database.get_query_log(req.query_id) is None:
        raise HTTPException(status_code=404, detail="Unknown query_id")
    feedback_id = database.add_feedback(
        query_id=req.query_id, user_id=user.id, thumbs_up=req.thumbs_up,
        rating=req.rating, comment=req.comment,
    )
    return FeedbackResponse(
        id=feedback_id, query_id=req.query_id, thumbs_up=req.thumbs_up,
        rating=req.rating, comment=req.comment,
    )


@app.get("/feedback/{query_id}")
async def list_feedback(query_id: int, _user: CurrentUser = Depends(auth.get_current_user)):
    if database.get_query_log(query_id) is None:
        raise HTTPException(status_code=404, detail="Unknown query_id")
    return {"query_id": query_id, "feedback": database.get_feedback_for_query(query_id)}


# ---------------------------------------------------------------------------
# History / analytics / health
# ---------------------------------------------------------------------------

@app.get("/history")
async def history(limit: int = 20, _user: CurrentUser = Depends(auth.get_current_user)):
    return {"queries": get_recent_queries(limit=limit)}


@app.get("/analytics")
async def analytics(_user: CurrentUser = Depends(auth.get_current_user)):
    return get_analytics()


@app.get("/health")
async def health_check():
    return {"status": "healthy"}
