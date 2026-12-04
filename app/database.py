"""
SQL persistence layer (SQLAlchemy ORM over SQLite by default; swap
DATABASE_URL for Postgres/MySQL without touching any other module).

Tables:
  - users             API-key-authenticated principals with an RBAC role
  - documents         one row per ingested document (owner + lifecycle status)
  - document_acl      per-document access grants to non-owner users
  - query_logs        one row per question answered (latency, agent behavior,
                       token usage / cost, groundedness)
  - feedback          human thumbs-up/down or 1-5 rating on a query_log row
  - evaluation_runs   one row per offline evaluation sweep (see scripts/run_evaluation.py)

get_analytics() demonstrates real SQL aggregation (COUNT/AVG/MIN/MAX, GROUP BY)
via the ORM's func.* helpers rather than hand-rolled Python aggregation.
"""

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
    func,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    sessionmaker,
)

from app.config import settings


class Base(DeclarativeBase):
    pass


def _now() -> datetime:
    return datetime.now(UTC)


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    username: Mapped[str] = mapped_column(String, unique=True)
    api_key: Mapped[str] = mapped_column(String, unique=True, index=True)
    # "admin" | "editor" | "viewer" -- see app/auth.py for the role hierarchy.
    role: Mapped[str] = mapped_column(String, default="viewer")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    source_type: Mapped[str] = mapped_column(String)  # "url" | "text" | "file"
    source_ref: Mapped[str] = mapped_column(String)
    num_chunks: Mapped[int] = mapped_column(Integer)
    # "processing" (queued on Kafka, index not built yet) | "ready" | "failed" | "redacted"
    status: Mapped[str] = mapped_column(String, default="ready")
    owner_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    queries: Mapped[list["QueryLog"]] = relationship(back_populates="document")


class DocumentAcl(Base):
    """Explicit non-owner grant of read or write access to a document."""

    __tablename__ = "document_acl"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"))
    permission: Mapped[str] = mapped_column(String)  # "read" | "write"
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class QueryLog(Base):
    __tablename__ = "query_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"))
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    question: Mapped[str] = mapped_column(String)
    answer: Mapped[str] = mapped_column(String)
    retrieval_attempts: Mapped[int] = mapped_column(Integer, default=1)
    query_rewritten: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float] = mapped_column(Float)
    # Token usage / cost (see app/cost_tracking.py). Null in mock-LLM mode
    # covers nothing -- mock mode still records an estimated token count.
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Hallucination / groundedness (see app/evaluation/hallucination.py).
    groundedness_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    unsupported_claims: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    document: Mapped["Document"] = relationship(back_populates="queries")


class Feedback(Base):
    """Human rating of a single answered query -- thumbs up/down and/or a
    1-5 star rating, with an optional free-text comment."""

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query_id: Mapped[int] = mapped_column(ForeignKey("query_logs.id"))
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    thumbs_up: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    rating: Mapped[int | None] = mapped_column(Integer, nullable=True)
    comment: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_name: Mapped[str] = mapped_column(String)
    chunk_size: Mapped[int] = mapped_column(Integer)
    top_k: Mapped[int] = mapped_column(Integer)
    embedding_model: Mapped[str] = mapped_column(String)
    hit_rate: Mapped[float] = mapped_column(Float)
    answer_accuracy: Mapped[float] = mapped_column(Float)
    avg_latency_ms: Mapped[float] = mapped_column(Float)
    # Retrieval metrics (see app/evaluation/metrics.py).
    precision_at_k: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall_at_k: Mapped[float | None] = mapped_column(Float, nullable=True)
    mrr: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Generation metrics.
    faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    answer_relevance: Mapped[float | None] = mapped_column(Float, nullable=True)
    correctness: Mapped[float | None] = mapped_column(Float, nullable=True)
    judge_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    mlflow_run_id: Mapped[str] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


engine = create_engine(settings.database_url, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db() -> None:
    Base.metadata.create_all(engine)
    _seed_default_admin()


def _seed_default_admin() -> None:
    """Guarantee at least one admin API key exists so a fresh deployment (or
    the test suite) can bootstrap RBAC without a chicken-and-egg problem --
    see app/auth.py. No-op if an admin already exists."""
    with SessionLocal() as db:
        existing = db.query(User).filter(User.api_key == settings.default_admin_api_key).first()
        if existing is None:
            db.add(User(username="admin", api_key=settings.default_admin_api_key, role="admin"))
            db.commit()


def create_user(username: str, role: str, api_key: str | None = None) -> dict:
    with SessionLocal() as db:
        user = User(username=username, role=role, api_key=api_key or uuid.uuid4().hex)
        db.add(user)
        db.commit()
        return {"id": user.id, "username": user.username, "role": user.role, "api_key": user.api_key}


def get_user_by_api_key(api_key: str) -> dict | None:
    with SessionLocal() as db:
        user = db.query(User).filter(User.api_key == api_key).first()
        if user is None:
            return None
        return {"id": user.id, "username": user.username, "role": user.role}


def get_user(user_id: str) -> dict | None:
    with SessionLocal() as db:
        user = db.get(User, user_id)
        if user is None:
            return None
        return {"id": user.id, "username": user.username, "role": user.role}


def log_document(source_type: str, source_ref: str, num_chunks: int, status: str = "ready",
                  owner_id: str | None = None) -> str:
    with SessionLocal() as db:
        doc = Document(
            source_type=source_type, source_ref=source_ref, num_chunks=num_chunks,
            status=status, owner_id=owner_id,
        )
        db.add(doc)
        db.commit()
        return doc.id


def update_document_status(document_id: str, status: str) -> None:
    with SessionLocal() as db:
        doc = db.get(Document, document_id)
        if doc is not None:
            doc.status = status
            db.commit()


def get_document_status(document_id: str) -> str | None:
    with SessionLocal() as db:
        doc = db.get(Document, document_id)
        return doc.status if doc is not None else None


def get_document(document_id: str) -> dict | None:
    with SessionLocal() as db:
        doc = db.get(Document, document_id)
        if doc is None:
            return None
        return {
            "id": doc.id, "source_type": doc.source_type, "source_ref": doc.source_ref,
            "num_chunks": doc.num_chunks, "status": doc.status, "owner_id": doc.owner_id,
            "created_at": doc.created_at,
        }


def list_documents() -> list[dict]:
    with SessionLocal() as db:
        docs = db.query(Document).order_by(Document.created_at.desc()).all()
        return [
            {
                "id": d.id, "source_type": d.source_type, "source_ref": d.source_ref,
                "num_chunks": d.num_chunks, "status": d.status, "owner_id": d.owner_id,
                "created_at": d.created_at.isoformat(),
            }
            for d in docs
        ]


def grant_document_access(document_id: str, user_id: str, permission: str) -> None:
    with SessionLocal() as db:
        existing = (
            db.query(DocumentAcl)
            .filter(DocumentAcl.document_id == document_id, DocumentAcl.user_id == user_id)
            .first()
        )
        if existing is not None:
            existing.permission = permission
        else:
            db.add(DocumentAcl(document_id=document_id, user_id=user_id, permission=permission))
        db.commit()


def get_document_acl_permission(document_id: str, user_id: str) -> str | None:
    with SessionLocal() as db:
        grant = (
            db.query(DocumentAcl)
            .filter(DocumentAcl.document_id == document_id, DocumentAcl.user_id == user_id)
            .first()
        )
        return grant.permission if grant is not None else None


def delete_document_row(document_id: str) -> None:
    """Hard-delete a document and everything that references it (ACL grants,
    query logs). Vector-store files must be removed separately by the caller
    (see app/retention.py) -- this function only touches SQL state."""
    with SessionLocal() as db:
        db.query(DocumentAcl).filter(DocumentAcl.document_id == document_id).delete()
        query_ids = [r.id for r in db.query(QueryLog.id).filter(QueryLog.document_id == document_id).all()]
        if query_ids:
            db.query(Feedback).filter(Feedback.query_id.in_(query_ids)).delete(synchronize_session=False)
        db.query(QueryLog).filter(QueryLog.document_id == document_id).delete()
        db.query(Document).filter(Document.id == document_id).delete()
        db.commit()


def redact_document_row(document_id: str) -> None:
    """Scrub stored text content for privacy ("right to be forgotten") while
    keeping row counts/analytics intact: replace the document's source
    reference and every logged question/answer with a redaction marker."""
    with SessionLocal() as db:
        doc = db.get(Document, document_id)
        if doc is not None:
            doc.source_ref = "[REDACTED]"
            doc.status = "redacted"
        for log in db.query(QueryLog).filter(QueryLog.document_id == document_id).all():
            log.question = "[REDACTED]"
            log.answer = "[REDACTED]"
        db.commit()


def list_expired_document_ids(retention_days: int) -> list[str]:
    cutoff = datetime.now(UTC).timestamp() - retention_days * 86400
    with SessionLocal() as db:
        docs = db.query(Document).filter(Document.status != "redacted").all()
        return [d.id for d in docs if d.created_at.timestamp() < cutoff]


def log_query(document_id: str, question: str, answer: str, retrieval_attempts: int,
              query_rewritten: bool, latency_ms: float, user_id: str | None = None,
              prompt_tokens: int | None = None, completion_tokens: int | None = None,
              cost_usd: float | None = None, groundedness_score: float | None = None,
              unsupported_claims: int | None = None) -> int:
    with SessionLocal() as db:
        log = QueryLog(
            document_id=document_id,
            user_id=user_id,
            question=question,
            answer=answer,
            retrieval_attempts=retrieval_attempts,
            query_rewritten=query_rewritten,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            groundedness_score=groundedness_score,
            unsupported_claims=unsupported_claims,
        )
        db.add(log)
        db.commit()
        return log.id


def get_query_log(query_id: int) -> dict | None:
    with SessionLocal() as db:
        log = db.get(QueryLog, query_id)
        if log is None:
            return None
        return {"id": log.id, "document_id": log.document_id, "user_id": log.user_id,
                "question": log.question, "answer": log.answer}


def log_evaluation_run(run_name: str, chunk_size: int, top_k: int, embedding_model: str,
                        hit_rate: float, answer_accuracy: float, avg_latency_ms: float,
                        mlflow_run_id: str | None = None, precision_at_k: float | None = None,
                        recall_at_k: float | None = None, mrr: float | None = None,
                        faithfulness: float | None = None, answer_relevance: float | None = None,
                        correctness: float | None = None, judge_score: float | None = None) -> None:
    with SessionLocal() as db:
        db.add(EvaluationRun(
            run_name=run_name, chunk_size=chunk_size, top_k=top_k,
            embedding_model=embedding_model, hit_rate=hit_rate,
            answer_accuracy=answer_accuracy, avg_latency_ms=avg_latency_ms,
            mlflow_run_id=mlflow_run_id, precision_at_k=precision_at_k,
            recall_at_k=recall_at_k, mrr=mrr, faithfulness=faithfulness,
            answer_relevance=answer_relevance, correctness=correctness,
            judge_score=judge_score,
        ))
        db.commit()


def get_recent_queries(limit: int = 20) -> list[dict]:
    with SessionLocal() as db:
        rows = (
            db.query(QueryLog)
            .order_by(QueryLog.created_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id, "document_id": r.document_id, "question": r.question,
                "answer": r.answer, "retrieval_attempts": r.retrieval_attempts,
                "query_rewritten": r.query_rewritten, "latency_ms": r.latency_ms,
                "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                "cost_usd": r.cost_usd, "groundedness_score": r.groundedness_score,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]


def add_feedback(query_id: int, user_id: str | None, thumbs_up: bool | None,
                  rating: int | None, comment: str | None) -> int:
    with SessionLocal() as db:
        fb = Feedback(query_id=query_id, user_id=user_id, thumbs_up=thumbs_up,
                       rating=rating, comment=comment)
        db.add(fb)
        db.commit()
        return fb.id


def get_feedback_for_query(query_id: int) -> list[dict]:
    with SessionLocal() as db:
        rows = db.query(Feedback).filter(Feedback.query_id == query_id).order_by(Feedback.created_at).all()
        return [
            {"id": f.id, "query_id": f.query_id, "user_id": f.user_id, "thumbs_up": f.thumbs_up,
             "rating": f.rating, "comment": f.comment, "created_at": f.created_at.isoformat()}
            for f in rows
        ]


def get_analytics() -> dict:
    """SQL-aggregated stats: overall summary + per-document breakdown."""
    with SessionLocal() as db:
        summary_row = db.query(
            func.count(QueryLog.id).label("total_queries"),
            func.avg(QueryLog.latency_ms).label("avg_latency_ms"),
            func.min(QueryLog.latency_ms).label("min_latency_ms"),
            func.max(QueryLog.latency_ms).label("max_latency_ms"),
            func.avg(QueryLog.retrieval_attempts).label("avg_retrieval_attempts"),
            func.sum(func.cast(QueryLog.query_rewritten, Integer)).label("num_rewrites"),
            func.sum(QueryLog.cost_usd).label("total_cost_usd"),
            func.sum(QueryLog.prompt_tokens).label("total_prompt_tokens"),
            func.sum(QueryLog.completion_tokens).label("total_completion_tokens"),
            func.avg(QueryLog.groundedness_score).label("avg_groundedness_score"),
        ).one()

        by_document = (
            db.query(
                QueryLog.document_id,
                func.count(QueryLog.id).label("num_queries"),
                func.avg(QueryLog.latency_ms).label("avg_latency_ms"),
                func.sum(QueryLog.cost_usd).label("total_cost_usd"),
            )
            .group_by(QueryLog.document_id)
            .order_by(func.count(QueryLog.id).desc())
            .all()
        )

        doc_count = db.query(func.count(Document.id)).scalar()

        feedback_row = db.query(
            func.count(Feedback.id).label("total_feedback"),
            func.avg(Feedback.rating).label("avg_rating"),
            func.sum(func.cast(Feedback.thumbs_up, Integer)).label("num_thumbs_up"),
        ).one()

        return {
            "summary": {
                "total_documents": doc_count,
                "total_queries": summary_row.total_queries or 0,
                "avg_latency_ms": summary_row.avg_latency_ms,
                "min_latency_ms": summary_row.min_latency_ms,
                "max_latency_ms": summary_row.max_latency_ms,
                "avg_retrieval_attempts": summary_row.avg_retrieval_attempts,
                "num_rewrites": summary_row.num_rewrites or 0,
                "total_cost_usd": summary_row.total_cost_usd or 0.0,
                "total_prompt_tokens": summary_row.total_prompt_tokens or 0,
                "total_completion_tokens": summary_row.total_completion_tokens or 0,
                "avg_groundedness_score": summary_row.avg_groundedness_score,
            },
            "by_document": [
                {"document_id": row.document_id, "num_queries": row.num_queries,
                 "avg_latency_ms": row.avg_latency_ms, "total_cost_usd": row.total_cost_usd or 0.0}
                for row in by_document
            ],
            "feedback": {
                "total_feedback": feedback_row.total_feedback or 0,
                "avg_rating": feedback_row.avg_rating,
                "num_thumbs_up": feedback_row.num_thumbs_up or 0,
            },
        }
