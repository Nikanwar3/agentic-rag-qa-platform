# Agentic RAG QA Platform

A self-correcting, retrieval-augmented document Q&A service with
Kafka-driven async ingestion, RBAC + per-document access control, SQL-backed
analytics, and MLflow-tracked experiments — built end-to-end in Python.

Ingest any document (PDF, DOCX, or raw text), ask it questions, and get
answers from an **agentic RAG loop**: retrieve → grade relevance → (rewrite
the query and retry, or answer). Every query and every offline evaluation
run is logged to SQL and MLflow, so both live performance and model/config
choices are measurable, not anecdotal.

Beyond the core RAG loop, this is a production-conscious evaluation and
governance layer around it:

- an **evaluation harness** (`scripts/run_evaluation.py`) that scores
  retrieval (Precision@K, Recall@K, MRR), generation (faithfulness, answer
  relevance, correctness), and hallucination/groundedness over a 100+
  question synthetic benchmark, plus a configurable **LLM-as-a-judge** pass
- **RBAC and per-document access control** (admin/editor/viewer roles, ACL
  grants) enforced on every document-touching endpoint
- **document deletion, retention, and redaction** controls for privacy
- a **human feedback** endpoint (thumbs up/down, 1-5 rating, comment) tied
  to every answered query
- **token usage and $ cost tracking** per query and in aggregate, from a
  configurable price table

Embedding + FAISS indexing — the slow, CPU-bound part of ingestion — runs
off the request thread via **Kafka**: `/documents/ingest` publishes an
event and returns immediately, a separate consumer process builds the
index, and the API exposes a status endpoint to poll completion. On a
188-chunk document this cuts the ingest endpoint's response time by
**~99% (2.3s → 20ms)**; see [Async ingestion with Kafka](#async-ingestion-with-kafka).

-----

## Why "agentic"

Most RAG demos do one retrieve + one generate, and answer confidently even
when the retrieved chunk doesn't actually contain the answer. This one
doesn't:

```
question
   │
   ▼
retrieve top-k chunks ──▶ LLM grades: "does this context answer the question?"
   ▲                              │
   │ rewrite query           NO ──┤── YES
   └────────────────────────      ▼
   (capped at MAX_AGENT_RETRIES)  generate final answer
```

`retrieval_attempts` and `query_rewritten` are returned with every answer so
you can see when — and how often — the agent had to self-correct.

-----

## Tech Stack

| Skill | Where |
| --- | --- |
| **Python** | Entire codebase — FastAPI app, agent loop, evaluation harness |
| **SQL** | SQLAlchemy ORM over SQLite (`app/database.py`) — documents, query logs, evaluation runs; real aggregate queries (`COUNT`, `AVG`, `MIN/MAX`, `GROUP BY`) power `/analytics` |
| **LLM** | Groq (Llama3-8B) via the OpenAI-compatible client, with a deterministic mock fallback when no API key is set |
| **RAG** | SentenceTransformers embeddings + a per-document FAISS index (`app/vector_store.py`), no external vector DB required |
| **AI/ML** | Embedding-based semantic retrieval; `scripts/run_evaluation.py` sweeps chunking/top-k configs and scores retrieval (Precision@K/Recall@K/MRR), generation (faithfulness/relevance/correctness), and hallucination against a 100+ question benchmark QA set, plus a configurable LLM-as-a-judge pass |
| **MLflow** | Every `/query` call *and* every evaluation sweep run is logged as an MLflow run (params + metrics), backed by a SQLite tracking store — `app/mlflow_tracker.py` |
| **Kafka** | `/documents/ingest` publishes a `document-ingestion-requests` event instead of embedding inline; `app/kafka_consumer.py` is a standalone, horizontally-scalable worker that consumes it, builds the FAISS index, and flips the document's status to `ready` |
| **RBAC / security** | API-key auth + admin/editor/viewer roles, per-document ACL grants, enforced via FastAPI dependencies (`app/auth.py`) on every document-touching endpoint |
| **Privacy / governance** | Document deletion, redaction, and a configurable retention sweep (`app/retention.py`); human feedback capture; per-query token/cost accounting (`app/cost_tracking.py`) |

-----

## Project Layout

```
agentic-rag-qa-platform/
├── app/
│   ├── main.py                # FastAPI app: documents, query, feedback, admin/retention, history, analytics
│   ├── config.py               # Env-driven settings (all optional — sane local defaults)
│   ├── auth.py                  # RBAC: API-key auth, role hierarchy, per-document ACL checks
│   ├── database.py               # SQL (SQLAlchemy): schema, writes, aggregate analytics queries
│   ├── schemas.py                  # Pydantic request/response models
│   ├── document_processor.py        # PDF/DOCX/text extraction + sliding-window chunking
│   ├── vector_store.py               # SentenceTransformers embeddings + per-document FAISS index
│   ├── llm_client.py                  # Groq LLM calls + mock-mode fallback (grade/rewrite/generate/ground)
│   ├── agent.py                        # The retrieve → grade → rewrite/retry → generate loop
│   ├── mlflow_tracker.py                # MLflow run helpers shared by the API and the eval script
│   ├── cost_tracking.py                  # Token usage capture + $ cost from config/pricing.yaml
│   ├── retention.py                       # Document deletion, redaction, retention sweep
│   ├── evaluation/
│   │   ├── metrics.py                      # Precision@K/Recall@K/MRR, faithfulness/relevance/correctness
│   │   ├── hallucination.py                 # Claim-level groundedness checking
│   │   └── judge.py                          # LLM-as-a-judge, driven by config/eval_rubric.yaml
│   ├── kafka_producer.py                # Publishes ingestion/completion events (no-op if Kafka is unset)
│   └── kafka_consumer.py                 # Standalone worker: consumes events, builds the FAISS index
├── config/
│   ├── eval_rubric.yaml           # LLM-judge grading criteria/weights (edit without touching code)
│   └── pricing.yaml                # $/1K-token price table used by app/cost_tracking.py
├── scripts/
│   ├── run_evaluation.py         # Full eval harness: retrieval+generation+judge metrics, JSON/txt report
│   └── generate_eval_dataset.py   # Regenerates data/eval_qa.json from a hand-verified fact table
├── data/
│   ├── sample_document.txt        # Synthetic HR policy doc used by the evaluation sweep
│   └── eval_qa.json                # 100+ question benchmark (factual / multi-hop / out-of-scope)
├── results/                         # Evaluation reports (JSON + human-readable), git-ignored contents
├── tests/
│   ├── test_pipeline.py            # Unit tests: chunking, vector store, mock LLM, agent loop
│   ├── test_api.py                  # FastAPI TestClient integration tests
│   ├── test_kafka_ingestion.py       # Async-ingestion flow, with a FakeProducer standing in for Kafka
│   ├── test_rbac.py                   # Role hierarchy + per-document ACL enforcement
│   ├── test_feedback.py                # Human feedback endpoint
│   ├── test_retention.py                # Deletion, redaction, retention sweep
│   └── test_evaluation.py                # Metrics, hallucination, judge, cost tracking
├── docker-compose.yml              # Local Kafka broker (KRaft mode, no Zookeeper)
├── requirements.txt
└── .env.example
```

-----

## Quickstart

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Optional: set GROQ_API_KEY for real LLM answers. Without it, the app runs
# in mock mode — fully functional, deterministic, zero external calls.

uvicorn app.main:app --reload
```

The first request that touches embeddings downloads the
`all-MiniLM-L6-v2` model (~90 MB, one-time, cached locally by
SentenceTransformers).

Every endpoint except `/health` requires an `X-API-Key` header (see
[RBAC & access control](#rbac--access-control)). A fresh database always
seeds one bootstrap admin key, `DEFAULT_ADMIN_API_KEY` (default
`admin-dev-key-change-me` — change it for any real deployment).

### Try it

```bash
KEY="admin-dev-key-change-me"

# 1. Ingest a document
curl -X POST http://localhost:8000/documents/ingest \
  -H "Content-Type: application/json" -H "X-API-Key: $KEY" \
  -d '{"text": "Employees may work remotely up to five days a week."}'
# => {"document_id": "...", "num_chunks": 1, "status": "ready"}

# 2. Ask it a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" -H "X-API-Key: $KEY" \
  -d '{"document_id": "<id from step 1>", "question": "How many days can employees work remotely?"}'
# => {"query_id": 1, "answer": "...", "prompt_tokens": ..., "cost_usd": ..., "groundedness_score": 1.0, ...}

# 3. Rate the answer
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" -H "X-API-Key: $KEY" \
  -d '{"query_id": 1, "thumbs_up": true, "comment": "Correct and concise"}'

# 4. Inspect SQL-backed history & analytics
curl -H "X-API-Key: $KEY" http://localhost:8000/history
curl -H "X-API-Key: $KEY" http://localhost:8000/analytics
```

-----

## API

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/users` | POST | *(admin)* Create a user with a role (`admin`/`editor`/`viewer`); returns their API key. |
| `/users/me` | GET | Who am I (id, username, role) for the calling API key. |
| `/documents/ingest` | POST | *(editor+)* `{source_url}` or `{text}` → extract + chunk, then hand off to Kafka (or index inline if Kafka is unset). Returns `document_id`, `num_chunks`, `status`. Caller becomes the document's owner. |
| `/documents/{id}/status` | GET | *(read access)* `{document_id, status}` where status is `processing`, `ready`, `failed`, or `redacted`. |
| `/documents/{id}/acl` | POST | *(owner/admin)* `{user_id, permission}` → grant another user `read` or `write` access to the document. |
| `/documents/{id}` | DELETE | *(owner/admin)* Hard-delete the document: removes the SQL row, its query history, and its FAISS index. |
| `/documents/{id}/redact` | POST | *(admin)* Scrub stored text (source + logged Q&A) for privacy while keeping row/analytics counts intact. |
| `/admin/retention/run` | POST | *(admin)* Purge every document older than `RETENTION_DAYS` (no-op if unset). Meant to be hit periodically by an external scheduler. |
| `/query` | POST | *(read access)* `{document_id, question, top_k?}` → agentic RAG answer + `retrieval_attempts`, `query_rewritten`, token/cost usage, and a groundedness score with any unsupported claims flagged. Returns `409` if the document isn't `ready` yet. |
| `/feedback` | POST | `{query_id, thumbs_up?, rating?, comment?}` → record human feedback on an answered query (at least one of `thumbs_up`/`rating` required). |
| `/feedback/{query_id}` | GET | All feedback recorded for a query. |
| `/history` | GET | Recent question/answer pairs, straight from `query_logs`. |
| `/analytics` | GET | SQL-aggregated stats: totals, avg/min/max latency, retrieval/rewrite rates, token cost totals, feedback summary, per-document breakdown. |
| `/health` | GET | Liveness check (no auth). |

Interactive docs (Swagger UI) at `/docs` once the server is running.

-----

## Async ingestion with Kafka

Embedding a document's chunks and building its FAISS index is the one
CPU-bound step in the whole pipeline — doing it inline in the request
handler means `/documents/ingest` blocks for as long as that takes. Instead:

```
POST /documents/ingest
   │
   ▼
extract + chunk text (fast)  ──▶  Kafka: document-ingestion-requests  ──▶  app/kafka_consumer.py
   │                                                                          │
   ▼                                                                         ▼
return {document_id, status: "processing"}                      embed chunks + build FAISS index
                                                                              │
                                                                              ▼
                                                              SQL: status → "ready"  +  Kafka: document-ingestion-completed
```

`GET /documents/{id}/status` polls the result; `/query` returns `409` until
the document is `ready`. Measured on a 188-chunk document, this cuts the
ingest endpoint's response time by **~99% (2.3s → 20ms)** — the request no
longer waits on embedding, and `app/kafka_consumer.py` can be scaled to
multiple processes (same consumer group) to raise ingestion throughput
independently of API capacity.

If `KAFKA_BOOTSTRAP_SERVERS` is unset, `app/kafka_producer.py` degrades to
a no-op and `/documents/ingest` indexes synchronously instead — same
mock-mode philosophy as the LLM client, so the app, tests, and CI need no
Kafka broker to run.

```bash
docker compose up -d                              # local Kafka (KRaft mode)
export KAFKA_BOOTSTRAP_SERVERS=localhost:9092
uvicorn app.main:app --reload                      # terminal 1: API
python -m app.kafka_consumer                       # terminal 2: ingestion worker
```

-----

## Evaluation & Experiment Tracking (AI/ML + MLflow)

```bash
python scripts/run_evaluation.py              # full sweep: 4 configs x 104 questions
python scripts/run_evaluation.py --quick       # 1 config x 20 questions (what CI runs)
```

For each of four `(chunk_size, top_k)` configurations, this rebuilds the
FAISS index over `data/sample_document.txt`, runs every question in
`data/eval_qa.json` (104 questions: 69 factual, 15 multi-hop, 20
out-of-scope/unanswerable — see `scripts/generate_eval_dataset.py`) through
the real retrieval + generation pipeline, and computes:

- **Retrieval**: `hit_rate`, **Precision@K**, **Recall@K**, **MRR**
  (`app/evaluation/metrics.py:evaluate_retrieval`) — ground truth is
  keyword-based (a chunk is "relevant" if it contains one of the question's
  labeled `expected_keywords`), so it holds up across any chunking config.
- **Generation**: `answer_accuracy` (keyword match), **faithfulness**
  (fraction of answer claims grounded in retrieved context), **answer
  relevance** (embedding similarity between question and answer), and
  **correctness** (keyword coverage + embedding similarity to the reference
  answer).
- **Hallucination**: every answer is split into claims and each claim is
  checked against retrieved context (`app/evaluation/hallucination.py`);
  answers below a groundedness threshold are flagged.
- **Cost**: total/avg token usage and $ cost across the whole sweep
  (`app/cost_tracking.py`).

A sample of questions against the best config is additionally graded by an
**LLM-as-a-judge** (`app/evaluation/judge.py`) on four weighted criteria —
correctness, faithfulness, relevance, completeness — defined in
`config/eval_rubric.yaml`; edit that file to change the rubric without
touching code. With no `GROQ_API_KEY` configured (or if the judge's response
can't be parsed), grading falls back to a deterministic embedding-similarity
heuristic rather than failing.

Every config's full metrics are logged to MLflow (params + metrics) and to
the SQL `evaluation_runs` table alongside the `mlflow_run_id`. A timestamped
JSON + human-readable report is also written to `results/` (plus
`results/latest.{json,txt}`):

```bash
mlflow ui --backend-store-uri sqlite:///./data/mlflow.db
cat results/latest.txt
```

-----

## RBAC & access control

Every document-touching endpoint authenticates via an `X-API-Key` header
(`app/auth.py`) and enforces two layers of access control:

1. **Role hierarchy** (`admin > editor > viewer`) via `auth.require_role`:
   only `editor`+ can ingest documents; only `admin` can create users,
   redact a document, or trigger a retention sweep.
2. **Per-document access** via `auth.require_document_access`: a document's
   owner (the user who ingested it) and admins always have access; anyone
   else needs an explicit ACL grant (`POST /documents/{id}/acl`), which can
   be scoped to `read` or `write`.

A fresh database always seeds one bootstrap admin (`DEFAULT_ADMIN_API_KEY`),
so there's no chicken-and-egg problem creating the first other user. This is
deliberately a minimal API-key scheme rather than OAuth/JWT/sessions — real
enforced RBAC, sized to a single-service API.

-----

## Document deletion, retention & privacy

- **`DELETE /documents/{id}`** (owner/admin): hard-deletes the document —
  removes the SQL row, its query history, and its FAISS index from disk.
- **`POST /documents/{id}/redact`** (admin): a "right to be forgotten"
  control — scrubs the stored source reference and every logged
  question/answer to `[REDACTED]`, and removes the vector index, while
  keeping the row (and its query counts) for analytics integrity.
- **`POST /admin/retention/run`** (admin): purges every document older than
  `RETENTION_DAYS` (unset = disabled). There's no in-process scheduler, so
  this is meant to be invoked periodically by an external one (cron, a
  scheduled GitHub Actions workflow, etc.) — see `app/retention.py`.

-----

## Human feedback

`POST /feedback` records a thumbs up/down and/or a 1-5 star rating plus an
optional comment against a specific `query_id`; `GET /feedback/{query_id}`
lists it back. `/analytics` surfaces an aggregate feedback summary
(`total_feedback`, `avg_rating`, `num_thumbs_up`) alongside the rest of the
SQL-aggregated stats.

-----

## Token usage & cost tracking

Every LLM call made during a `/query` request (or an evaluation run) is
tracked by `app/cost_tracking.py`: real API calls use the provider-reported
`prompt_tokens`/`completion_tokens`; mock-mode calls record a heuristic
token-count estimate, so cost reporting works end to end with zero external
services. Cost is computed from `config/pricing.yaml` (USD per 1K tokens,
matched by model name) — edit that file to reflect new pricing without
touching any code. `/query` responses include `prompt_tokens`,
`completion_tokens`, and `cost_usd`; `/analytics` aggregates them across all
queries and per document.

-----

## Testing

```bash
pytest -v
```

Tests run fully offline against isolated temp SQLite/FAISS/MLflow stores
(see `tests/conftest.py`) with `GROQ_API_KEY` unset, exercising the same
mock-mode code path used in CI and local dev without credentials. Coverage
includes the core RAG pipeline, the async-ingestion flow, RBAC/ACL
enforcement (`test_rbac.py`), feedback (`test_feedback.py`),
deletion/retention (`test_retention.py`), and the evaluation harness itself
— metrics, hallucination detection, the judge, and cost tracking
(`test_evaluation.py`).

CI (`.github/workflows/ci.yml`) runs lint, the full test suite, and
`python scripts/run_evaluation.py --quick` (1 config x 20 questions) on every
push/PR, so an evaluation regression fails the build the same way a broken
test would.

-----

## Design notes

- **Mock-mode LLM fallback** (`app/llm_client.py`): every grading/rewriting/
  generation/groundedness call degrades to a keyword-overlap heuristic when
  no `GROQ_API_KEY` is set, instead of crashing or requiring a key just to
  run tests. Production traffic with a real key gets the real model
  transparently — same call sites, same return shapes — and real calls
  additionally report real token usage for cost tracking.
- **Mock-mode Kafka fallback** (`app/kafka_producer.py`): the same pattern
  applies to ingestion — no `KAFKA_BOOTSTRAP_SERVERS` means `/documents/ingest`
  indexes synchronously in-process, so local dev, tests, and CI never need a
  running broker. `tests/test_kafka_ingestion.py` exercises the async path
  with a `FakeProducer` instead.
- **No external vector DB dependency**: FAISS indexes are built per-document
  and persisted to `data/indexes/`, so the whole RAG pipeline runs locally
  with no Pinecone/Weaviate account needed.
- **SQLite by default, swappable**: `DATABASE_URL` and `MLFLOW_TRACKING_URI`
  both point at SQLite out of the box; pointing either at Postgres is a
  one-line env var change (SQLAlchemy/MLflow both support it natively).
- **Config-driven, not hardcoded**: the judge rubric (`config/eval_rubric.yaml`)
  and the token price table (`config/pricing.yaml`) are both loaded at
  runtime, so grading criteria and pricing can change without a code change
  or redeploy.
