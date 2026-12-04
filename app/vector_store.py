"""
Local RAG vector store: SentenceTransformers embeddings + a per-document
FAISS index, persisted to disk so it survives an app restart (no external
vector DB / API key required to run this project).
"""

import json
import os

import faiss
import numpy as np

from app.config import settings

os.makedirs(settings.index_dir, exist_ok=True)

_model = None


def _get_model():
    """Lazy-loaded singleton — avoids paying the model-load cost on import
    (e.g. when just running unit tests that don't touch embeddings)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(settings.embedding_model)
    return _model


def _paths(document_id: str) -> tuple[str, str]:
    base = os.path.join(settings.index_dir, document_id)
    return f"{base}.faiss", f"{base}.chunks.json"


def delete_index(document_id: str) -> None:
    """Remove a document's persisted FAISS index + chunk text from disk --
    the vector-store half of document deletion/redaction (see
    app/retention.py). Safe to call even if the index was never built."""
    for path in _paths(document_id):
        if os.path.exists(path):
            os.remove(path)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    return vectors / norms


def build_and_persist_index(document_id: str, chunks: list[str]) -> None:
    model = _get_model()
    embeddings = _normalize(np.asarray(model.encode(chunks), dtype="float32"))

    index = faiss.IndexFlatIP(embeddings.shape[1])  # cosine similarity via normalized inner product
    index.add(embeddings)

    index_path, chunks_path = _paths(document_id)
    faiss.write_index(index, index_path)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f)


def search(document_id: str, query: str, top_k: int = 3) -> list[tuple[int, str]]:
    """Return the top-k (chunk_index, chunk_text) pairs for `query`, ranked
    by cosine similarity. Indices are positions into the document's chunk
    list as persisted by build_and_persist_index -- used by the evaluation
    harness (app/evaluation/metrics.py) to compute rank-aware retrieval
    metrics (Precision@K, Recall@K, MRR) against keyword-labeled ground
    truth."""
    index_path, chunks_path = _paths(document_id)
    if not os.path.exists(index_path):
        raise ValueError(f"No index found for document_id={document_id!r}. Ingest it first.")

    index = faiss.read_index(index_path)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    model = _get_model()
    query_vec = _normalize(np.asarray(model.encode([query]), dtype="float32"))
    top_k = min(top_k, len(chunks))
    _, indices = index.search(query_vec, top_k)

    return [(int(i), chunks[i]) for i in indices[0] if 0 <= i < len(chunks)]


def query_top_chunks(document_id: str, query: str, top_k: int = 3) -> str:
    return "\n\n".join(chunk for _, chunk in search(document_id, query, top_k))


def load_chunks(document_id: str) -> list[str]:
    _, chunks_path = _paths(document_id)
    with open(chunks_path, "r", encoding="utf-8") as f:
        return json.load(f)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Public, normalized embeddings for arbitrary text, reusing the same
    lazily-loaded SentenceTransformer singleton as the index itself. Used by
    app/evaluation/metrics.py for embedding-based semantic similarity (answer
    relevance, correctness) without loading a second model."""
    model = _get_model()
    return _normalize(np.asarray(model.encode(list(texts)), dtype="float32"))


def cosine_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    vecs = embed_texts([text_a, text_b])
    return float(np.dot(vecs[0], vecs[1]))
