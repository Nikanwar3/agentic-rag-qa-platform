"""
Retrieval and generation metrics for the evaluation harness
(scripts/run_evaluation.py).

Retrieval ground truth is keyword-based: a chunk is "relevant" to a question
if it contains at least one of the question's `expected_keywords` (the same
signal data/eval_qa.json already carries, and the same one the pre-existing
hit_rate metric used). That keeps relevance labels valid across any
chunk_size/top_k configuration -- no chunk ids baked into the dataset -- at
the cost of being a proxy for human relevance judgments rather than the
judgments themselves, which is the standard tradeoff for a synthetic,
keyword-labeled benchmark.

Generation metrics are reference-based (correctness, against
expected_answer/expected_keywords) and reference-free (answer relevance,
via embedding cosine similarity against the question; faithfulness, via
app.evaluation.hallucination's groundedness check against retrieved context).
"""

from dataclasses import dataclass

from app.evaluation.hallucination import assess_groundedness
from app.vector_store import cosine_similarity


def contains_any(text: str, keywords: list[str]) -> bool:
    if not keywords:
        return False
    text_lower = text.lower()
    return any(kw.lower() in text_lower for kw in keywords)


@dataclass
class RetrievalResult:
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    num_relevant_retrieved: int
    num_relevant_total: int


def evaluate_retrieval(
    retrieved_chunks: list[str], expected_keywords: list[str], all_corpus_chunks: list[str],
) -> RetrievalResult | None:
    """Precision@K, Recall@K, and the reciprocal rank of the first relevant
    hit, for one question. Returns None when the question has no keyword
    labels (e.g. an out-of-scope question, where "no chunk is relevant" is
    the correct retrieval outcome and isn't meaningfully scored this way)."""
    if not expected_keywords:
        return None

    total_relevant = sum(1 for c in all_corpus_chunks if contains_any(c, expected_keywords))
    if total_relevant == 0:
        return None

    relevance_mask = [contains_any(c, expected_keywords) for c in retrieved_chunks]
    num_relevant_retrieved = sum(relevance_mask)

    precision = num_relevant_retrieved / len(retrieved_chunks) if retrieved_chunks else 0.0
    recall = num_relevant_retrieved / total_relevant

    reciprocal_rank = 0.0
    for rank, is_relevant in enumerate(relevance_mask, start=1):
        if is_relevant:
            reciprocal_rank = 1.0 / rank
            break

    return RetrievalResult(
        precision_at_k=precision,
        recall_at_k=recall,
        reciprocal_rank=reciprocal_rank,
        num_relevant_retrieved=num_relevant_retrieved,
        num_relevant_total=total_relevant,
    )


def answer_relevance(question: str, answer: str) -> float:
    """How well does the answer address the question, independent of whether
    it's factually correct? Embedding cosine similarity between question and
    answer, clipped to [0, 1] (cosine similarity on normalized sentence
    embeddings is typically already >= 0 for related short texts, but
    clipping guards against the rare negative case)."""
    if not answer.strip():
        return 0.0
    return max(0.0, min(1.0, cosine_similarity(question, answer)))


def correctness_score(answer: str, expected_answer: str, expected_keywords: list[str]) -> float:
    """Blend of exact keyword coverage (does the answer mention the expected
    fact at all?) and semantic similarity to the reference answer. Keyword
    coverage is the harder, more reliable signal for short factual answers,
    so it's weighted higher."""
    if not expected_keywords and not expected_answer.strip():
        return 1.0 if not answer.strip() else 0.0

    keyword_hit = 1.0 if contains_any(answer, expected_keywords) else 0.0
    semantic_sim = max(0.0, min(1.0, cosine_similarity(answer, expected_answer))) if expected_answer.strip() else 0.0
    return 0.7 * keyword_hit + 0.3 * semantic_sim


def faithfulness_score(answer: str, context: str) -> float:
    """Fraction of the answer's claims that are grounded in retrieved
    context -- see app.evaluation.hallucination.assess_groundedness."""
    return assess_groundedness(answer, context).groundedness_score


@dataclass
class GenerationResult:
    faithfulness: float
    answer_relevance: float
    correctness: float


def evaluate_generation(question: str, answer: str, context: str, expected_answer: str,
                         expected_keywords: list[str]) -> GenerationResult:
    return GenerationResult(
        faithfulness=faithfulness_score(answer, context),
        answer_relevance=answer_relevance(question, answer),
        correctness=correctness_score(answer, expected_answer, expected_keywords),
    )


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
