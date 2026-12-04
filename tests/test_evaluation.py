"""Evaluation harness internals: retrieval/generation metrics, hallucination
detection, LLM-as-judge grading, and cost tracking -- plus an end-to-end
smoke test of scripts/run_evaluation.py's per-config evaluation over a small
slice of the real benchmark dataset."""

from app import cost_tracking, llm_client
from app.evaluation.hallucination import assess_groundedness, flag_hallucinations
from app.evaluation.judge import judge_answer, load_rubric
from app.evaluation.metrics import (
    contains_any,
    correctness_score,
    evaluate_retrieval,
)

CONTEXT = "Employees may work remotely up to five days a week, subject to manager approval."


def test_contains_any():
    assert contains_any("The stipend is 15,000 INR", ["15,000"])
    assert not contains_any("Nothing relevant here", ["15,000"])
    assert not contains_any("anything", [])


def test_evaluate_retrieval_precision_recall_mrr():
    corpus = [
        "Employees may work remotely up to five days a week.",
        "Health insurance begins after 90 days of employment.",
        "The annual learning stipend is INR 15,000.",
    ]
    # Top-2 retrieved: first chunk (relevant to "five") then an irrelevant one.
    retrieved = [corpus[0], corpus[1]]
    result = evaluate_retrieval(retrieved, ["five"], corpus)
    assert result is not None
    assert result.precision_at_k == 0.5  # 1 relevant out of 2 retrieved
    assert result.recall_at_k == 1.0  # only 1 relevant chunk exists in the corpus, and it was retrieved
    assert result.reciprocal_rank == 1.0  # relevant chunk was rank 1


def test_evaluate_retrieval_returns_none_without_keywords():
    assert evaluate_retrieval(["anything"], [], ["anything"]) is None


def test_evaluate_retrieval_returns_none_when_corpus_has_no_relevant_chunk():
    assert evaluate_retrieval(["x"], ["unobtainium"], ["x", "y"]) is None


def test_correctness_score_rewards_keyword_hit():
    high = correctness_score("Employees get five remote days.", "five days a week", ["five"])
    low = correctness_score("Totally unrelated sentence.", "five days a week", ["five"])
    assert high > low


def test_assess_groundedness_refusal_is_trivially_grounded():
    result = assess_groundedness("Not mentioned in the document.", "")
    assert result.groundedness_score == 1.0
    assert result.unsupported_claims == []


def test_assess_groundedness_empty_context_is_ungrounded():
    result = assess_groundedness("The company offers unlimited vacation.", "")
    assert result.groundedness_score == 0.0
    assert result.unsupported_claims


def test_flag_hallucinations_grounded_answer_not_flagged():
    verdict = flag_hallucinations("Employees may work remotely up to five days a week.", CONTEXT)
    assert verdict["flagged"] is False
    assert verdict["groundedness_score"] == 1.0


def test_flag_hallucinations_fabricated_answer_is_flagged():
    verdict = flag_hallucinations("The company offers a company yacht for every employee.", CONTEXT)
    assert verdict["flagged"] is True


def test_judge_answer_uses_heuristic_fallback_without_api_key():
    rubric = load_rubric()
    result = judge_answer(
        question="How many days a week can employees work remotely?",
        context=CONTEXT,
        answer="Employees may work remotely up to five days a week.",
        expected_answer="Employees may work remotely up to five days a week, subject to manager approval.",
        rubric=rubric,
    )
    assert result.source == "heuristic"
    assert set(result.criterion_scores) == set(rubric["criteria"])
    scale = rubric["scale"]
    assert scale["min"] <= result.overall_score <= scale["max"]


def test_cost_tracking_records_usage_for_mock_llm_calls():
    with cost_tracking.track() as entries:
        llm_client.generate_answer("How many remote days?", CONTEXT)
    summary = cost_tracking.summarize(entries)
    assert summary["num_llm_calls"] >= 1
    assert summary["prompt_tokens"] > 0
    assert summary["cost_usd"] >= 0


def test_evaluate_config_end_to_end_on_small_sample():
    from scripts.run_evaluation import evaluate_config, load_eval_set, load_sample_text

    text = load_sample_text()
    eval_set = load_eval_set()[:6]

    metrics = evaluate_config({"chunk_size": 500, "top_k": 3}, text, eval_set)

    assert 0.0 <= metrics["hit_rate"] <= 1.0
    assert 0.0 <= metrics["answer_accuracy"] <= 1.0
    assert 0.0 <= metrics["precision_at_k"] <= 1.0
    assert 0.0 <= metrics["recall_at_k"] <= 1.0
    assert 0.0 <= metrics["mrr"] <= 1.0
    assert 0.0 <= metrics["faithfulness"] <= 1.0
    assert metrics["token_usage"]["num_llm_calls"] >= len(eval_set)
    assert len(metrics["per_question"]) == len(eval_set)
