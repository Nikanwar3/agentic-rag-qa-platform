"""
Offline evaluation harness: for each (chunk_size, top_k) config, rebuild the
index over data/sample_document.txt, run every question in data/eval_qa.json
through the real retrieval + generation pipeline, and compute:

  - retrieval:     hit_rate, Precision@K, Recall@K, MRR
                    (app/evaluation/metrics.py:evaluate_retrieval)
  - generation:    answer_accuracy (keyword match), faithfulness,
                    answer_relevance, correctness
                    (app/evaluation/metrics.py:evaluate_generation)
  - hallucination: per-answer groundedness score + flagged-answer count
                    (app/evaluation/hallucination.py)
  - cost:          total/avg token usage and $ cost across the sweep
                    (app/cost_tracking.py)

Results are logged to MLflow (one run per config) and the SQL
evaluation_runs table, and a timestamped JSON + human-readable report is
written to results/ (plus results/latest.{json,txt}). A sample of questions
for the best config is additionally graded by an LLM-as-a-judge
(app/evaluation/judge.py) against a configurable rubric
(config/eval_rubric.yaml).

Run with:
    python scripts/run_evaluation.py              # full sweep (4 configs x 104 questions)
    python scripts/run_evaluation.py --quick       # 1 config x 20 questions, for CI

Then compare configs with:
    mlflow ui --backend-store-uri sqlite:///./data/mlflow.db
"""

import argparse
import json
import os
import statistics
import sys
import time
from datetime import UTC, datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import cost_tracking, llm_client, mlflow_tracker
from app.config import settings
from app.database import init_db, log_evaluation_run
from app.document_processor import chunk_text
from app.evaluation import judge as judge_module
from app.evaluation.hallucination import flag_hallucinations
from app.evaluation.metrics import (
    contains_any,
    evaluate_generation,
    evaluate_retrieval,
    mean,
)
from app.vector_store import build_and_persist_index, search

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")

CONFIGS = [
    {"chunk_size": 300, "top_k": 2},
    {"chunk_size": 500, "top_k": 3},
    {"chunk_size": 800, "top_k": 3},
    {"chunk_size": 500, "top_k": 5},
]
QUICK_CONFIGS = [{"chunk_size": 500, "top_k": 3}]


def load_eval_set() -> list[dict]:
    with open(os.path.join(DATA_DIR, "eval_qa.json"), encoding="utf-8") as f:
        return json.load(f)


def load_sample_text() -> str:
    with open(os.path.join(DATA_DIR, "sample_document.txt"), encoding="utf-8") as f:
        return f.read()


def _is_correct(answer: str, keywords: list[str], is_answerable: bool) -> bool:
    if contains_any(answer, keywords):
        return True
    return not is_answerable and "not mentioned" in answer.lower()


def evaluate_config(config: dict, text: str, eval_set: list[dict]) -> dict:
    document_id = f"eval-{config['chunk_size']}-{config['top_k']}"
    chunks = chunk_text(text, chunk_size=config["chunk_size"], overlap=settings.chunk_overlap)
    build_and_persist_index(document_id, chunks)

    hits = correct = 0
    latencies: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    rrs: list[float] = []
    faithfulnesses: list[float] = []
    relevances: list[float] = []
    correctnesses: list[float] = []
    groundedness_scores: list[float] = []
    num_flagged = 0
    per_question = []

    with cost_tracking.track() as usage_entries:
        for item in eval_set:
            start = time.time()
            retrieved = search(document_id, item["question"], top_k=config["top_k"])
            retrieved_texts = [chunk for _, chunk in retrieved]
            context = "\n\n".join(retrieved_texts)
            answer = llm_client.generate_answer(item["question"], context)
            latencies.append((time.time() - start) * 1000)

            keywords = item.get("expected_keywords", [])
            is_answerable = item.get("is_answerable", True)

            if contains_any(context, keywords):
                hits += 1
            if _is_correct(answer, keywords, is_answerable):
                correct += 1

            retrieval_result = evaluate_retrieval(retrieved_texts, keywords, chunks)
            if retrieval_result is not None:
                precisions.append(retrieval_result.precision_at_k)
                recalls.append(retrieval_result.recall_at_k)
                rrs.append(retrieval_result.reciprocal_rank)

            gen = evaluate_generation(item["question"], answer, context, item.get("expected_answer", ""), keywords)
            faithfulnesses.append(gen.faithfulness)
            relevances.append(gen.answer_relevance)
            correctnesses.append(gen.correctness)

            verdict = flag_hallucinations(answer, context)
            groundedness_scores.append(verdict["groundedness_score"])
            num_flagged += int(verdict["flagged"])

            per_question.append({
                "question": item["question"],
                "question_type": item.get("question_type", "factual"),
                "answer": answer,
                "groundedness_score": verdict["groundedness_score"],
                "flagged_hallucination": verdict["flagged"],
            })

    usage_summary = cost_tracking.summarize(usage_entries)
    n = len(eval_set)
    return {
        "hit_rate": hits / n,
        "answer_accuracy": correct / n,
        "avg_latency_ms": statistics.mean(latencies),
        "num_chunks": len(chunks),
        "precision_at_k": mean(precisions),
        "recall_at_k": mean(recalls),
        "mrr": mean(rrs),
        "faithfulness": mean(faithfulnesses),
        "answer_relevance": mean(relevances),
        "correctness": mean(correctnesses),
        "avg_groundedness_score": mean(groundedness_scores),
        "num_hallucinations_flagged": num_flagged,
        "token_usage": usage_summary,
        "per_question": per_question,
    }


def run_judge_sample(config: dict, eval_set: list[dict], sample_size: int) -> dict:
    """Grade a sample of (question, answer) pairs from `config`'s already-built
    index with the configurable LLM-as-a-judge rubric."""
    document_id = f"eval-{config['chunk_size']}-{config['top_k']}"
    rubric = judge_module.load_rubric()
    sample = eval_set[:sample_size]
    results = []
    for item in sample:
        retrieved = search(document_id, item["question"], top_k=config["top_k"])
        context = "\n\n".join(chunk for _, chunk in retrieved)
        answer = llm_client.generate_answer(item["question"], context)
        verdict = judge_module.judge_answer(item["question"], context, answer, item.get("expected_answer", ""), rubric)
        results.append({
            "question": item["question"],
            "overall_score": verdict.overall_score,
            "criterion_scores": verdict.criterion_scores,
            "passed": verdict.passed,
            "source": verdict.source,
        })
    overall_scores = [r["overall_score"] for r in results]
    return {
        "rubric_path": settings.eval_rubric_path,
        "num_sampled": len(results),
        "avg_overall_score": mean(overall_scores),
        "pass_rate": mean([1.0 if r["passed"] else 0.0 for r in results]),
        "results": results,
    }


def _report_text(report: dict) -> str:
    lines = [f"Agentic RAG QA Platform -- Evaluation Report ({report['generated_at']})", "=" * 60, ""]
    if report["mock_mode"]:
        lines.append("(mock-LLM mode: no GROQ_API_KEY configured)")
        lines.append("")

    for result in report["configs"]:
        lines.append(
            f"chunk_size={result['chunk_size']} top_k={result['top_k']}: "
            f"hit_rate={result['hit_rate']:.2f} answer_accuracy={result['answer_accuracy']:.2f} "
            f"precision@k={result['precision_at_k']:.2f} recall@k={result['recall_at_k']:.2f} "
            f"mrr={result['mrr']:.2f}"
        )
        lines.append(
            f"    faithfulness={result['faithfulness']:.2f} "
            f"answer_relevance={result['answer_relevance']:.2f} correctness={result['correctness']:.2f} "
            f"avg_groundedness={result['avg_groundedness_score']:.2f} "
            f"hallucinations_flagged={result['num_hallucinations_flagged']}"
        )
        lines.append(
            f"    avg_latency_ms={result['avg_latency_ms']:.1f} "
            f"cost_usd={result['token_usage']['cost_usd']:.6f} tokens={result['token_usage']['total_tokens']}"
        )
        lines.append("")

    best = report["best_config"]
    lines.append(f"Best config: chunk_size={best['chunk_size']} top_k={best['top_k']}")
    lines.append("")

    judge_report = report.get("judge")
    if judge_report is not None:
        lines.append(f"LLM-as-judge (rubric: {judge_report['rubric_path']}, n={judge_report['num_sampled']}):")
        lines.append(
            f"    avg_overall_score={judge_report['avg_overall_score']:.2f} "
            f"pass_rate={judge_report['pass_rate']:.2f}"
        )
        lines.append("")

    return "\n".join(lines)


def write_reports(report: dict) -> tuple[str, str]:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    text = _report_text(report)

    json_path = os.path.join(RESULTS_DIR, f"eval_report_{timestamp}.json")
    txt_path = os.path.join(RESULTS_DIR, f"eval_report_{timestamp}.txt")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)

    # "latest" copies so CI / local scripts can find the most recent report
    # without parsing timestamps.
    with open(os.path.join(RESULTS_DIR, "latest.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "latest.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    return json_path, txt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the offline RAG evaluation harness.")
    parser.add_argument("--quick", action="store_true", help="Small config/question subset (for CI).")
    parser.add_argument("--judge-sample-size", type=int, default=15, help="Questions to grade with the LLM judge.")
    args = parser.parse_args()

    init_db()
    text = load_sample_text()
    eval_set = load_eval_set()
    configs = QUICK_CONFIGS if args.quick else CONFIGS
    if args.quick:
        eval_set = eval_set[:20]

    print(f"Evaluating {len(configs)} config(s) over {len(eval_set)} questions...")
    if not settings.groq_api_key:
        print("NOTE: GROQ_API_KEY not set -- running in mock-LLM mode (heuristic answers/judge).\n")

    results = []
    for config in configs:
        run_name = f"eval-chunk{config['chunk_size']}-top{config['top_k']}"
        with mlflow_tracker.start_run(run_name=run_name):
            mlflow_tracker.log_params({
                "chunk_size": config["chunk_size"], "top_k": config["top_k"],
                "embedding_model": settings.embedding_model, "llm_model": settings.llm_model,
            })
            metrics = evaluate_config(config, text, eval_set)
            mlflow_tracker.log_metrics({k: v for k, v in metrics.items() if isinstance(v, int | float)})
            mlflow_run_id = mlflow_tracker.active_run_id()

        log_evaluation_run(
            run_name=run_name, chunk_size=config["chunk_size"], top_k=config["top_k"],
            embedding_model=settings.embedding_model, hit_rate=metrics["hit_rate"],
            answer_accuracy=metrics["answer_accuracy"], avg_latency_ms=metrics["avg_latency_ms"],
            mlflow_run_id=mlflow_run_id, precision_at_k=metrics["precision_at_k"],
            recall_at_k=metrics["recall_at_k"], mrr=metrics["mrr"], faithfulness=metrics["faithfulness"],
            answer_relevance=metrics["answer_relevance"], correctness=metrics["correctness"],
        )
        results.append({**config, **metrics, "run_name": run_name})
        print(
            f"  {run_name}: hit_rate={metrics['hit_rate']:.2f} answer_accuracy={metrics['answer_accuracy']:.2f} "
            f"precision@k={metrics['precision_at_k']:.2f} recall@k={metrics['recall_at_k']:.2f} "
            f"mrr={metrics['mrr']:.2f} faithfulness={metrics['faithfulness']:.2f}"
        )

    best = max(results, key=lambda r: (r["answer_accuracy"], r["hit_rate"]))
    print(
        f"\nBest config: chunk_size={best['chunk_size']} top_k={best['top_k']} "
        f"(answer_accuracy={best['answer_accuracy']:.2f}, hit_rate={best['hit_rate']:.2f})"
    )

    judge_sample_size = min(5, len(eval_set)) if args.quick else min(args.judge_sample_size, len(eval_set))
    print(f"\nRunning LLM-as-judge on {judge_sample_size} sampled question(s) against the best config...")
    judge_report = run_judge_sample(best, eval_set, judge_sample_size)
    print(f"  avg_overall_score={judge_report['avg_overall_score']:.2f} pass_rate={judge_report['pass_rate']:.2f}")

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "num_questions": len(eval_set),
        "mock_mode": not bool(settings.groq_api_key),
        "configs": results,
        "best_config": {"chunk_size": best["chunk_size"], "top_k": best["top_k"]},
        "judge": judge_report,
    }
    json_path, txt_path = write_reports(report)
    print(f"\nWrote reports to {json_path} and {txt_path}")
    print(f"View full MLflow comparison with: mlflow ui --backend-store-uri {settings.mlflow_tracking_uri}")


if __name__ == "__main__":
    main()
