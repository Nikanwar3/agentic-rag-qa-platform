"""
LLM-as-a-judge grading, driven by a configurable rubric
(config/eval_rubric.yaml by default -- EVAL_RUBRIC_PATH to override).

Each criterion in the rubric becomes one line of the grading prompt; the
judge model is asked to return per-criterion numeric scores plus a short
rationale as JSON. When no GROQ_API_KEY is configured (or the judge model's
response can't be parsed as the expected JSON), grading falls back to a
deterministic heuristic built from the same embedding-similarity signals
used elsewhere in app/evaluation/metrics.py, so the judge always returns a
usable verdict rather than raising.
"""

import json
import os
import re
from dataclasses import dataclass

import yaml

from app import llm_client
from app.config import settings
from app.vector_store import cosine_similarity

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_DEFAULT_SCALE = {"min": 1, "max": 5}


@dataclass
class JudgeResult:
    criterion_scores: dict[str, float]
    overall_score: float
    rationale: str
    passed: bool
    source: str  # "llm" | "heuristic" -- which path produced this verdict


def load_rubric(path: str | None = None) -> dict:
    path = path or settings.eval_rubric_path
    if not os.path.isabs(path):
        path = os.path.join(_PROJECT_ROOT, path)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_prompt(question: str, context: str, answer: str, expected_answer: str, rubric: dict) -> str:
    scale = rubric.get("scale", _DEFAULT_SCALE)
    criteria_lines = "\n".join(
        f"- {name} (weight {spec['weight']}): {spec['description']}"
        for name, spec in rubric["criteria"].items()
    )
    return (
        f"You are grading a retrieval-augmented QA system's answer. Score each "
        f"criterion below on a scale from {scale['min']} to {scale['max']} "
        f"({scale['max']} = fully satisfies the criterion).\n\n"
        f"Criteria:\n{criteria_lines}\n\n"
        f"Question: {question}\n\n"
        f"Retrieved context:\n{context or '(no context retrieved)'}\n\n"
        f"Reference answer: {expected_answer or '(none provided)'}\n\n"
        f"System's answer: {answer}\n\n"
        "Reply with ONLY a JSON object, no other text, of the exact form:\n"
        '{"scores": {"<criterion_name>": <number>, ...}, "rationale": "<one sentence>"}'
    )


def _parse_json_object(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _weighted_overall(scores: dict[str, float], rubric: dict) -> float:
    total_weight = sum(rubric["criteria"][name]["weight"] for name in scores)
    if total_weight == 0:
        return 0.0
    return sum(scores[name] * rubric["criteria"][name]["weight"] for name in scores) / total_weight


def _scale_unit_interval(value: float, scale: dict) -> float:
    """Map a [0, 1] similarity score onto the rubric's [min, max] scale."""
    return scale["min"] + value * (scale["max"] - scale["min"])


def _heuristic_judge(question: str, context: str, answer: str, expected_answer: str, rubric: dict) -> JudgeResult:
    scale = rubric.get("scale", _DEFAULT_SCALE)

    relevance = max(0.0, min(1.0, cosine_similarity(question, answer))) if answer.strip() else 0.0
    faithfulness = max(0.0, min(1.0, cosine_similarity(answer, context))) if context.strip() and answer.strip() else 0.0
    correctness = (
        max(0.0, min(1.0, cosine_similarity(answer, expected_answer)))
        if expected_answer.strip() and answer.strip()
        else relevance
    )
    completeness = correctness  # no independent signal without a reference breakdown; reuse correctness

    unit_scores = {
        "correctness": correctness, "faithfulness": faithfulness,
        "relevance": relevance, "completeness": completeness,
    }
    scores = {
        name: round(_scale_unit_interval(unit_scores[name], scale), 2)
        for name in rubric["criteria"]
        if name in unit_scores
    }
    overall = _weighted_overall(scores, rubric)
    threshold = rubric.get("pass_threshold", scale["min"] + 0.6 * (scale["max"] - scale["min"]))
    return JudgeResult(
        criterion_scores=scores, overall_score=overall,
        rationale="Heuristic fallback (no judge LLM configured or response unparsable): "
                  "scored via embedding similarity.",
        passed=overall >= threshold, source="heuristic",
    )


def judge_answer(question: str, context: str, answer: str, expected_answer: str = "",
                  rubric: dict | None = None) -> JudgeResult:
    rubric = rubric or load_rubric()
    prompt = _build_prompt(question, context, answer, expected_answer, rubric)
    raw = llm_client.raw_chat(prompt, max_tokens=300)

    if raw is not None:
        parsed = _parse_json_object(raw)
        if parsed and isinstance(parsed.get("scores"), dict):
            scores = {
                name: float(value) for name, value in parsed["scores"].items()
                if name in rubric["criteria"] and isinstance(value, int | float)
            }
            if scores:
                scale = rubric.get("scale", _DEFAULT_SCALE)
                overall = _weighted_overall(scores, rubric)
                threshold = rubric.get("pass_threshold", scale["min"] + 0.6 * (scale["max"] - scale["min"]))
                return JudgeResult(
                    criterion_scores=scores, overall_score=overall,
                    rationale=str(parsed.get("rationale", "")), passed=overall >= threshold, source="llm",
                )

    return _heuristic_judge(question, context, answer, expected_answer, rubric)
