"""
Hallucination detection / groundedness checking: verify that every claim in
a generated answer is actually supported by the retrieved context, and flag
answers that aren't.

Claims are approximated as sentences (good enough for the short, 1-2
sentence answers app/llm_client.py's generate_answer produces). Each claim
is checked against the context via app.llm_client.check_grounded, which
itself degrades to a keyword-overlap heuristic in mock mode -- so this runs
with or without a real LLM, same as the rest of the pipeline.
"""

import re
from dataclasses import dataclass

from app import llm_client

_REFUSAL_MARKERS = ("not mentioned in the document", "cannot answer", "i don't know")


def split_into_claims(answer: str) -> list[str]:
    if not answer.strip():
        return []
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    return [s.strip() for s in sentences if s.strip()]


@dataclass
class GroundednessResult:
    claims: list[str]
    grounded: list[bool]
    unsupported_claims: list[str]
    groundedness_score: float  # fraction of claims that are grounded, in [0, 1]


def assess_groundedness(answer: str, context: str) -> GroundednessResult:
    claims = split_into_claims(answer)
    if not claims:
        return GroundednessResult(claims=[], grounded=[], unsupported_claims=[], groundedness_score=1.0)

    # A refusal makes no factual claim about the document, so it is trivially
    # grounded -- the alternative (checking "not mentioned..." against the
    # context) would unfairly penalize the system for correctly declining to
    # answer an out-of-scope question.
    if any(marker in answer.lower() for marker in _REFUSAL_MARKERS):
        return GroundednessResult(
            claims=claims, grounded=[True] * len(claims), unsupported_claims=[], groundedness_score=1.0,
        )

    if not context.strip():
        return GroundednessResult(
            claims=claims, grounded=[False] * len(claims), unsupported_claims=list(claims), groundedness_score=0.0,
        )

    grounded = [llm_client.check_grounded(claim, context) for claim in claims]
    unsupported = [claim for claim, is_grounded in zip(claims, grounded) if not is_grounded]
    score = sum(grounded) / len(grounded)
    return GroundednessResult(claims=claims, grounded=grounded, unsupported_claims=unsupported, groundedness_score=score)


def flag_hallucinations(answer: str, context: str, threshold: float = 0.6) -> dict:
    """Convenience wrapper returning a JSON-serializable verdict, used by
    both app/main.py (per live query) and scripts/run_evaluation.py (per
    offline eval question)."""
    result = assess_groundedness(answer, context)
    return {
        "groundedness_score": result.groundedness_score,
        "num_claims": len(result.claims),
        "num_unsupported": len(result.unsupported_claims),
        "unsupported_claims": result.unsupported_claims,
        "flagged": result.groundedness_score < threshold,
    }
