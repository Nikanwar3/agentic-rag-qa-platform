"""Evaluation harness internals: retrieval/generation metrics, hallucination
/ groundedness checks, and LLM-as-a-judge grading. Orchestrated end to end by
scripts/run_evaluation.py; also reusable directly against live query results
(app/main.py uses app.evaluation.hallucination for per-query groundedness)."""
