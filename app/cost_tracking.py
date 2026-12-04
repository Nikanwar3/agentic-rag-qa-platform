"""
Token usage and per-query cost tracking.

app/llm_client.py records one TokenUsage entry per LLM call (real usage from
the API response when a GROQ_API_KEY is configured, otherwise a heuristic
token estimate in mock mode -- same "always runs, degrades gracefully"
philosophy as the rest of the client). Call sites collect those entries with
the `track()` context manager and report totals; app/main.py uses this to
attach per-query token/cost figures to /query responses and to query_logs.

The price table (config/pricing.yaml) is loaded once and cached; edit that
file to reflect new provider pricing without touching any code.
"""

import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import yaml

from app.config import settings

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_pricing_cache: dict | None = None
_pricing_lock = threading.Lock()


@dataclass
class TokenUsage:
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    estimated: bool  # True if token counts are heuristic, not provider-reported

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


_usage_ctx: ContextVar[list[TokenUsage] | None] = ContextVar("llm_usage", default=None)


def _load_pricing_table() -> dict:
    global _pricing_cache
    if _pricing_cache is not None:
        return _pricing_cache
    with _pricing_lock:
        if _pricing_cache is None:
            path = settings.pricing_table_path
            if not os.path.isabs(path):
                path = os.path.join(_PROJECT_ROOT, path)
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            _pricing_cache = data.get("models", {})
    return _pricing_cache


def price_for_model(model: str) -> dict:
    table = _load_pricing_table()
    if model in table:
        return table[model]
    for key, prices in table.items():
        if key != "default" and model.startswith(key):
            return prices
    return table.get("default", {"prompt_price_per_1k": 0.0, "completion_price_per_1k": 0.0})


def estimate_tokens(text: str) -> int:
    """Rough token-count heuristic (~4 characters per token, English text)
    used when no real provider usage figure is available (mock mode, or a
    provider that doesn't report usage). Good enough for relative cost
    comparisons across configs, not an exact billing reconciliation."""
    if not text:
        return 0
    return max(1, round(len(text) / 4))


def compute_cost(prompt_tokens: int, completion_tokens: int, model: str) -> float:
    prices = price_for_model(model)
    return (
        prompt_tokens / 1000 * prices.get("prompt_price_per_1k", 0.0)
        + completion_tokens / 1000 * prices.get("completion_price_per_1k", 0.0)
    )


def record(model: str, prompt_tokens: int, completion_tokens: int, estimated: bool) -> TokenUsage:
    """Build a TokenUsage entry, compute its cost, and append it to the
    currently-active tracking context (if any -- see track())."""
    usage = TokenUsage(
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=compute_cost(prompt_tokens, completion_tokens, model),
        estimated=estimated,
    )
    bucket = _usage_ctx.get()
    if bucket is not None:
        bucket.append(usage)
    return usage


@contextmanager
def track():
    """Context manager that collects every TokenUsage recorded by llm_client
    calls made within it (across threads started via asyncio.to_thread,
    since ContextVar propagates to copy_context-run callables)."""
    token = _usage_ctx.set([])
    try:
        yield _usage_ctx.get()
    finally:
        _usage_ctx.reset(token)


def summarize(entries: list[TokenUsage]) -> dict:
    return {
        "prompt_tokens": sum(e.prompt_tokens for e in entries),
        "completion_tokens": sum(e.completion_tokens for e in entries),
        "total_tokens": sum(e.total_tokens for e in entries),
        "cost_usd": sum(e.cost_usd for e in entries),
        "num_llm_calls": len(entries),
    }


# Exposed for other modules (e.g. app/evaluation) that want the raw list type.
UsageList = list[TokenUsage]
__all__ = ["TokenUsage", "compute_cost", "estimate_tokens", "price_for_model", "record", "summarize", "track"]
