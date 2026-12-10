"""Structured JSON telemetry for stage latency, tokens, and estimated USD cost."""

from typing import Any

import structlog

MODEL_COST_PER_1K: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.00015, 0.00060),
    "gemini-3.5-flash": (0.00030, 0.00250),
    "llama3.2": (0.0, 0.0),
}


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Estimate USD cost for a completion call."""
    in_rate, out_rate = MODEL_COST_PER_1K.get(model, (0.0, 0.0))
    return round(
        (prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate,
        6,
    )


def emit_stage_metrics(
    *,
    request_id: str,
    event_id: str = "",
    model: str = "gemini-3.5-flash-lite",
    parse_ms: float = 0.0,
    embed_ms: float = 0.0,
    retrieve_ms: float = 0.0,
    rerank_ms: float = 0.0,
    llm_ms: float = 0.0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> dict[str, Any]:
    """Emit structured stage-latency and cost telemetry via structlog."""
    payload: dict[str, Any] = {
        "request_id": request_id,
        "event_id": event_id,
        "model": model,
        "parse_ms": round(parse_ms, 2),
        "embed_ms": round(embed_ms, 2),
        "retrieve_ms": round(retrieve_ms, 2),
        "rerank_ms": round(rerank_ms, 2),
        "llm_ms": round(llm_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "estimated_usd": estimate_cost_usd(model, prompt_tokens, completion_tokens),
    }
    logger = structlog.get_logger("rag_agent.telemetry")
    logger.info("rag.stage_metrics", **payload)
    return payload
