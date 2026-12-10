"""Unit tests for structured telemetry and cost estimation."""

import pytest


@pytest.mark.unit
def test_emit_stage_metrics_computes_cost_and_excludes_secrets() -> None:
    """Telemetry payload includes stage latencies, tokens, and USD cost."""
    from rag_agent.telemetry import emit_stage_metrics

    payload = emit_stage_metrics(
        request_id="req-123",
        event_id="evt-456",
        model="gemini-3.5-flash-lite",
        parse_ms=12.345,
        embed_ms=45.6,
        retrieve_ms=18.2,
        rerank_ms=9.1,
        llm_ms=210.5,
        prompt_tokens=1000,
        completion_tokens=500,
    )
    assert payload["request_id"] == "req-123"
    assert payload["parse_ms"] == 12.35
    assert payload["estimated_usd"] == pytest.approx(0.00045)
    assert "api_key" not in payload
