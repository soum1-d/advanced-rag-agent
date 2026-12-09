"""Unit tests for complexity-based Ollama (easy) -> Gemini (complex) routing."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest

from rag_agent.schemas import ChatMessage, RetrievedChunk


def _chunk(text: str = "short text", score: float = 0.85) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1",
        doc_id="d1",
        source="doc.pdf",
        text=text,
        page_number=1,
        score=score,
    )


@pytest.mark.unit
def test_classify_query_complexity_routes_easy_and_complex() -> None:
    """Short factual questions route easy; analytical/multi-doc route complex."""
    from rag_agent.providers.router import classify_query_complexity

    easy = classify_query_complexity(
        question="What is the port for Qdrant?",
        history=[],
        chunks=[_chunk()],
    )
    assert easy.tier == "easy"

    complex_kw = classify_query_complexity(
        question="Compare Qdrant RRF vs cosine similarity and explain trade-offs.",
        history=[],
        chunks=[_chunk()],
    )
    assert complex_kw.tier == "complex"

    complex_history = classify_query_complexity(
        question="What did it say?",
        history=[ChatMessage(role="user", content=f"turn {i}") for i in range(4)],
        chunks=[_chunk()],
    )
    assert complex_history.tier == "complex"

    complex_docs = classify_query_complexity(
        question="What is the SLA?",
        history=[],
        chunks=[_chunk()],
        doc_ids=["d1", "d2"],
    )
    assert complex_docs.tier == "complex"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_routed_llm_provider_selects_and_falls_back() -> None:
    """RoutedLLMProvider uses easy provider first and falls back to complex."""
    from rag_agent.providers.router import RoutedLLMProvider

    easy_llm = MagicMock()
    easy_llm.provider_name = "ollama"
    easy_llm.model = "llama3.2"
    easy_llm.complete = AsyncMock(return_value="easy answer")

    async def _easy_stream(*_args, **_kwargs) -> AsyncIterator[str]:
        raise ConnectionError("Ollama offline")
        yield ""

    easy_llm.stream = _easy_stream

    complex_llm = MagicMock()
    complex_llm.provider_name = "gemini"
    complex_llm.model = "gemini-2.5-flash"
    complex_llm.complete = AsyncMock(return_value="complex answer")

    async def _complex_stream(*_args, **_kwargs) -> AsyncIterator[str]:
        yield "fallback "
        yield "from gemini"

    complex_llm.stream = _complex_stream

    router = RoutedLLMProvider(
        easy_provider=easy_llm,
        complex_provider=complex_llm,
        fallback_on_error=True,
    )
    # Default/easy complete uses easy_llm
    assert await router.complete([{"role": "user", "content": "hi"}]) == "easy answer"

    # Tier=complex uses complex_llm directly
    assert (
        await router.complete(
            [{"role": "user", "content": "compare A vs B"}], tier="complex"
        )
        == "complex answer"
    )

    # Tier=easy stream falls back cleanly when Ollama is offline
    parts = [
        delta
        async for delta in router.stream(
            [{"role": "user", "content": "hi"}], tier="easy"
        )
    ]
    assert "".join(parts) == "fallback from gemini"


@pytest.mark.unit
def test_factory_builds_routed_provider_when_enabled() -> None:
    """Settings(ai_provider='router') returns RoutedLLMProvider."""
    from rag_agent.config import Settings
    from rag_agent.providers.factory import build_llm_provider
    from rag_agent.providers.router import RoutedLLMProvider

    settings = Settings(ai_provider="router", gemini_api_key="gm-test")
    provider = build_llm_provider(settings)
    assert isinstance(provider, RoutedLLMProvider)
    assert provider.easy_provider.provider_name == "ollama"
    assert provider.complex_provider.provider_name == "gemini"
