"""Unit tests for native Gemini and Ollama providers."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.unit
@pytest.mark.asyncio
async def test_token_budget_batching_rejects_empty_and_splits_oversized() -> None:
    """Empty inputs must fail fast; oversized batches must split by token budget."""
    from rag_agent.providers.base import ProviderInputError, chunk_by_token_budget

    with pytest.raises(ProviderInputError, match="empty"):
        chunk_by_token_budget(
            [], max_items=10, max_total_tokens=100, max_item_tokens=50
        )

    with pytest.raises(ProviderInputError, match="empty"):
        chunk_by_token_budget(
            ["   ", "\n"], max_items=10, max_total_tokens=100, max_item_tokens=50
        )

    batches = chunk_by_token_budget(
        ["alpha beta gamma", "delta epsilon zeta", "eta theta iota"],
        max_items=2,
        max_total_tokens=20,
        max_item_tokens=15,
    )
    assert len(batches) == 2
    assert sum(len(b) for b in batches) == 3


@pytest.mark.unit
def test_provider_factory_resolves_gemini_and_ollama() -> None:
    """Factory must construct providers for gemini and ollama."""
    from rag_agent.config import Settings
    from rag_agent.providers.factory import build_embedding_provider, build_llm_provider

    for provider_name in ("gemini", "ollama"):
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            ai_provider=provider_name,
            embedding_provider=provider_name,
            gemini_api_key="gm-test",
        )
        embedder = build_embedding_provider(settings)
        llm = build_llm_provider(settings)
        assert embedder.provider_name == provider_name
        assert llm.provider_name == provider_name


@pytest.mark.unit
@pytest.mark.asyncio
async def test_gemini_providers_embed_complete_and_stream() -> None:
    """GeminiEmbeddingProvider and GeminiLLMProvider use google-genai aio."""
    from rag_agent.providers.gemini_provider import (
        GeminiEmbeddingProvider,
        GeminiLLMProvider,
    )

    mock_client = MagicMock()
    mock_client.aio.models.embed_content = AsyncMock(
        return_value=SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])]
        )
    )
    mock_client.aio.models.generate_content = AsyncMock(
        return_value=SimpleNamespace(text="  gemini answer  ")
    )

    async def _fake_stream():
        yield SimpleNamespace(text="hello ")
        yield SimpleNamespace(text="gemini")

    mock_client.aio.models.generate_content_stream = AsyncMock(
        return_value=_fake_stream()
    )

    embedder = GeminiEmbeddingProvider(api_key="gm-test", dim=3)
    embedder._client_instance = mock_client
    vecs = await embedder.embed(["hello world"])
    assert vecs == [[0.1, 0.2, 0.3]]

    llm = GeminiLLMProvider(api_key="gm-test")
    llm._client_instance = mock_client
    ans = await llm.complete(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    )
    assert ans == "gemini answer"

    parts = [d async for d in llm.stream([{"role": "user", "content": "hi"}])]
    assert "".join(parts) == "hello gemini"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ollama_providers_embed_and_complete() -> None:
    """OllamaEmbeddingProvider and OllamaLLMProvider call /api/embed and /api/chat."""
    from rag_agent.providers.ollama_provider import (
        OllamaEmbeddingProvider,
        OllamaLLMProvider,
    )

    mock_http = MagicMock()
    mock_http.__aenter__ = AsyncMock(return_value=mock_http)
    mock_http.__aexit__ = AsyncMock(return_value=None)
    mock_http.post = AsyncMock(
        side_effect=[
            MagicMock(
                raise_for_status=lambda: None,
                json=lambda: {"embeddings": [[0.4, 0.5]]},
            ),
            MagicMock(
                raise_for_status=lambda: None,
                json=lambda: {"message": {"content": "  ollama answer  "}},
            ),
        ]
    )

    with patch("httpx.AsyncClient", return_value=mock_http):
        embedder = OllamaEmbeddingProvider()
        assert await embedder.embed(["hi"]) == [[0.4, 0.5]]

        llm = OllamaLLMProvider()
        assert (
            await llm.complete([{"role": "user", "content": "hi"}]) == "ollama answer"
        )
