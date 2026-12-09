"""Unit tests for multi-provider EmbeddingProvider and LLMProvider protocols."""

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
def test_provider_factory_resolves_openai_gemini_and_ollama() -> None:
    """Factory must construct providers for openai, gemini, and ollama."""
    from rag_agent.config import Settings
    from rag_agent.providers.factory import build_embedding_provider, build_llm_provider

    for provider_name in ("openai", "gemini", "ollama"):
        settings = Settings(
            ai_provider=provider_name,
            embedding_provider=provider_name,
            openai_api_key="sk-test",
            gemini_api_key="gm-test",
        )
        embedder = build_embedding_provider(settings)
        llm = build_llm_provider(settings)
        assert embedder.provider_name == provider_name
        assert llm.provider_name == provider_name
