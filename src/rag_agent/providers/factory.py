"""Factory functions constructing configured AI providers."""

from typing import Any

from rag_agent.config import Settings
from rag_agent.providers.base import EmbeddingProvider
from rag_agent.providers.gemini_provider import (
    GeminiEmbeddingProvider,
    GeminiLLMProvider,
)
from rag_agent.providers.ollama_provider import (
    OllamaEmbeddingProvider,
    OllamaLLMProvider,
)
from rag_agent.providers.openai_provider import (
    OpenAIEmbeddingProvider,
    OpenAILLMProvider,
)
from rag_agent.providers.router import RoutedLLMProvider


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured EmbeddingProvider."""
    if settings.embedding_provider == "gemini":
        return GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            model=settings.embedding_model,
        )
    if settings.embedding_provider == "ollama":
        return OllamaEmbeddingProvider(
            base_url=settings.ollama_base_url,
            model=settings.embedding_model,
        )
    return OpenAIEmbeddingProvider(
        api_key=settings.openai_api_key,
        model=settings.embedding_model,
    )


def _build_single_llm_provider(provider: str, model: str, settings: Settings) -> Any:
    """Instantiate a single named LLM provider."""
    if provider == "gemini":
        return GeminiLLMProvider(api_key=settings.gemini_api_key, model=model)
    if provider == "ollama":
        return OllamaLLMProvider(base_url=settings.ollama_base_url, model=model)
    return OpenAILLMProvider(api_key=settings.openai_api_key, model=model)


def build_llm_provider(settings: Settings) -> Any:
    """Instantiate the configured LLMProvider or RoutedLLMProvider."""
    if settings.ai_provider == "router":
        return RoutedLLMProvider(
            easy_provider=_build_single_llm_provider(
                settings.easy_provider, settings.easy_model, settings
            ),
            complex_provider=_build_single_llm_provider(
                settings.complex_provider, settings.complex_model, settings
            ),
        )
    return _build_single_llm_provider(
        settings.ai_provider, settings.llm_model, settings
    )
