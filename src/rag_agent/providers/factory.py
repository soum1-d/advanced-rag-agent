"""Factory functions constructing configured AI providers."""

from rag_agent.config import Settings
from rag_agent.providers.base import EmbeddingProvider, LLMProvider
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


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLMProvider."""
    if settings.ai_provider == "gemini":
        return GeminiLLMProvider(
            api_key=settings.gemini_api_key,
            model=settings.llm_model,
        )
    if settings.ai_provider == "ollama":
        return OllamaLLMProvider(
            base_url=settings.ollama_base_url,
            model=settings.llm_model,
        )
    return OpenAILLMProvider(
        api_key=settings.openai_api_key,
        model=settings.llm_model,
    )
