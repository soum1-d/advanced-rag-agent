"""Google Gemini provider via OpenAI-compatible Gemini endpoint."""

from rag_agent.providers.openai_provider import (
    OpenAIEmbeddingProvider,
    OpenAILLMProvider,
)

GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"


class GeminiEmbeddingProvider(OpenAIEmbeddingProvider):
    """Gemini embeddings via OpenAI-compatible client."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-004",
        timeout: float = 30.0,
    ) -> None:
        super().__init__(api_key=api_key, model=model, timeout=timeout)
        self._client.base_url = GEMINI_OPENAI_BASE


class GeminiLLMProvider(OpenAILLMProvider):
    """Gemini chat completions & streaming via OpenAI-compatible client."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout: float = 60.0,
    ) -> None:
        super().__init__(api_key=api_key, model=model, timeout=timeout)
        self._client.base_url = GEMINI_OPENAI_BASE
