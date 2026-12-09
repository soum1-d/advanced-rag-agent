"""Local Ollama provider via Ollama's OpenAI-compatible endpoint."""

from rag_agent.providers.openai_provider import (
    OpenAIEmbeddingProvider,
    OpenAILLMProvider,
)


class OllamaEmbeddingProvider(OpenAIEmbeddingProvider):
    """Local Ollama embeddings."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "nomic-embed-text",
        timeout: float = 60.0,
    ) -> None:
        super().__init__(api_key="ollama", model=model, timeout=timeout)
        self._client.base_url = f"{base_url.rstrip('/')}/v1/"


class OllamaLLMProvider(OpenAILLMProvider):
    """Local Ollama chat completions & streaming."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "llama3.2",
        timeout: float = 120.0,
    ) -> None:
        super().__init__(api_key="ollama", model=model, timeout=timeout)
        self._client.base_url = f"{base_url.rstrip('/')}/v1/"
