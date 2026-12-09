"""OpenAI embedding and chat completion provider."""

from collections.abc import AsyncIterator, Sequence

from openai import APIConnectionError, APIStatusError, AsyncOpenAI, RateLimitError

from rag_agent.providers.base import (
    ProviderInputError,
    ProviderRateLimitError,
    chunk_by_token_budget,
)


class OpenAIEmbeddingProvider:
    """Async OpenAI embeddings with token-budget batching."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-large",
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self._client = AsyncOpenAI(api_key=api_key or None, timeout=timeout)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts in token-budgeted batches."""
        batches = chunk_by_token_budget(
            texts,
            max_items=512,
            max_total_tokens=100_000,
            max_item_tokens=8_192,
        )
        vectors: list[list[float]] = []
        for batch in batches:
            try:
                resp = await self._client.embeddings.create(
                    model=self.model, input=batch
                )
            except RateLimitError as exc:
                raise ProviderRateLimitError(str(exc)) from exc
            except APIStatusError as exc:
                if exc.status_code == 400:
                    raise ProviderInputError(str(exc)) from exc
                raise
            except APIConnectionError as exc:
                raise ProviderRateLimitError(str(exc)) from exc
            vectors.extend(item.embedding for item in resp.data)
        return vectors


class OpenAILLMProvider:
    """Async OpenAI chat completion & SSE streaming provider."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self._client = AsyncOpenAI(api_key=api_key or None, timeout=timeout)

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Generate a non-streaming completion."""
        resp = await self._client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content or ""
        return content.strip()

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Yield streamed text deltas."""
        stream = await self._client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
