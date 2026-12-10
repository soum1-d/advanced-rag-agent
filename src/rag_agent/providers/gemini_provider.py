"""Native Google Gemini embedding and chat provider via google-genai SDK."""

from collections.abc import AsyncIterator, Sequence
from typing import Any

from google import genai
from google.genai import types
from google.genai.errors import APIError

from rag_agent.providers.base import (
    ProviderInputError,
    ProviderRateLimitError,
    chunk_by_token_budget,
)


def _to_gemini_contents(
    messages: list[dict[str, str]],
) -> tuple[str | None, list[types.Content]]:
    """Extract optional system instruction and convert chat turns to Contents."""
    system_parts: list[str] = []
    contents: list[types.Content] = []
    for msg in messages:
        role = msg.get("role", "user")
        text = msg.get("content", "")
        if role == "system":
            system_parts.append(text)
        else:
            gemini_role = "model" if role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=text)],
                )
            )
    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, contents


class GeminiEmbeddingProvider:
    """Async Gemini embeddings via google-genai SDK."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dim: int = 768,
    ) -> None:
        self.model = model
        self.dim = dim
        self._api_key = api_key
        self._client_instance: genai.Client | None = None

    @property
    def _client(self) -> genai.Client:
        if self._client_instance is None:
            self._client_instance = genai.Client(api_key=self._api_key or None)
        return self._client_instance

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts in token-budgeted batches."""
        batches = chunk_by_token_budget(
            texts,
            max_items=100,
            max_total_tokens=20_000,
            max_item_tokens=2_048,
        )
        vectors: list[list[float]] = []
        for batch in batches:
            try:
                resp = await self._client.aio.models.embed_content(
                    model=self.model,
                    contents=batch,  # type: ignore[arg-type]
                    config=types.EmbedContentConfig(output_dimensionality=self.dim),
                )
            except APIError as exc:
                if exc.code == 429:
                    raise ProviderRateLimitError(str(exc)) from exc
                if exc.code == 400:
                    raise ProviderInputError(str(exc)) from exc
                raise
            if not resp.embeddings:
                raise ProviderInputError("Gemini returned empty embeddings.")
            vectors.extend(list(item.values or []) for item in resp.embeddings)
        return vectors


class GeminiLLMProvider:
    """Async Gemini chat completion & streaming via google-genai SDK."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._client_instance: genai.Client | None = None

    @property
    def _client(self) -> genai.Client:
        if self._client_instance is None:
            self._client_instance = genai.Client(api_key=self._api_key or None)
        return self._client_instance

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Generate a non-streaming completion."""
        system_instruction, contents = _to_gemini_contents(messages)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        resp: Any = await self._client.aio.models.generate_content(
            model=self.model,
            contents=contents,  # type: ignore[arg-type]
            config=config,
        )
        return str(resp.text or "").strip()

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Yield streamed text deltas."""
        system_instruction, contents = _to_gemini_contents(messages)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        async for chunk in await self._client.aio.models.generate_content_stream(
            model=self.model,
            contents=contents,  # type: ignore[arg-type]
            config=config,
        ):
            if chunk.text:
                yield chunk.text
