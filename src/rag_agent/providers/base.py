"""Provider protocols, token-budget batching, and error types."""

from collections.abc import AsyncIterator, Sequence
from typing import Protocol

import tiktoken


class ProviderInputError(ValueError):
    """Non-retriable input error (empty text, oversized chunk, invalid 400)."""


class ProviderRateLimitError(RuntimeError):
    """Retriable rate-limit error carrying optional retry_after seconds."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class EmbeddingProvider(Protocol):
    """Async embedding provider protocol."""

    provider_name: str

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of non-empty texts into float vectors."""
        ...


class LLMProvider(Protocol):
    """Async chat completion & streaming provider protocol."""

    provider_name: str

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Generate a single non-streaming completion."""
        ...

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Stream completion text deltas."""
        ...


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens using tiktoken."""
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def chunk_by_token_budget(
    texts: Sequence[str],
    *,
    max_items: int,
    max_total_tokens: int,
    max_item_tokens: int,
) -> list[list[str]]:
    """Validate non-empty texts and group into token-budgeted batches."""
    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        raise ProviderInputError("Embedding input cannot be empty.")

    batches: list[list[str]] = []
    current_batch: list[str] = []
    current_tokens = 0

    for item in cleaned:
        tokens = count_tokens(item)
        if tokens > max_item_tokens:
            raise ProviderInputError(
                f"Single chunk has {tokens} tokens, exceeding limit {max_item_tokens}."
            )
        if current_batch and (
            len(current_batch) >= max_items
            or current_tokens + tokens > max_total_tokens
        ):
            batches.append(current_batch)
            current_batch = []
            current_tokens = 0

        current_batch.append(item)
        current_tokens += tokens

    if current_batch:
        batches.append(current_batch)
    return batches
