"""Complexity-based model routing (easy -> Ollama, complex -> Gemini)."""

import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from openai import APIConnectionError

from rag_agent.providers.base import LLMProvider
from rag_agent.schemas import ChatMessage, RetrievedChunk

RouteTier = Literal["easy", "complex"]

COMPLEX_PATTERN = re.compile(
    r"\b("
    r"compare|contrast|difference|differences|analyze|analysis|"
    r"synthesize|trade-?offs?|explain why|summarize all|"
    r"across documents|pros and cons|step-by-step|evaluate|critique"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision with tier and human-readable reason."""

    tier: RouteTier
    reason: str


def classify_query_complexity(
    *,
    question: str,
    history: Sequence[ChatMessage],
    chunks: Sequence[RetrievedChunk],
    doc_ids: Sequence[str] | None = None,
    context_chars_threshold: int = 4000,
) -> RouteDecision:
    """Classify a RAG query into easy (Ollama) or complex (Gemini)."""
    if COMPLEX_PATTERN.search(question):
        return RouteDecision(tier="complex", reason="analytical-keyword")
    if question.count("?") >= 2 or len(question.split()) > 28:
        return RouteDecision(tier="complex", reason="multi-part-or-long-query")
    if len(history) >= 4:
        return RouteDecision(tier="complex", reason="deep-conversation-history")
    if doc_ids is not None and len(doc_ids) >= 2:
        return RouteDecision(tier="complex", reason="multi-document-scope")
    total_chars = sum(len(c.text) for c in chunks)
    if len(chunks) > 5 or total_chars > context_chars_threshold:
        return RouteDecision(tier="complex", reason="large-retrieved-context")
    if chunks and max(c.score for c in chunks) < 0.55:
        return RouteDecision(tier="complex", reason="borderline-retrieval-confidence")
    return RouteDecision(tier="easy", reason="simple-factual-lookup")


class RoutedLLMProvider:
    """Routes easy tasks to easy_provider (Ollama) and complex to complex_provider."""

    provider_name = "router"

    def __init__(
        self,
        *,
        easy_provider: Any,
        complex_provider: Any,
        fallback_on_error: bool = True,
    ) -> None:
        self.easy_provider = easy_provider
        self.complex_provider = complex_provider
        self.fallback_on_error = fallback_on_error

    def provider_for_tier(self, tier: RouteTier) -> Any:
        """Return target LLMProvider for the requested tier."""
        return self.complex_provider if tier == "complex" else self.easy_provider

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        tier: RouteTier = "easy",
    ) -> str:
        """Complete using the tier provider with optional easy->complex fallback."""
        primary: LLMProvider = self.provider_for_tier(tier)
        try:
            return await primary.complete(
                messages, temperature=temperature, max_tokens=max_tokens
            )
        except (
            ConnectionError,
            TimeoutError,
            OSError,
            httpx.HTTPError,
            APIConnectionError,
        ):
            if tier == "easy" and self.fallback_on_error:
                return await self.complex_provider.complete(
                    messages, temperature=temperature, max_tokens=max_tokens
                )
            raise

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        tier: RouteTier = "easy",
    ) -> AsyncIterator[str]:
        """Stream tokens from tier provider with pre-first-token fallback."""
        primary: LLMProvider = self.provider_for_tier(tier)
        yielded = False
        try:
            async for delta in primary.stream(
                messages, temperature=temperature, max_tokens=max_tokens
            ):
                yielded = True
                yield delta
        except (
            ConnectionError,
            TimeoutError,
            OSError,
            httpx.HTTPError,
            APIConnectionError,
        ):
            if tier == "easy" and self.fallback_on_error and not yielded:
                async for delta in self.complex_provider.stream(
                    messages, temperature=temperature, max_tokens=max_tokens
                ):
                    yield delta
                return
            raise
