"""Cross-encoder reranker protocol and lazy fastembed implementation."""

import math
from collections.abc import Sequence
from typing import Any, Protocol

from rag_agent.schemas import RetrievedChunk


class Reranker(Protocol):
    """Cross-encoder reranker protocol."""

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score (query, chunk) pairs and return top_k sorted descending."""
        ...


class FastEmbedReranker:
    """Lazy-loaded cross-encoder reranker via fastembed."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Rerank candidates and update each chunk's calibrated score."""
        if not chunks:
            return []
        model = self._get_model()
        scores = list(model.rerank(query, [c.text for c in chunks]))
        scored = [
            chunk.model_copy(
                update={
                    "score": 1.0
                    / (1.0 + math.exp(-max(-60.0, min(60.0, float(score)))))
                }
            )
            for chunk, score in zip(chunks, scores, strict=True)
        ]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]
