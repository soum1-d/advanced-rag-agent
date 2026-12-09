"""Hybrid dense+sparse retrieval pipeline with calibrated reranking."""

import asyncio
from collections.abc import Callable, Sequence

from rag_agent.providers.base import EmbeddingProvider
from rag_agent.retrieval.reranker import Reranker
from rag_agent.schemas import RetrievedChunk
from rag_agent.storage.qdrant_store import QdrantStore


class HybridRetriever:
    """Executes dense+sparse RRF search, optional reranking, and score gating."""

    def __init__(
        self,
        *,
        qdrant_store: QdrantStore,
        embedding_provider: EmbeddingProvider,
        sparse_fn: Callable[[Sequence[str]], list[tuple[list[int], list[float]]]],
        reranker: Reranker | None = None,
        min_score: float = 0.35,
    ) -> None:
        self.qdrant_store = qdrant_store
        self.embedding_provider = embedding_provider
        self.sparse_fn = sparse_fn
        self.reranker = reranker
        self.min_score = min_score

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve, optionally rerank, and filter by calibrated reranker score."""
        dense_vecs = await self.embedding_provider.embed([query])
        sparse_vecs = await asyncio.to_thread(self.sparse_fn, [query])
        sparse_idx, sparse_val = sparse_vecs[0]

        fetch_k = top_k * 4 if self.reranker is not None else top_k
        candidates = await asyncio.to_thread(
            self.qdrant_store.hybrid_search,
            dense_vector=dense_vecs[0],
            sparse_indices=sparse_idx,
            sparse_values=sparse_val,
            top_k=fetch_k,
            doc_ids=doc_ids,
        )
        if not candidates:
            return []

        if self.reranker is not None:
            reranked = await asyncio.to_thread(
                self.reranker.rerank, query, candidates, top_k
            )
            return [c for c in reranked if c.score >= self.min_score]

        return candidates[:top_k]
