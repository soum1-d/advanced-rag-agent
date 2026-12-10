"""Unit tests for hybrid retrieval, calibrated reranking, and abstention."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from rag_agent.schemas import RetrievedChunk


@pytest.mark.unit
@pytest.mark.asyncio
async def test_hybrid_retriever_overretrieves_reranks_and_thresholds() -> None:
    """Retriever must over-retrieve top_k*4, rerank, and threshold reranker scores."""
    from rag_agent.retrieval.retriever import HybridRetriever

    embedder = MagicMock()
    embedder.embed = AsyncMock(return_value=[[0.1, 0.2, 0.3]])

    candidates = [
        RetrievedChunk(
            chunk_id="c1", doc_id="d1", source="a.pdf", text="irrelevant", score=0.9
        ),
        RetrievedChunk(
            chunk_id="c2", doc_id="d1", source="a.pdf", text="relevant", score=0.5
        ),
    ]
    qdrant = MagicMock()
    qdrant.hybrid_search.return_value = candidates

    reranker = MagicMock()
    reranker.rerank.return_value = [
        RetrievedChunk(
            chunk_id="c2", doc_id="d1", source="a.pdf", text="relevant", score=0.82
        ),
        RetrievedChunk(
            chunk_id="c1", doc_id="d1", source="a.pdf", text="irrelevant", score=0.12
        ),
    ]

    retriever = HybridRetriever(
        qdrant_store=qdrant,
        embedding_provider=embedder,
        sparse_fn=lambda texts: [([1], [1.0]) for _ in texts],
        reranker=reranker,
        min_score=0.35,
    )
    results = await retriever.retrieve("what is relevant?", top_k=2, doc_ids=["d1"])

    assert qdrant.hybrid_search.call_args.kwargs["top_k"] == 8
    assert len(results) == 1
    assert results[0].chunk_id == "c2"
    assert results[0].score == pytest.approx(0.82)


@pytest.mark.unit
def test_fastembed_reranker_normalizes_raw_logits_with_sigmoid() -> None:
    """FastEmbedReranker must map raw logits into calibrated [0, 1] scores."""
    from rag_agent.retrieval.reranker import FastEmbedReranker

    rr = FastEmbedReranker()
    mock_model = MagicMock()
    mock_model.rerank.return_value = [1.2, -2.0]
    rr._model = mock_model

    chunks = [
        RetrievedChunk(
            chunk_id="c1", doc_id="d1", source="a.pdf", text="good", score=0.0
        ),
        RetrievedChunk(
            chunk_id="c2", doc_id="d1", source="a.pdf", text="bad", score=0.0
        ),
    ]
    out = rr.rerank("query", chunks, top_k=2)
    assert 0.7 < out[0].score < 0.85
    assert 0.05 < out[1].score < 0.2
