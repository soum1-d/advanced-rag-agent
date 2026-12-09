"""Unit tests for Docker QdrantStore (query_points + Prefetch RRF) and ArtifactStore."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qdrant_client import models


@pytest.mark.unit
def test_qdrant_store_rejects_dimension_mismatch() -> None:
    """Existing collection with mismatched dense vector size must fail fast."""
    from rag_agent.storage.qdrant_store import QdrantStore

    client = MagicMock()
    client.collection_exists.return_value = True
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(vectors={"dense": SimpleNamespace(size=768)})
        )
    )
    store = QdrantStore(client=client, collection="docs_test", dense_dim=3072)
    with pytest.raises(ValueError, match="dimension mismatch"):
        store.ensure_collection()


@pytest.mark.unit
def test_qdrant_store_hybrid_query_uses_query_points_and_prefetch_filters() -> None:
    """Hybrid search must use query_points and place filter inside every Prefetch."""
    from rag_agent.storage.qdrant_store import QdrantStore

    client = MagicMock()
    client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                id="p1",
                score=0.9,
                payload={
                    "doc_id": "d1",
                    "source": "a.pdf",
                    "text": "chunk text",
                    "page_number": 2,
                },
            )
        ]
    )
    store = QdrantStore(client=client, collection="docs_test", dense_dim=4)
    hits = store.hybrid_search(
        dense_vector=[0.1, 0.2, 0.3, 0.4],
        sparse_indices=[1, 5],
        sparse_values=[0.8, 0.4],
        top_k=5,
        doc_ids=["d1"],
    )

    assert len(hits) == 1
    assert hits[0].chunk_id == "p1"
    assert hits[0].page_number == 2
    assert not hasattr(client, "search") or not client.search.called

    call_kwargs = client.query_points.call_args.kwargs
    assert isinstance(call_kwargs["query"], models.FusionQuery)
    prefetch = call_kwargs["prefetch"]
    assert len(prefetch) == 2
    assert all(p.filter is not None for p in prefetch)


@pytest.mark.unit
def test_qdrant_store_deletes_stale_generations() -> None:
    """delete_stale_generations must filter doc_id == X AND generation_id != new_gen."""
    from rag_agent.storage.qdrant_store import QdrantStore

    client = MagicMock()
    store = QdrantStore(client=client, collection="docs_test", dense_dim=4)
    store.delete_stale_generations(doc_id="doc-1", keep_generation_id="gen-2")

    client.delete.assert_called_once()
    selector = client.delete.call_args.kwargs["points_selector"]
    assert isinstance(selector, models.Filter)
    assert selector.must is not None
    assert selector.must_not is not None


@pytest.mark.unit
def test_artifact_store_roundtrip_and_manifest(tmp_path: Path) -> None:
    """ArtifactStore persists chunk payloads and tracks active generation."""
    from rag_agent.storage.artifact_store import ArtifactStore

    store = ArtifactStore(base_dir=tmp_path)
    key = store.save_chunks("doc-1", "gen-1", [{"text": "hello", "page": 1}])
    loaded = store.load_chunks(key)
    assert loaded == [{"text": "hello", "page": 1}]

    store.set_active_generation("doc-1", "gen-1", doc_hash="abc", chunk_count=1)
    manifest = store.get_document("doc-1")
    assert manifest is not None
    assert manifest["generation_id"] == "gen-1"
    assert manifest["doc_hash"] == "abc"
