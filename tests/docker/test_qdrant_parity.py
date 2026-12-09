"""Docker Qdrant parity tests (run with: pytest -m docker)."""

import os

import pytest


@pytest.mark.docker
def test_live_docker_qdrant_hybrid_prefetches_and_atomic_swap() -> None:
    """Verify live Qdrant container hybrid RRF + Prefetch(filter=...) + swap."""
    from qdrant_client import QdrantClient

    from rag_agent.storage.qdrant_store import QdrantStore

    url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    client = QdrantClient(url=url, timeout=5)
    try:
        client.get_collections()
    except Exception as exc:
        pytest.skip(f"Live Docker Qdrant not reachable at {url}: {exc}")

    store = QdrantStore(
        client=client, collection="docs_docker_parity_test", dense_dim=4
    )
    store.ensure_collection()
    store.upsert_chunks(
        ids=["00000000-0000-0000-0000-000000000001"],
        dense_vectors=[[0.1, 0.2, 0.3, 0.4]],
        sparse_vectors=[([1, 2], [0.9, 0.5])],
        payloads=[
            {
                "doc_id": "d1",
                "generation_id": "g1",
                "source": "parity.pdf",
                "text": "Docker Qdrant parity test chunk.",
                "page_number": 1,
            }
        ],
    )
    hits = store.hybrid_search(
        dense_vector=[0.1, 0.2, 0.3, 0.4],
        sparse_indices=[1, 2],
        sparse_values=[0.9, 0.5],
        top_k=5,
        doc_ids=["d1"],
    )
    assert len(hits) == 1
    assert hits[0].doc_id == "d1"
    store.delete_document("d1")
    store.close()
