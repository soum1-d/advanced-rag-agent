"""Docker Qdrant vector store using query_points() and hybrid dense+sparse RRF."""

from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient, models

from rag_agent.schemas import RetrievedChunk


class QdrantStore:
    """Thread-safe wrapper around QdrantClient for hybrid retrieval & atomic swaps."""

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        dense_dim: int,
    ) -> None:
        self.client = client
        self.collection = collection
        self.dense_dim = dense_dim

    @classmethod
    def from_url(
        cls,
        url: str,
        collection: str,
        dense_dim: int,
        api_key: str = "",
        timeout: int = 30,
    ) -> "QdrantStore":
        """Construct a QdrantStore connected to a Qdrant server URL."""
        client = QdrantClient(
            url=url,
            api_key=api_key or None,
            timeout=timeout,
        )
        return cls(client=client, collection=collection, dense_dim=dense_dim)

    def close(self) -> None:
        """Close the underlying Qdrant client."""
        self.client.close()

    def ensure_collection(self) -> None:
        """Create hybrid dense+sparse collection or verify existing dimension."""
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            vectors = info.config.params.vectors
            if isinstance(vectors, dict) and "dense" in vectors:
                existing_size = vectors["dense"].size
            elif hasattr(vectors, "size"):
                existing_size = vectors.size  # type: ignore[union-attr]
            else:
                existing_size = None

            if existing_size is not None and existing_size != self.dense_dim:
                raise ValueError(
                    f"Collection '{self.collection}' dimension mismatch: "
                    f"expected {self.dense_dim}, found {existing_size}."
                )
            return

        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                "dense": models.VectorParams(
                    size=self.dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        for field_name in ("doc_id", "source", "doc_hash", "generation_id"):
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

    def upsert_chunks(
        self,
        ids: Sequence[str],
        dense_vectors: Sequence[list[float]],
        sparse_vectors: Sequence[tuple[list[int], list[float]]],
        payloads: Sequence[dict[str, Any]],
        batch_size: int = 100,
    ) -> None:
        """Batch-upsert hybrid points with strict length validation."""
        n = len(ids)
        if not (n == len(dense_vectors) == len(sparse_vectors) == len(payloads)):
            raise ValueError(
                "ids, dense_vectors, sparse_vectors, and payloads "
                "must have equal length."
            )
        if n == 0:
            return

        for start in range(0, n, batch_size):
            end = start + batch_size
            points = [
                models.PointStruct(
                    id=ids[i],
                    vector={
                        "dense": dense_vectors[i],
                        "sparse": models.SparseVector(
                            indices=sparse_vectors[i][0],
                            values=sparse_vectors[i][1],
                        ),
                    },
                    payload=payloads[i],
                )
                for i in range(start, min(end, n))
            ]
            self.client.upsert(collection_name=self.collection, points=points)

    def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Run dual Prefetch (dense + sparse) merged via RRF using query_points()."""
        query_filter: models.Filter | None = None
        if doc_ids:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchAny(any=doc_ids),
                    )
                ]
            )

        prefetch_limit = max(top_k * 4, 20)
        prefetch = [
            models.Prefetch(
                query=dense_vector,
                using="dense",
                limit=prefetch_limit,
                filter=query_filter,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_indices,
                    values=sparse_values,
                ),
                using="sparse",
                limit=prefetch_limit,
                filter=query_filter,
            ),
        ]

        response = self.client.query_points(
            collection_name=self.collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = getattr(point, "payload", None) or {}
            text = str(payload.get("text", ""))
            if not text:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=str(point.id),
                    doc_id=str(payload.get("doc_id", "")),
                    source=str(payload.get("source", "")),
                    text=text,
                    page_number=payload.get("page_number"),
                    page_span=payload.get("page_span"),
                    section_heading=payload.get("section_heading"),
                    score=float(getattr(point, "score", 0.0) or 0.0),
                )
            )
        return results

    def delete_stale_generations(
        self,
        doc_id: str,
        keep_generation_id: str,
    ) -> None:
        """Delete all vectors for doc_id except the active generation."""
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ],
                must_not=[
                    models.FieldCondition(
                        key="generation_id",
                        match=models.MatchValue(value=keep_generation_id),
                    )
                ],
            ),
        )

    def delete_document(self, doc_id: str) -> None:
        """Delete all vectors belonging to doc_id."""
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            ),
        )
