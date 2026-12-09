"""Lazy-loaded sparse BM25 encoder via fastembed."""

from collections.abc import Sequence
from typing import Any


class SparseBM25Encoder:
    """Lazy wrapper around fastembed SparseTextEmbedding."""

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=self.model_name)
        return self._model

    def encode(self, texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
        """Encode texts into (indices, values) sparse vector tuples."""
        model = self._get_model()
        embeddings = list(model.embed(list(texts)))
        return [(emb.indices.tolist(), emb.values.tolist()) for emb in embeddings]
