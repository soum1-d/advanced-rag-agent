"""FastAPI application factory with lifespan-managed dependencies."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import inngest.fast_api
from fastapi import FastAPI

from rag_agent.config import Settings
from rag_agent.providers.factory import build_embedding_provider, build_llm_provider
from rag_agent.storage.artifact_store import ArtifactStore
from rag_agent.storage.qdrant_store import QdrantStore
from rag_agent.workflows.client import create_inngest_client
from rag_agent.workflows.ingest import build_inngest_functions


def _default_parse_stub(_: Path) -> list[dict[str, Any]]:
    """Fallback parser placeholder until Phase 3 multi-format parser is wired."""
    return []


def _default_sparse_stub(texts: Any) -> list[tuple[list[int], list[float]]]:
    """Fallback sparse encoder placeholder until Phase 3 fastembed is wired."""
    return [([0], [1.0]) for _ in texts]


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or Settings()
    artifact_store = ArtifactStore(cfg.artifacts_dir)
    qdrant_store = QdrantStore.from_url(
        url=cfg.qdrant_url,
        collection=cfg.collection_name,
        dense_dim=cfg.embedding_dim,
        api_key=cfg.qdrant_api_key,
    )
    embedding_provider = build_embedding_provider(cfg)
    llm_provider = build_llm_provider(cfg)
    inngest_client = create_inngest_client(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = cfg
        app.state.artifact_store = artifact_store
        app.state.qdrant_store = qdrant_store
        app.state.embedding_provider = embedding_provider
        app.state.llm_provider = llm_provider
        app.state.inngest_client = inngest_client
        yield
        qdrant_store.close()

    app = FastAPI(title="Production-Ready Advanced RAG Agent", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "env": cfg.app_env}

    functions = build_inngest_functions(
        inngest_client=inngest_client,
        uploads_dir=cfg.uploads_dir,
        artifact_store=artifact_store,
        qdrant_store=qdrant_store,
        embedding_provider=embedding_provider,
        parse_fn=_default_parse_stub,
        sparse_fn=_default_sparse_stub,
    )
    inngest.fast_api.serve(app, inngest_client, functions)
    return app
