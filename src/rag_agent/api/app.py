"""FastAPI application factory with lifespan-managed dependencies."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import inngest.fast_api
from fastapi import FastAPI

from rag_agent.api.routes.chat import router as chat_router
from rag_agent.api.routes.documents import router as documents_router
from rag_agent.config import Settings
from rag_agent.parsing.registry import parse_file_in_process
from rag_agent.providers.factory import build_embedding_provider, build_llm_provider
from rag_agent.retrieval.reranker import FastEmbedReranker
from rag_agent.retrieval.retriever import HybridRetriever
from rag_agent.retrieval.sparse import SparseBM25Encoder
from rag_agent.storage.artifact_store import ArtifactStore
from rag_agent.storage.qdrant_store import QdrantStore
from rag_agent.workflows.client import create_inngest_client
from rag_agent.workflows.ingest import build_inngest_functions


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
    sparse_encoder = SparseBM25Encoder()
    reranker = FastEmbedReranker()
    retriever = HybridRetriever(
        qdrant_store=qdrant_store,
        embedding_provider=embedding_provider,
        sparse_fn=sparse_encoder.encode,
        reranker=reranker,
        min_score=cfg.min_rerank_score,
    )
    inngest_client = create_inngest_client(cfg)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = cfg
        app.state.artifact_store = artifact_store
        app.state.qdrant_store = qdrant_store
        app.state.embedding_provider = embedding_provider
        app.state.llm_provider = llm_provider
        app.state.retriever = retriever
        app.state.inngest_client = inngest_client
        yield
        qdrant_store.close()

    app = FastAPI(title="Production-Ready Advanced RAG Agent", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "env": cfg.app_env}

    app.include_router(documents_router)
    app.include_router(chat_router)

    functions = build_inngest_functions(
        inngest_client=inngest_client,
        uploads_dir=cfg.uploads_dir,
        artifact_store=artifact_store,
        qdrant_store=qdrant_store,
        embedding_provider=embedding_provider,
        parse_fn=parse_file_in_process,
        sparse_fn=sparse_encoder.encode,
    )
    inngest.fast_api.serve(app, inngest_client, functions)
    return app


app = create_app()
