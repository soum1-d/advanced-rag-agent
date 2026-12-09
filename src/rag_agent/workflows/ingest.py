"""Durable, artifact-offloaded, generation-atomic Inngest workflows."""

import asyncio
import datetime
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import inngest
from pydantic import BaseModel

from rag_agent.providers.base import EmbeddingProvider
from rag_agent.schemas import RAGUpsertResult
from rag_agent.security import compute_sha256, resolve_safe_path
from rag_agent.storage.artifact_store import ArtifactStore
from rag_agent.storage.qdrant_store import QdrantStore


class IngestPrepResult(BaseModel):
    """Lightweight (<64 KB) step output referencing offloaded chunk artifacts."""

    doc_id: str
    source: str
    doc_hash: str
    generation_id: str
    artifact_key: str = ""
    chunk_count: int = 0
    skipped: bool = False


async def run_parse_and_offload_step(
    *,
    file_path: Path,
    uploads_dir: Path,
    doc_id: str,
    source: str,
    artifact_store: ArtifactStore,
    parse_fn: Callable[[Path], list[dict[str, Any]]],
) -> IngestPrepResult:
    """Validate path, deduplicate by doc_hash, parse off-loop, and save artifact."""
    safe_path = resolve_safe_path(uploads_dir, file_path.name)
    raw_bytes = await asyncio.to_thread(safe_path.read_bytes)
    doc_hash = compute_sha256(raw_bytes)

    existing = artifact_store.get_document(doc_id)
    if existing and existing.get("doc_hash") == doc_hash:
        return IngestPrepResult(
            doc_id=doc_id,
            source=source,
            doc_hash=doc_hash,
            generation_id=str(existing["generation_id"]),
            chunk_count=int(existing.get("chunk_count", 0)),
            skipped=True,
        )

    chunks = await asyncio.to_thread(parse_fn, safe_path)
    if not chunks:
        raise inngest.NonRetriableError(
            f"Document '{source}' produced zero extractable text chunks."
        )

    generation_id = uuid.uuid4().hex[:12]
    artifact_key = await asyncio.to_thread(
        artifact_store.save_chunks, doc_id, generation_id, chunks
    )
    return IngestPrepResult(
        doc_id=doc_id,
        source=source,
        doc_hash=doc_hash,
        generation_id=generation_id,
        artifact_key=artifact_key,
        chunk_count=len(chunks),
        skipped=False,
    )


async def run_embed_and_upsert_step(
    *,
    prep: IngestPrepResult,
    artifact_store: ArtifactStore,
    qdrant_store: QdrantStore,
    embedding_provider: EmbeddingProvider,
    sparse_fn: Callable[[Sequence[str]], list[tuple[list[int], list[float]]]],
) -> RAGUpsertResult:
    """Load offloaded chunks, embed, upsert new generation, and prune stale."""
    if prep.skipped:
        return RAGUpsertResult(
            ingested=0,
            doc_id=prep.doc_id,
            generation_id=prep.generation_id,
        )

    chunks = await asyncio.to_thread(artifact_store.load_chunks, prep.artifact_key)
    texts = [str(c["text"]) for c in chunks]
    dense_vectors = await embedding_provider.embed(texts)
    sparse_vectors = await asyncio.to_thread(sparse_fn, texts)

    ids = [
        str(uuid.uuid5(uuid.NAMESPACE_URL, f"{prep.doc_id}:{prep.generation_id}:{i}"))
        for i in range(len(chunks))
    ]
    payloads = [
        {
            "doc_id": prep.doc_id,
            "generation_id": prep.generation_id,
            "doc_hash": prep.doc_hash,
            "source": prep.source,
            "chunk_index": i,
            "text": chunks[i]["text"],
            "page_number": chunks[i].get("page_number"),
            "page_span": chunks[i].get("page_span"),
            "section_heading": chunks[i].get("section_heading"),
        }
        for i in range(len(chunks))
    ]

    await asyncio.to_thread(qdrant_store.ensure_collection)
    await asyncio.to_thread(
        qdrant_store.upsert_chunks,
        ids,
        dense_vectors,
        sparse_vectors,
        payloads,
    )
    await asyncio.to_thread(
        artifact_store.set_active_generation,
        prep.doc_id,
        prep.generation_id,
        prep.doc_hash,
        len(chunks),
        prep.source,
    )
    await asyncio.to_thread(
        qdrant_store.delete_stale_generations,
        doc_id=prep.doc_id,
        keep_generation_id=prep.generation_id,
    )
    await asyncio.to_thread(artifact_store.delete_artifact, prep.artifact_key)

    return RAGUpsertResult(
        ingested=len(chunks),
        doc_id=prep.doc_id,
        generation_id=prep.generation_id,
    )


def build_inngest_functions(
    *,
    inngest_client: inngest.Inngest,
    uploads_dir: Path,
    artifact_store: ArtifactStore,
    qdrant_store: QdrantStore,
    embedding_provider: EmbeddingProvider,
    parse_fn: Callable[[Path], list[dict[str, Any]]],
    sparse_fn: Callable[[Sequence[str]], list[tuple[list[int], list[float]]]],
) -> list[inngest.Function[Any]]:
    """Register durable Inngest functions with typed flow control."""

    @inngest_client.create_function(
        fn_id="RAG: Ingest Document",
        trigger=inngest.TriggerEvent(event="rag/ingest_document"),
        concurrency=[inngest.Concurrency(limit=1, key="event.data.doc_id")],
        throttle=inngest.Throttle(
            limit=2,
            period=datetime.timedelta(seconds=5),
            burst=2,
            key="event.data.doc_id",
        ),
        rate_limit=inngest.RateLimit(
            limit=20,
            period=datetime.timedelta(hours=1),
            key="event.data.doc_id",
        ),
        output_type=RAGUpsertResult,
    )
    async def rag_ingest_document(ctx: inngest.Context) -> RAGUpsertResult:
        data = ctx.event.data
        doc_id = str(data["doc_id"])
        source = str(data.get("source", doc_id))
        file_path = Path(str(data["file_path"]))

        async def _prep() -> IngestPrepResult:
            return await run_parse_and_offload_step(
                file_path=file_path,
                uploads_dir=uploads_dir,
                doc_id=doc_id,
                source=source,
                artifact_store=artifact_store,
                parse_fn=parse_fn,
            )

        prep = await ctx.step.run(
            "parse-and-offload", _prep, output_type=IngestPrepResult
        )

        async def _upsert() -> RAGUpsertResult:
            return await run_embed_and_upsert_step(
                prep=prep,
                artifact_store=artifact_store,
                qdrant_store=qdrant_store,
                embedding_provider=embedding_provider,
                sparse_fn=sparse_fn,
            )

        return await ctx.step.run(
            "embed-and-upsert", _upsert, output_type=RAGUpsertResult
        )

    @inngest_client.create_function(
        fn_id="RAG: Delete Document",
        trigger=inngest.TriggerEvent(event="rag/delete_document"),
        concurrency=[inngest.Concurrency(limit=1, key="event.data.doc_id")],
    )
    async def rag_delete_document(ctx: inngest.Context) -> dict[str, str]:
        doc_id = str(ctx.event.data["doc_id"])

        async def _delete() -> dict[str, str]:
            await asyncio.to_thread(qdrant_store.delete_document, doc_id)
            await asyncio.to_thread(artifact_store.remove_document, doc_id)
            return {"deleted": doc_id}

        return await ctx.step.run("delete-vectors-and-manifest", _delete)

    return [rag_ingest_document, rag_delete_document]
