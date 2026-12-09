"""Integration tests for artifact-offloaded, generation-atomic Inngest workflows."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.mark.integration
@pytest.mark.asyncio
async def test_ingest_pipeline_skips_unchanged_and_swaps_atomically(
    tmp_path: Path,
) -> None:
    """Unchanged doc_hash skips; changed doc swaps generation then deletes stale."""
    from rag_agent.storage.artifact_store import ArtifactStore
    from rag_agent.workflows.ingest import (
        run_embed_and_upsert_step,
        run_parse_and_offload_step,
    )

    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    sample = uploads_dir / "notes.txt"
    sample.write_text("hello world\nsecond paragraph", encoding="utf-8")

    artifacts = ArtifactStore(tmp_path / "artifacts")
    qdrant = MagicMock()
    embedder = MagicMock()
    embedder.embed = AsyncMock(return_value=[[0.1, 0.2], [0.3, 0.4]])

    # First ingestion
    prep1 = await run_parse_and_offload_step(
        file_path=sample,
        uploads_dir=uploads_dir,
        doc_id="doc-1",
        source="notes.txt",
        artifact_store=artifacts,
        parse_fn=lambda p: [
            {"text": "hello world", "page_number": 1},
            {"text": "second paragraph", "page_number": 1},
        ],
    )
    assert not prep1.skipped
    assert len(json.dumps(prep1.model_dump())) < 64_000

    res1 = await run_embed_and_upsert_step(
        prep=prep1,
        artifact_store=artifacts,
        qdrant_store=qdrant,
        embedding_provider=embedder,
        sparse_fn=lambda texts: [([1], [1.0]) for _ in texts],
    )
    assert res1.ingested == 2
    qdrant.upsert_chunks.assert_called_once()
    qdrant.delete_stale_generations.assert_called_once_with(
        doc_id="doc-1", keep_generation_id=prep1.generation_id
    )

    # Identical re-upload must skip embedding & upsert
    prep2 = await run_parse_and_offload_step(
        file_path=sample,
        uploads_dir=uploads_dir,
        doc_id="doc-1",
        source="notes.txt",
        artifact_store=artifacts,
        parse_fn=lambda p: [{"text": "should not run"}],
    )
    assert prep2.skipped is True


@pytest.mark.integration
@pytest.mark.asyncio
async def test_parse_step_does_not_block_event_loop(tmp_path: Path) -> None:
    """Offloaded parsing must not block concurrent asyncio tasks (>50ms)."""
    import time

    from rag_agent.storage.artifact_store import ArtifactStore
    from rag_agent.workflows.ingest import run_parse_and_offload_step

    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir()
    sample = uploads_dir / "slow.txt"
    sample.write_text("slow", encoding="utf-8")

    def slow_parse(_: Path) -> list[dict[str, object]]:
        time.sleep(0.15)
        return [{"text": "slow", "page_number": 1}]

    artifacts = ArtifactStore(tmp_path / "artifacts")
    task = asyncio.create_task(
        run_parse_and_offload_step(
            file_path=sample,
            uploads_dir=uploads_dir,
            doc_id="doc-slow",
            source="slow.txt",
            artifact_store=artifacts,
            parse_fn=slow_parse,
        )
    )
    t0 = time.perf_counter()
    await asyncio.sleep(0.01)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 50.0
    await task
