"""REST endpoints for document upload, listing, status, and deletion."""

import asyncio
from typing import Any

import inngest
from fastapi import APIRouter, HTTPException, Request, UploadFile, status

from rag_agent.security import (
    SecurityValidationError,
    compute_sha256,
    resolve_safe_path,
    validate_upload_bytes,
)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def upload_document(request: Request, file: UploadFile) -> dict[str, Any]:
    """Validate, persist, and enqueue a document for durable Inngest ingestion."""
    settings = request.app.state.settings
    artifact_store = request.app.state.artifact_store
    inngest_client = request.app.state.inngest_client

    raw_bytes = await file.read()
    filename = file.filename or "upload.bin"
    try:
        safe_name = validate_upload_bytes(
            filename, raw_bytes, max_mb=settings.max_upload_mb
        )
        target_path = resolve_safe_path(settings.uploads_dir, safe_name)
    except SecurityValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(target_path.write_bytes, raw_bytes)

    doc_hash = compute_sha256(raw_bytes)
    doc_id = doc_hash[:16]
    existing = artifact_store.get_document(doc_id)
    if existing and existing.get("doc_hash") == doc_hash:
        return {
            "doc_id": doc_id,
            "source": safe_name,
            "status": "ready",
            "deduplicated": True,
        }

    event_ids = await inngest_client.send(
        inngest.Event(
            name="rag/ingest_document",
            data={
                "doc_id": doc_id,
                "source": safe_name,
                "file_path": str(target_path),
            },
        )
    )
    return {
        "doc_id": doc_id,
        "source": safe_name,
        "status": "queued",
        "event_id": event_ids[0] if event_ids else "",
    }


@router.get("")
async def list_documents(request: Request) -> list[dict[str, Any]]:
    """List all indexed documents from the active generation manifest."""
    return request.app.state.artifact_store.list_documents()


@router.get("/{doc_id}")
async def get_document(request: Request, doc_id: str) -> dict[str, Any]:
    """Get manifest status for a single document."""
    doc = request.app.state.artifact_store.get_document(doc_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    return {"doc_id": doc_id, **doc}


@router.delete("/{doc_id}")
async def delete_document(request: Request, doc_id: str) -> dict[str, str]:
    """Delete document vectors from Qdrant and remove from manifest."""
    await asyncio.to_thread(request.app.state.qdrant_store.delete_document, doc_id)
    await asyncio.to_thread(request.app.state.artifact_store.remove_document, doc_id)
    return {"deleted": doc_id}
