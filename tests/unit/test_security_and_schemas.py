"""Unit tests for Pydantic v2 domain schemas and upload/path security guards."""

from pathlib import Path

import pytest
from pydantic import ValidationError


@pytest.mark.unit
def test_schemas_accept_optional_source_id_and_validate_top_k() -> None:
    """RAGChunksAndSrc allows explicit None and ChatRequest enforces top_k 1..50."""
    from rag_agent.schemas import ChatRequest, RAGChunksAndSrc, RAGQueryResult

    chunk_src = RAGChunksAndSrc(chunks=["hello"], source_id=None)
    assert chunk_src.source_id is None

    result = RAGQueryResult(answer="42", sources=["doc.pdf"], num_contexts=1)
    assert result.answer == "42"

    with pytest.raises(ValidationError):
        ChatRequest(question="hi", top_k=0)
    with pytest.raises(ValidationError):
        ChatRequest(question="hi", top_k=51)


@pytest.mark.unit
def test_sanitize_filename_blocks_path_traversal() -> None:
    """Path traversal components must be stripped or rejected."""
    from rag_agent.security import SecurityValidationError, sanitize_filename

    assert sanitize_filename("../../etc/evil.pdf") == "evil.pdf"
    with pytest.raises(SecurityValidationError):
        sanitize_filename("   ")
    with pytest.raises(SecurityValidationError):
        sanitize_filename("..")


@pytest.mark.unit
def test_validate_upload_bytes_checks_extension_magic_and_size() -> None:
    """Reject unsupported extensions, spoofed magic bytes, and oversized payloads."""
    from rag_agent.security import SecurityValidationError, validate_upload_bytes

    validate_upload_bytes("report.pdf", b"%PDF-1.7\n...", max_mb=50)
    validate_upload_bytes("notes.md", b"# Heading\nhello", max_mb=50)
    validate_upload_bytes("doc.docx", b"PK\x03\x04...", max_mb=50)

    with pytest.raises(SecurityValidationError, match="extension"):
        validate_upload_bytes("script.exe", b"MZ...", max_mb=50)

    with pytest.raises(SecurityValidationError, match="magic"):
        validate_upload_bytes("fake.pdf", b"not actually a pdf", max_mb=50)

    with pytest.raises(SecurityValidationError, match="size"):
        validate_upload_bytes("big.txt", b"a" * (2 * 1024 * 1024), max_mb=1)


@pytest.mark.unit
def test_resolve_safe_path_enforces_uploads_containment(tmp_path: Path) -> None:
    """Resolved path must remain strictly inside uploads_dir."""
    from rag_agent.security import SecurityValidationError, resolve_safe_path

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    safe = resolve_safe_path(uploads, "sub.pdf")
    assert safe.is_relative_to(uploads.resolve())

    with pytest.raises(SecurityValidationError, match="outside"):
        resolve_safe_path(uploads, "../secret.pdf")
