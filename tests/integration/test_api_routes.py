"""Integration tests for FastAPI /api/v1/documents and /api/v1/chat SSE."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from rag_agent.schemas import RetrievedChunk


@pytest.mark.integration
def test_documents_upload_list_delete_and_chat_sse(tmp_path) -> None:
    """Verify REST document lifecycle and SSE chat streaming + abstention."""
    from rag_agent.api.app import create_app
    from rag_agent.config import Settings

    settings = Settings(
        app_env="development",
        inngest_dev=True,
        uploads_dir=tmp_path / "uploads",
        artifacts_dir=tmp_path / "artifacts",
    )
    app = create_app(settings)

    with TestClient(app) as client:
        app.state.inngest_client = MagicMock()
        app.state.inngest_client.send = AsyncMock(return_value=["evt-1"])
        app.state.qdrant_store = MagicMock()
        # Reject invalid extension
        bad = client.post(
            "/api/v1/documents",
            files={"file": ("evil.exe", b"MZ", "application/octet-stream")},
        )
        assert bad.status_code == 400

        # Accept valid PDF
        ok = client.post(
            "/api/v1/documents",
            files={"file": ("report.pdf", b"%PDF-1.7\nhello", "application/pdf")},
        )
        assert ok.status_code == 202
        doc_id = ok.json()["doc_id"]

        # List documents
        listing = client.get("/api/v1/documents")
        assert listing.status_code == 200

        # Delete document
        deleted = client.delete(f"/api/v1/documents/{doc_id}")
        assert deleted.status_code == 200

        # Chat SSE with abstention when retriever returns []
        app.state.retriever = MagicMock()
        app.state.retriever.retrieve = AsyncMock(return_value=[])
        resp = client.post("/api/v1/chat", json={"question": "Unknown?"})
        assert resp.status_code == 200
        assert "event: done" in resp.text

        # Chat SSE with grounded chunk
        chunk = RetrievedChunk(
            chunk_id="c1",
            doc_id=doc_id,
            source="report.pdf",
            text="Revenue grew 20%.",
            page_number=1,
            score=0.91,
        )
        app.state.retriever.retrieve = AsyncMock(return_value=[chunk])

        async def _fake_stream(*_args, **_kwargs):
            yield "Revenue grew 20% [Source: report.pdf, p.1]."

        app.state.llm_provider = MagicMock()
        app.state.llm_provider.stream = _fake_stream
        resp2 = client.post("/api/v1/chat", json={"question": "Revenue?"})
        assert resp2.status_code == 200
        assert "event: metadata" in resp2.text
        assert "event: delta" in resp2.text
        assert "event: citations" in resp2.text

        # Chat SSE emits structured error event instead of dropping chunked stream
        async def _broken_stream(*_args, **_kwargs):
            raise RuntimeError("upstream Gemini 404")
            yield ""

        app.state.llm_provider.stream = _broken_stream
        resp_err = client.post("/api/v1/chat", json={"question": "Boom?"})
        assert resp_err.status_code == 200
        assert "event: error" in resp_err.text
        assert "upstream Gemini 404" in resp_err.text
