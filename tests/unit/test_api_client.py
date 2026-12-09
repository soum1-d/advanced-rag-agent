"""Unit tests for RagApiClient REST and SSE stream parsing."""

from unittest.mock import MagicMock, patch

import pytest


@pytest.mark.unit
def test_rag_api_client_rest_and_sse_parsing() -> None:
    """RagApiClient parses REST responses and SSE delta/citations events."""
    from rag_agent.ui.api_client import RagApiClient

    client = RagApiClient(base_url="http://api.local:8000")

    mock_http = MagicMock()
    mock_http.__enter__.return_value = mock_http
    mock_http.__exit__.return_value = None

    mock_http.get.return_value = MagicMock(
        json=lambda: [{"doc_id": "d1", "chunk_count": 3}]
    )
    mock_http.post.return_value = MagicMock(
        json=lambda: {"doc_id": "d1", "status": "queued"}
    )
    mock_http.delete.return_value = MagicMock(json=lambda: {"deleted": "d1"})

    sse_lines = [
        'event: metadata\ndata: {"chunks": []}\n\n',
        'event: delta\ndata: {"text": "Hello "}\n\n',
        'event: delta\ndata: {"text": "world"}\n\n',
        (
            "event: citations\n"
            'data: {"citations": [{"source": "a.pdf"}], "abstained": false}\n\n'
        ),
    ]
    stream_resp = MagicMock()
    stream_resp.__enter__.return_value = stream_resp
    stream_resp.__exit__.return_value = None
    stream_resp.iter_lines.return_value = [
        line for block in sse_lines for line in block.splitlines()
    ]
    mock_http.stream.return_value = stream_resp

    with patch("httpx.Client", return_value=mock_http):
        assert client.list_documents() == [{"doc_id": "d1", "chunk_count": 3}]
        assert client.upload_document("a.pdf", b"%PDF-1.7")["status"] == "queued"
        assert client.delete_document("d1") == {"deleted": "d1"}
        chat_res = client.chat("Hi?", top_k=3)
        assert chat_res["answer"] == "Hello world"
        assert chat_res["citations"] == [{"source": "a.pdf"}]
        assert chat_res["abstained"] is False
