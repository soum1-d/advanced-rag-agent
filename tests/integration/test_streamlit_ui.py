"""Integration tests for API-decoupled Streamlit UI using AppTest."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.integration
def test_streamlit_ui_renders_without_asyncio_run_or_rerun_ingest() -> None:
    """Streamlit app must render cleanly and never use asyncio.run."""
    ui_path = Path("src/rag_agent/ui/streamlit_app.py")
    assert ui_path.exists()
    source = ui_path.read_text(encoding="utf-8")
    assert "asyncio.run" not in source

    mock_client = MagicMock()
    mock_client.list_documents.return_value = []
    with patch("rag_agent.ui.api_client.RagApiClient", return_value=mock_client):
        at = AppTest.from_file(str(ui_path.resolve()))
        at.run(timeout=10)
        assert not at.exception
