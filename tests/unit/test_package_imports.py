"""Smoke tests verifying all rag_agent modules import without side effects."""

import importlib

import pytest

MODULES = [
    "rag_agent",
    "rag_agent.config",
    "rag_agent.schemas",
    "rag_agent.storage",
    "rag_agent.providers",
    "rag_agent.parsing",
    "rag_agent.retrieval",
    "rag_agent.workflows",
    "rag_agent.api",
    "rag_agent.ui",
]


@pytest.mark.unit
@pytest.mark.parametrize("module_name", MODULES)
def test_package_imports_without_credentials_or_qdrant(
    module_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing any rag_agent submodule must not require API keys or Qdrant."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    module = importlib.import_module(module_name)
    assert module is not None
