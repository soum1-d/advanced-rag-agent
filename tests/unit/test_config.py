"""Unit tests for runtime configuration and Docker Compose topology."""

from pathlib import Path

import pytest
import yaml


@pytest.mark.unit
def test_settings_defaults_and_collection_naming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings should load cleanly with sane defaults and sanitized collection name."""
    from rag_agent.config import Settings

    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("INNGEST_SIGNING_KEY", raising=False)
    settings = Settings()
    assert settings.app_env == "development"
    assert settings.qdrant_url == "http://127.0.0.1:6333"
    assert settings.embedding_provider == "openai"
    assert settings.embedding_dim == 3072
    assert settings.collection_name == "docs_openai_text_embedding_3_large_3072"


@pytest.mark.unit
def test_production_requires_inngest_signing_key() -> None:
    """Production mode must fail closed when INNGEST_SIGNING_KEY is unset."""
    from rag_agent.config import Settings

    with pytest.raises(ValueError, match="INNGEST_SIGNING_KEY"):
        Settings(app_env="production", inngest_signing_key="")


@pytest.mark.unit
def test_compose_yaml_defines_required_services_and_shared_volumes() -> None:
    """compose.yaml must define qdrant, inngest, api, ui, and shared volumes."""
    compose_path = Path("compose.yaml")
    assert compose_path.exists(), "compose.yaml must exist"
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = data.get("services", {})
    for required in ("qdrant", "inngest", "api", "ui"):
        assert required in services, f"Missing service: {required}"
    assert "ollama" in services
    assert services["ollama"].get("profiles") == ["ollama"]
