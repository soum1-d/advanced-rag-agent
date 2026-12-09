"""Integration tests for FastAPI app lifespan and Inngest endpoint mount."""

import pytest
from fastapi.testclient import TestClient


@pytest.mark.integration
def test_fastapi_mounts_inngest_endpoint_and_healthcheck() -> None:
    """FastAPI app must expose /health and /api/inngest without live Qdrant."""
    from rag_agent.api.app import create_app
    from rag_agent.config import Settings

    app = create_app(Settings(app_env="development", inngest_dev=True))
    route_paths = {getattr(r, "path", "") for r in app.routes}
    assert "/health" in route_paths
    assert "/api/inngest" in route_paths

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


@pytest.mark.integration
def test_create_app_fails_closed_in_production_without_signing_key() -> None:
    """Production app startup must reject empty INNGEST_SIGNING_KEY."""
    from rag_agent.config import Settings

    with pytest.raises(ValueError, match="INNGEST_SIGNING_KEY"):
        Settings(app_env="production", inngest_signing_key="")
