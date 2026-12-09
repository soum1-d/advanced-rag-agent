"""Inngest client factory configured from Settings."""

import logging

import inngest

from rag_agent.config import Settings


def create_inngest_client(settings: Settings) -> inngest.Inngest:
    """Create a typed Inngest client with PydanticSerializer."""
    return inngest.Inngest(
        app_id="rag_agent",
        logger=logging.getLogger("uvicorn"),
        is_production=settings.app_env == "production",
        signing_key=settings.inngest_signing_key or None,
        serializer=inngest.PydanticSerializer(),
    )
