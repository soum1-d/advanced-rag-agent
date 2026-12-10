"""Application settings and environment configuration."""

import re
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration loaded from environment or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "staging", "production"] = "development"
    inngest_dev: bool = True
    inngest_api_base: str = "http://127.0.0.1:8288/v1"
    inngest_signing_key: str = ""

    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str = ""

    ai_provider: Literal["gemini", "ollama", "router"] = "router"
    embedding_provider: Literal["gemini", "ollama"] = "gemini"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = Field(default=768, ge=1)
    llm_model: str = "gemini-3.5-flash-lite"

    easy_provider: Literal["ollama", "gemini"] = "ollama"
    easy_model: str = "llama3.2"
    complex_provider: Literal["gemini", "ollama"] = "gemini"
    complex_model: str = "gemini-3.5-flash-lite"
    routing_context_chars_threshold: int = Field(default=4000, ge=200)

    gemini_api_key: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"

    uploads_dir: Path = Path("./uploads")
    artifacts_dir: Path = Path("./artifacts")
    max_upload_mb: int = Field(default=50, ge=1, le=500)
    min_rerank_score: float = Field(default=0.35, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_production_security(self) -> "Settings":
        """Fail closed in production if Inngest signing key is missing."""
        if self.app_env == "production" and not self.inngest_signing_key.strip():
            raise ValueError("INNGEST_SIGNING_KEY must be set when APP_ENV=production.")
        return self

    @property
    def collection_name(self) -> str:
        """Return Qdrant collection name namespaced by embedding model & dim."""
        safe_model = re.sub(r"[^a-zA-Z0-9]+", "_", self.embedding_model).strip("_")
        return f"docs_{self.embedding_provider}_{safe_model}_{self.embedding_dim}"
