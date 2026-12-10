# Track Specification: Remove OpenAI Completely (Gemini + Local Ollama Only)

## Overview
Eliminate **all** `openai` SDK dependencies, configuration keys, providers, and pricing/telemetry references from the codebase so the RAG AI Agent runs strictly on **Google Gemini** (`google-genai` for `gemini-embedding-001` embeddings + `gemini-2.5-flash` complex reasoning) and **local Ollama** (`httpx` native client for `llama3.2` easy queries and optional local `nomic-embed-text` embeddings), paired with **CodeRabbit** repository review configuration (`.coderabbit.yaml`).

## Functional Requirements
- **FR-1 Dependency & Code Removal:** Remove `openai` from `pyproject.toml` (`uv.lock`), delete `src/rag_agent/providers/openai_provider.py`, and remove all `"openai"` / `OPENAI_API_KEY` / `gpt-4o-*` / `text-embedding-3-*` references from `src/`, `tests/`, `.env.example`, and `conductor/tech-stack.md`.
- **FR-2 Native Gemini Provider (`google-genai`):** Implement `GeminiEmbeddingProvider` (`gemini-embedding-001` with `output_dimensionality=settings.embedding_dim`, default `768` or `3072`) and `GeminiLLMProvider` (`gemini-2.5-flash`, `complete` + async `stream`) using the official `google-genai` SDK (`client.aio.models.*`) with batching and `429`/`400` error mapping.
- **FR-3 Native Ollama Provider (`httpx.AsyncClient`):** Implement `OllamaEmbeddingProvider` and `OllamaLLMProvider` directly against Ollama's local HTTP API (`/api/embed`, `/api/chat` streaming) with zero OpenAI SDK dependency.
- **FR-4 Default Routing & Config:** Set `Settings` defaults to `ai_provider="router"`, `easy_provider="ollama"`, `easy_model="llama3.2"`, `complex_provider="gemini"`, `complex_model="gemini-2.5-flash"`, `embedding_provider="gemini"`, `embedding_model="gemini-embedding-001"`, `embedding_dim=768` (configurable to `3072`).
- **FR-5 Telemetry & Documentation Sync:** Update `src/rag_agent/telemetry.py` (`MODEL_COST_PER_1K` for Gemini + zero-cost Ollama), `.env.example`, `.env`, and `conductor/tech-stack.md`.
- **FR-6 CodeRabbit Configuration:** Add `.coderabbit.yaml` configured for Python 3.12, `ruff`, `pyright`, `pytest` gates, and Conductor SDD paths.

## Acceptance Criteria
- **AC-1:** `grep -ri "openai" pyproject.toml src/ tests/ .env.example` returns zero matches (except historical archive notes if any; zero in code/deps/tests).
- **AC-2:** `Settings()` defaults cleanly to Gemini (`gemini-embedding-001`) + Router (`ollama`/`llama3.2` easy → `gemini`/`gemini-2.5-flash` complex) with no `OPENAI_API_KEY` field.
- **AC-3:** `GeminiEmbeddingProvider` and `OllamaEmbeddingProvider` pass batching, empty-input, `429` retry, and `400` non-retriable unit tests without `openai`.
- **AC-4:** `.coderabbit.yaml` validates cleanly and is committed for automated PR/local reviews.
- **AC-5:** `uv run pytest -m "unit or integration" --cov=src/rag_agent --cov-fail-under=80`, `ruff check .`, `ruff format --check .`, `pyright`, and `docker compose config -q` pass cleanly.
