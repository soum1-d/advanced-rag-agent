# Implementation Plan: Remove OpenAI Completely (Gemini + Local Ollama Only)

**Track ID:** `remove_openai_gemini_ollama_20261210`  
**Methodology:** Conductor TDD (Red → Green → Refactor) + Gravitas Verification + CodeRabbit Review

---

## Phase 1: Dependencies, Config & OpenAI Removal

- [x] Task: Remove `openai` dependency and update `Settings` / `.env.example` / `tech-stack.md` (`d3d4ae7`)
  - [x] Update `tests/unit/test_config.py` and `tests/unit/test_package_imports.py` to assert `Settings()` defaults (`ai_provider == "router"`, `embedding_provider == "gemini"`, `embedding_model == "gemini-embedding-001"`, `embedding_dim == 768`) and ensure no `openai_api_key` or `rag_agent.providers.openai_provider` references remain (Red).
  - [x] Replace `openai>=...` with `google-genai>=1.0.0` in `pyproject.toml`, run `uv lock && uv sync --group dev`, update `src/rag_agent/config.py`, `.env.example`, `.env`, and `conductor/tech-stack.md` (Green + Refactor).
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)

## Phase 2: Native `google-genai` Gemini & Native `httpx` Ollama Providers

- [x] Task: Replace `openai_provider.py` with native `Gemini` and `Ollama` adapters
  - [x] Update `tests/unit/test_providers.py` and `tests/unit/test_model_router.py` for native `google-genai` (`gemini-embedding-001`, `gemini-2.5-flash`) and `httpx` Ollama (`/api/embed`, `/api/chat` NDJSON streaming), `429` retry mapping, and `400` `ProviderInputError` mapping (Red).
  - [x] Delete `src/rag_agent/providers/openai_provider.py`, implement native `src/rag_agent/providers/gemini_provider.py` and `src/rag_agent/providers/ollama_provider.py`, update `src/rag_agent/providers/factory.py` and `src/rag_agent/providers/router.py`, and update `src/rag_agent/telemetry.py` (`MODEL_COST_PER_1K` for Gemini/Ollama) (Green + Refactor).
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)

## Phase 3: Integration Tests, `.coderabbit.yaml` & Final Quality Gates

- [x] Task: Update integration tests, add `.coderabbit.yaml`, and run CodeRabbit + full suite
  - [x] Update `tests/integration/test_api_routes.py`, `tests/integration/test_inngest_mount.py`, and `tests/unit/test_telemetry.py` to remove any remaining OpenAI mocks/strings (Red/verify).
  - [x] Create `.coderabbit.yaml` tailored for Python 3.12, `ruff`, `pyright`, `pytest`, and Conductor workflow rules (Green).
  - [x] Run `uv run pytest -m "unit or integration" --cov=src/rag_agent --cov-fail-under=80`, `ruff check .`, `ruff format --check .`, `pyright`, `docker compose config -q`, and run CodeRabbit review (`coderabbit` CLI if installed locally / `coderabbit_coderabbit` MCP) (Verify).
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)
