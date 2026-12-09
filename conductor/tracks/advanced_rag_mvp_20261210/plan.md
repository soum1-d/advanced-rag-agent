# Implementation Plan: Production-Ready Advanced RAG AI Agent

**Track ID:** `advanced_rag_mvp_20261210`  
**Gravitas Classification:** Tier 2 (`planning: "deep"`, `context_depth: "dependency"`, `verification_depth: "impact"`, `delegation: "conditional"`)  
**Methodology:** Strict TDD (Red -> Green -> Refactor) per [Workflow](../../workflow.md), enforcing `>80%` test coverage, `ruff`, `pyright`, and phase-end manual verification checkpoints.

---

## Gravitas Adversarial Critique & Risk Mitigations

| Risk / Failure Mode | Severity | Concrete Mitigation Built Into Plan |
|---------------------|----------|------------------------------------|
| Host default `python3` is `3.15.2` (`onnxruntime`/`fastembed` lack `cp315` wheels) | High | Pin `requires-python = ">=3.12,<3.14"` + `.python-version = "3.12"` using `uv` (`cpython-3.12.16` installed locally). |
| `docker` CLI not currently installed on host | High | Target Docker Qdrant in `compose.yaml` & `QdrantStore(url=...)` as requested; isolate offline tests (`unit`/`integration`) from `@pytest.mark.docker` server parity tests. |
| `QdrantClient.search()` removed in `qdrant-client >= 1.16.0` | High | Use `query_points()` with dual `Prefetch` + `FusionQuery(fusion=Fusion.RRF)` exclusively. |
| RRF rank score incompatibility (`1 / (k + r_d)`) with cosine thresholds | High | Apply `min_score` abstention strictly to calibrated cross-encoder reranker scores (or dense cosine when reranker disabled), never raw RRF scores; attach `filter=` to **every** `Prefetch` leg. |
| `inngest` `ctx.step.run` executes sync callables on uvicorn asyncio loop | High | Wrap blocking I/O in `asyncio.to_thread(...)`; isolate non-thread-safe `PyMuPDF` inside `ProcessPoolExecutor`. |
| Inngest step output >4 MB cap & non-deterministic replays | High | Persist parsed chunks in shared `./artifacts` store keyed by `(doc_id, generation_id)`; return `<64 KB` step summaries; generate IDs inside `ctx.step.run`. |
| Generation visibility gap & trailing orphan chunks on re-upload | High | Upsert new `generation_id` points first, flip active generation manifest atomically, then delete `doc_id == X AND generation_id != new_gen` points. |
| SSE streaming vs. `step.ai.infer` architectural contradiction | High | Use Inngest for durable async ingestion/deletion; handle `/api/v1/chat` SSE streaming directly via async `LLMProvider.stream()` + optional non-blocking telemetry event. |
| OpenAI/Gemini/Ollama embedding batch/token-limit failures | High | Token-budgeted batching via `tiktoken` (`max_items`, `max_total_tokens`, `max_input_tokens`), empty-chunk guards, `RetryAfterError` on `429`, `NonRetriableError` on `400`. |
| Streamlit rerun re-ingestion & post-delete hash lockout | High | Explicit Upload/Ingest workflow + server-side `doc_hash` idempotency; sync `httpx.Client` with timeouts (zero `asyncio.run` in Streamlit). |

---

## Phase 0: Toolchain Lock, Package Skeleton & Docker Compose Foundation [checkpoint: e94c135]

- [x] Task: Initialize Python 3.12 `uv` project, strict tooling config, and directory layout (`0b6628a`)
  - [x] Write initial smoke test `tests/unit/test_package_imports.py` asserting clean import of `rag_agent` submodules with `OPENAI_API_KEY` unset and Qdrant offline (Red: fails before package exists).
  - [x] Create `.python-version` (`3.12`), `.gitignore`, `.env.example`, and `pyproject.toml` (`requires-python = ">=3.12,<3.14"`, separated runtime vs `[dependency-groups] dev`, `pytest` markers `unit`, `integration`, `docker`, `live`, `ruff`, `pyright`).
  - [x] Create modular package skeleton under `src/rag_agent/` (`__init__.py`, `config.py`, `schemas.py`, `storage/`, `providers/`, `parsing/`, `retrieval/`, `workflows/`, `api/`, `ui/`) with zero import-time side effects, then run `uv sync --group dev` and verify `tests/unit/test_package_imports.py`, `ruff`, and `pyright` pass (Green + Refactor).
- [x] Task: Create Docker Compose stack and runtime configuration (`e94c135`)
  - [x] Write unit tests `tests/unit/test_config.py` validating `Settings` defaults, production `INNGEST_SIGNING_KEY` fail-closed validation, and collection naming `docs_<provider>_<model>_<dim>` (Red).
  - [x] Implement `src/rag_agent/config.py` (`pydantic-settings`) and `compose.yaml` (`qdrant`, `inngest`, `api`, `ui`, optional `ollama` profile with shared `./uploads` and `./artifacts` volumes) + `Dockerfile` (Green).
  - [x] Validate `docker compose config` (if Docker installed; otherwise verify YAML schema statically via test) and re-run offline checks (Refactor).
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 1: Schemas, Security Guards, Docker Qdrant Store & Provider Protocols

- [ ] Task: Define Pydantic v2 domain schemas and upload/path security guards
  - [ ] Write failing tests `tests/unit/test_security_and_schemas.py` covering `source_id: str | None = None`, `RAGQueryResult`, path traversal (`../evil.pdf`), extension spoofing (fake `.pdf` magic bytes), >50 MB rejection, `is_relative_to` containment, and `top_k` bounds (`1..50`) (Red).
  - [ ] Implement `src/rag_agent/schemas.py` and `src/rag_agent/security.py` (`sanitize_filename`, `validate_upload_bytes`, `resolve_safe_path`, `compute_sha256`) (Green + Refactor).
- [ ] Task: Implement Docker Qdrant store using `query_points()` and hybrid schema
  - [ ] Write failing unit/mocked-client tests `tests/unit/test_vector_db.py` verifying `QdrantStore` uses `query_points` (never `search`), validates dimension compatibility on existing collections, attaches `filter=` inside **every** `Prefetch` leg for `FusionQuery(fusion=Fusion.RRF)`, batches `upsert`, and executes generation-scoped deletion (`doc_id == X AND generation_id != new_gen`) (Red).
  - [ ] Implement `src/rag_agent/storage/qdrant_store.py` and `src/rag_agent/storage/artifact_store.py` (`ArtifactStore` + active generation manifest JSON/SQLite metadata) with lifecycle `close()` support (Green + Refactor).
- [ ] Task: Implement Multi-Provider `EmbeddingProvider` and `LLMProvider` protocols
  - [ ] Write failing tests `tests/unit/test_providers.py` covering empty-input rejection, `tiktoken` token-budgeted batching, oversized chunk splitting/rejection (`>8192` tokens), `429` retry-after mapping, `400` non-retriable mapping, and provider factory resolution for `openai`, `gemini`, and `ollama` (Red).
  - [ ] Implement `src/rag_agent/providers/base.py`, `openai_provider.py`, `gemini_provider.py`, `ollama_provider.py`, and `factory.py` with explicit `httpx`/SDK timeouts and streaming `LLMProvider.stream()` support (Green + Refactor).
- [ ] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 2: Durable Inngest Workflows & Generation-Atomic Idempotency

- [ ] Task: Implement shared artifact-offloaded, generation-atomic ingestion workflow
  - [ ] Write failing integration tests `tests/integration/test_ingest_workflow.py` verifying: (a) step JSON outputs stay `<64 KB` (no raw chunks/vectors in Inngest state), (b) unchanged `doc_hash` skips re-embedding idempotently, (c) modified re-upload with fewer chunks leaves zero stale trailing vectors and zero mid-upsert 0-chunk gaps, (d) blocking parse/embed work does not stall concurrent FastAPI async healthchecks (`<50 ms`), and (e) typed `inngest.Concurrency`, `Throttle`, `RateLimit`, and `output_type` are registered (Red).
  - [ ] Implement `src/rag_agent/workflows/client.py` and `src/rag_agent/workflows/ingest.py` (`rag/ingest_document`, `rag/delete_document`) using `await asyncio.to_thread(...)` / `ProcessPoolExecutor`, artifact key handoff, and atomic generation swap + cleanup (Green + Refactor).
- [ ] Task: Verify local Inngest dev endpoint serving and fail-closed production auth
  - [ ] Write failing integration tests `tests/integration/test_inngest_mount.py` verifying `/api/inngest` registration via `inngest.fast_api.serve(...)` and fail-closed startup when `APP_ENV=production` lacks `INNGEST_SIGNING_KEY` (Red).
  - [ ] Wire `inngest_client` and FastAPI lifespan in `src/rag_agent/api/app.py` (Green + Refactor).
- [ ] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 3: Layout-Aware Multi-Format Parsing, Sparse BM25 & Cross-Encoder Reranking

- [ ] Task: Build process-safe multi-format parser and page/section chunker
  - [ ] Write failing tests `tests/unit/test_parsing.py` with fixture `.pdf`, `.docx`, `.md`, `.txt`, and `.csv` payloads asserting Markdown table preservation, cross-page continuity, `NonRetriableError` on empty/image-only PDFs, `ProcessPoolExecutor` execution for `PyMuPDF`, and complete chunk metadata (`doc_id`, `source`, `page_number`, `page_span`, `section_heading`, `chunk_index`, `generation_id`) (Red).
  - [ ] Implement `src/rag_agent/parsing/registry.py`, `pdf_parser.py` (`PyMuPDF` `to_markdown()`), `office_text_parsers.py`, and `chunker.py` (Green + Refactor).
- [ ] Task: Implement sparse vector encoder (`fastembed`), hybrid retrieval, and calibrated reranker
  - [ ] Write failing tests `tests/unit/test_retrieval_pipeline.py` verifying: (a) lazy initialization (no model load at import), (b) sparse BM25/SPLADE + dense dual `Prefetch` with per-leg `filter=` and `FusionQuery(fusion=Fusion.RRF)`, (c) over-retrieval `top_k * 4` -> cross-encoder `Reranker`, and (d) `min_score` abstention applied ONLY to calibrated reranker scores (or dense cosine when reranker disabled, never raw RRF scores) (Red).
  - [ ] Implement `src/rag_agent/retrieval/sparse.py`, `reranker.py`, and `retriever.py` (Green + Refactor).
- [ ] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 4: API-Decoupled Conversational Chat, Citation Integrity & Streamlit UI

- [ ] Task: Build FastAPI REST & SSE endpoints (`/api/v1/documents`, `/api/v1/chat`)
  - [ ] Write failing integration tests `tests/integration/test_api_routes.py` covering multipart upload + validation (`POST /api/v1/documents`), document list/status (`GET /api/v1/documents`, `GET /api/v1/documents/{doc_id}`), deletion (`DELETE /api/v1/documents/{doc_id}`), and `POST /api/v1/chat` SSE event sequence (`metadata` -> `delta` -> `citations` -> `done`) + structured abstention on low-relevance retrieval (Red).
  - [ ] Implement `src/rag_agent/api/routes/documents.py`, `src/rag_agent/api/routes/chat.py`, and FastAPI lifespan wiring (Green + Refactor).
- [ ] Task: Implement multi-turn query rewriting, prompt-injection delimiters, and citation verifier
  - [ ] Write failing tests `tests/unit/test_chat_grounding.py` covering follow-up question condensation, `<retrieved_context>` XML wrapping against embedded PDF prompt-injection payloads, and strict citation verification stripping/rejecting fabricated `[Source: ...]` references (Red).
  - [ ] Implement `src/rag_agent/chat/condenser.py`, `prompting.py`, `citations.py`, and `service.py` (Green + Refactor).
- [ ] Task: Build API-decoupled Streamlit Chat & Document Management UI
  - [ ] Write failing Streamlit `AppTest` tests `tests/integration/test_streamlit_ui.py` verifying: zero `asyncio.run` calls, explicit `httpx.Client` timeouts/error banners, no duplicate re-ingestion across reruns/questions, working document filter + expandable citation cards, and deleting + re-uploading the same PDF without client-hash lockout (Red).
  - [ ] Implement `src/rag_agent/ui/api_client.py` and `src/rag_agent/ui/streamlit_app.py` (Green + Refactor).
- [ ] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Phase 5: Structured Telemetry, Final Coverage Gate & Docker Parity Tests

- [ ] Task: Add `structlog` telemetry for stage latency, token counts, and estimated cost
  - [ ] Write failing tests `tests/unit/test_telemetry.py` asserting JSON log payload fields (`request_id`, `event_id`, `parse_ms`, `embed_ms`, `retrieve_ms`, `rerank_ms`, `llm_ms`, `prompt_tokens`, `completion_tokens`, `estimated_usd`) and zero secret/API-key leakage (Red).
  - [ ] Implement `src/rag_agent/telemetry.py` and integrate across ingestion and chat pipelines (Green + Refactor).
- [ ] Task: Add `@pytest.mark.docker` Qdrant + Inngest parity suite and enforce full quality gates
  - [ ] Write `tests/docker/test_qdrant_parity.py` (`@pytest.mark.docker`) verifying live Qdrant container hybrid RRF + `Prefetch(filter=...)` behavior, generation-atomic swap, and `Inngest` dev server flow execution (Red/skip-guarded when Docker is absent, documented clearly).
  - [ ] Run full offline quality gate: `ruff check .`, `ruff format --check .`, `pyright`, `pytest -m "unit or integration" --cov=src/rag_agent --cov-fail-under=80` (target `>=80%`), and `docker compose config` verification (Green).
- [ ] Task: Phase Verification & Checkpoint (Refer to workflow.md)

---

## Rollback & Recovery Strategy
- Each phase ends with a clean commit + `git notes` verification checkpoint per [Workflow](../../workflow.md).
- Collection schema changes are isolated via `docs_<provider>_<model>_<dim>` namespacing.
- Any failing phase can be cleanly rolled back via Conductor revert (`conductor-revert`) without corrupting prior verified phases.
