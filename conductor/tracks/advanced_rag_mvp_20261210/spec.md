# Track Specification: Production-Ready Advanced RAG AI Agent

## Overview
Build a production-hardened Retrieval-Augmented Generation (RAG) application inspired by Tech With Tim's Python + FastAPI + Inngest + Qdrant + Streamlit blueprint (`https://youtu.be/AUQJ9eeP-Ls`), resolving all critical tutorial defects and adding high-ROI retrieval, parsing, multi-provider, conversational UI, and testability upgrades.

## Positive Modifications Over Baseline Video Architecture
1. **Toolchain & Runtime Hardening:**
   - Pin Python `3.12` (`requires-python = ">=3.12,<3.14"`) via `uv` to avoid missing `cp315` wheels for `onnxruntime`/`fastembed`.
   - Use **Dockerized Qdrant** (`qdrant/qdrant` via `compose.yaml`) and migrate removed `QdrantClient.search()` to `query_points()`.
   - Remove all import-time side effects (`QdrantStore()`, `OpenAI()`) in favor of FastAPI `lifespan` dependency injection.
2. **Security, Validation & Idempotent Storage:**
   - Sanitize uploaded filenames (`Path(name).name`), verify extensions + magic bytes (`%PDF-`, ZIP `PK`, UTF-8), enforce 50 MB size limits, and enforce `resolved.is_relative_to(uploads_dir.resolve())` on ingestion.
   - Fail closed on startup if `APP_ENV=production` and `INNGEST_SIGNING_KEY` is unset.
   - Content-hash (`doc_hash` SHA-256) dedup + **generation-atomic upserts** (`doc_id:generation_id:chunk_index`, upsert new generation -> flip active metadata -> delete prior generations) so updates never leak stale orphan chunks or leave a 0-chunk visibility gap.
3. **Durable Non-Blocking Orchestration:**
   - Offload blocking parsing (`ProcessPoolExecutor` for non-thread-safe `PyMuPDF`) and sync/blocking network work (`asyncio.to_thread` / `AsyncOpenAI`) inside `async def` Inngest handlers so Uvicorn's asyncio loop never stalls.
   - Offload parsed chunks to a shared artifact store (`./artifacts`) keyed by `(doc_id, generation_id)` so Inngest step JSON outputs stay `<64 KB` (far below the 4 MB step limit).
   - Separate execution models cleanly: Inngest runs durable async ingestion/deletion; FastAPI `/api/v1/chat` streams real-time SSE tokens via async `LLMProvider.stream()` (with optional non-blocking Inngest telemetry event).
4. **High-ROI Retrieval & Parsing Quality:**
   - Multi-format parser registry (`.pdf` via `PyMuPDF` `doc.to_markdown()`, `.docx`, `.md`, `.txt`, `.csv`) preserving `page_number`, `page_span`, `section_heading`, `doc_id`, `source`, and `chunk_index`.
   - Hybrid Dense + Sparse (`fastembed` BM25/SPLADE with `Modifier.IDF`) Qdrant collections namespaced by `(provider, embed_model, dim)`, queried via dual `Prefetch(filter=...)` legs merged with `FusionQuery(fusion=Fusion.RRF)`.
   - Cross-encoder `Reranker` over `top_k * 4` candidates, with `min_score` abstention applied **strictly to calibrated reranker scores (or dense cosine when reranking is disabled — never raw RRF rank scores)**.
5. **Conversational Intelligence, Grounding & Multi-Provider Abstraction:**
   - `EmbeddingProvider` (with provider-aware `tiktoken` batching + `429`/`400` error mapping) and `LLMProvider` protocols supporting **OpenAI** (default), **Gemini**, and **Ollama**.
   - Multi-turn query condensation, indirect prompt-injection XML delimiters (`<retrieved_context>`), verified `[Source: filename, p.X]` inline citations, and structured abstention when evidence is insufficient.
6. **API-Decoupled Streamlit UI & Telemetry:**
   - Streamlit `st.chat_message` UI + Document Management tab (status, chunk counts, filter, delete/reindex) communicating via `httpx.Client` to FastAPI `/api/v1/*` endpoints (eliminating rerun re-ingestion loops, `asyncio.run` collisions, and direct disk/Inngest polling hacks).
   - `structlog` JSON telemetry tracking `request_id`, `event_id`, stage latencies, token usage, and estimated USD cost.

## Functional Requirements
- **FR-1 Upload & Validation:** `POST /api/v1/documents` accepts `.pdf`, `.docx`, `.md`, `.txt`, `.csv` up to 50 MB, sanitizes filenames, validates magic bytes, computes `doc_hash`, stores file under `uploads_dir`, and triggers `rag/ingest_document` (skipping redundant work if `doc_hash` already active).
- **FR-2 Durable Ingestion:** Inngest `rag/ingest_document` parses via process/thread offloading, writes chunk artifacts to shared storage, embeds in token-budgeted batches, performs generation-atomic Qdrant upsert (dense + sparse), updates active generation manifest, and deletes stale generations.
- **FR-3 Document Lifecycle Management:** `GET /api/v1/documents`, `GET /api/v1/documents/{doc_id}`, and `DELETE /api/v1/documents/{doc_id}` inspect status/chunk counts and delete vectors + artifacts cleanly.
- **FR-4 Hybrid Retrieval & Reranking:** `query_points()` executes dual `Prefetch` legs (attaching `filter=` to **every** `Prefetch` leg) merged with `FusionQuery(fusion=Fusion.RRF)`, followed by cross-encoder reranking and calibrated abstention checks.
- **FR-5 Conversational Streaming Chat & Citations:** `POST /api/v1/chat` condenses multi-turn follow-ups, wraps retrieved passages in XML delimiters, streams tokens over SSE, validates that every emitted citation maps to retrieved chunk IDs, and returns a structured abstention when score < calibrated threshold.
- **FR-6 Multi-Provider Switching:** Configuring `AI_PROVIDER=openai|gemini|ollama` (and embedding provider/model env vars) switches adapters seamlessly and targets `docs_<provider>_<model>_<dim>` collections.
- **FR-7 Streamlit UI:** Provides Chat tab (multi-turn history, document filter, streaming/rendered answer, expandable page-level citation cards) and Documents tab (explicit Upload & Ingest flow, status badges, delete/reindex buttons).

## Non-Functional Requirements
- **NFR-1 Python & Testability:** Python `3.12` (`>=3.12,<3.14`), zero import-time network/model/credential calls, `ruff check .` = 0 warnings, `pyright` = 0 errors, and `>=80%` unit+integration coverage (`pytest -m "unit or integration"`).
- **NFR-2 Async Responsiveness:** Event loop healthchecks remain `<50 ms` while ingestion parsing/embedding runs.
- **NFR-3 Security:** No path traversal outside `uploads_dir`, fail-closed signing key enforcement in `APP_ENV=production`, and indirect prompt-injection delimiters on retrieved text.
- **NFR-4 Container Parity:** `compose.yaml` defines `qdrant`, `inngest`, `api`, `ui`, and optional `ollama` profile sharing `./uploads` and `./artifacts` volumes.

## Acceptance Criteria
- **AC-1:** `uv run --python 3.12 pytest -m "unit or integration" --cov=src/rag_agent --cov-fail-under=80` passes with 0 failures and zero `OPENAI_API_KEY` or Docker requirement for offline tests.
- **AC-2:** `ruff check .`, `ruff format --check .`, and `pyright` pass with 0 errors/warnings.
- **AC-3:** Path traversal (`../evil.pdf`), extension spoofing (non-PDF magic bytes), oversized uploads (`>50 MB`), and invalid `top_k` (`<=0` or `>50`) are rejected with `4xx` / `NonRetriableError`.
- **AC-4:** Re-ingesting a modified document with fewer chunks replaces prior chunks atomically without leaving orphaned trailing vectors or 0-chunk query gaps.
- **AC-5:** Filtered hybrid RRF queries place `filter=` on every `Prefetch` leg and return zero out-of-filter documents; calibrated score thresholds apply strictly to reranker (or dense cosine) scores.
- **AC-6:** Interactive `/api/v1/chat` condenses follow-ups, streams SSE `metadata` / `delta` / `citations` / `done` events, enforces retrieved-chunk citation integrity, and abstains cleanly when no evidence clears threshold.
- **AC-7:** Streamlit `AppTest` verifies chat interactions, document deletion, and re-uploading a deleted PDF work without duplicate rerun ingestion or `asyncio.run` errors.
- **AC-8:** `docker compose config` validates cleanly; Docker parity integration suite (`@pytest.mark.docker`) verifies live Qdrant + Inngest E2E once Docker is available on host.

## Out of Scope (Deferred to Future Track 2)
- Automated RAGAS golden-dataset evaluation harness (`@pytest.mark.eval`)
- Corrective / Self-RAG bounded retry loop and Small-to-Big parent-child retrieval
- Corpus-versioned Semantic Cache (`ENABLE_SEMANTIC_CACHE`)
- Multi-tenant JWT/RBAC enforcement and OpenTelemetry OTLP exporter (`Arize Phoenix` / `Langfuse`)
