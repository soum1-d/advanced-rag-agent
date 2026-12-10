# Technology Stack

## Core Runtime & Package Management
- **Language:** Python `3.12` (`requires-python = ">=3.12,<3.14"`, pinned via `.python-version = 3.12`)
  - *Rationale:* `fastembed` / `onnxruntime` lack `cp315` macOS arm64 wheels and `llama-index` ecosystem integrations cap `<3.14`; `uv` manages the pinned `3.12` environment cleanly.
- **Package Manager:** `uv` (`pyproject.toml` + `uv.lock`) with separated `[dependency-groups]` (`dev`, optional `eval`/`ocr`).
- **Containerization:** Docker & Docker Compose (`compose.yaml`) for Qdrant, Inngest Dev Server, FastAPI API, Streamlit UI, and optional Ollama profile.

## Backend, Orchestration & Parsing
- **Web API & Streaming:** `FastAPI` + `Uvicorn` (`/api/v1/documents`, `/api/v1/chat` SSE, `/api/inngest`).
- **Durable Workflow Orchestration:** `inngest` Python SDK (`>=0.5`) + `inngest-cli` Dev Server (`npx --ignore-scripts=false inngest-cli@latest dev`, port `8288`).
  - *Execution split:* Durable ingestion/deletion/reindexing runs in Inngest (`ctx.step.run`, typed `Concurrency`, `Throttle`, `RateLimit`, artifact-key offloading `<64 KB`); interactive `/api/v1/chat` streams tokens directly from FastAPI `LLMProvider.stream()` over SSE with optional non-blocking telemetry events.
- **Document Parsing & Chunking:** `PyMuPDF` (`doc.to_markdown()` in `ProcessPoolExecutor` for thread-safety), `python-docx`, and section/page-aware Markdown/text/CSV chunking (`llama-index-core` node parsers or deterministic section splitters).

## Vector Storage & Retrieval
- **Vector Database:** **Dockerized Qdrant** (`qdrant/qdrant` on port `6333` / `QDRANT_URL`, managed via `compose.yaml`) with `qdrant-client >= 1.16` using `query_points()` (never removed `search()`).
- **Hybrid Search & Reranking:** Named `dense` (cosine) + `sparse` (`Modifier.IDF` via `fastembed` `Qdrant/bm25` or SPLADE) vectors merged with dual `Prefetch(filter=...)` legs and `FusionQuery(fusion=Fusion.RRF)`, followed by a pluggable cross-encoder `Reranker` (`fastembed` / API reranker) with calibrated score thresholding.
- **Collection Namespacing:** Collections namespaced by embedding provider/model/dimension (e.g., `docs_<provider>_<model>_<dim>`) with payload indexes on `doc_id`, `source`, `doc_hash`, and `generation_id`.

## AI Providers (Gemini + Local Ollama Only)
- **Cloud Provider (Complex & Default Embeddings):** Google Gemini via native `google-genai` SDK (`gemini-embedding-001` embeddings, `gemini-3.5-flash-lite` chat).
- **Local Provider (Easy Tier & Optional Local Embeddings):** Local Ollama via `httpx.AsyncClient` (`llama3.2` easy chat, optional `nomic-embed-text` embeddings) at `http://127.0.0.1:11434`.
- **Dynamic Routing:** `RoutedLLMProvider` (`AI_PROVIDER=router`) routes simple queries to Ollama and complex queries to Gemini with automatic fallback.

## Frontend, Observability & Quality
- **UI:** `Streamlit` (`st.chat_message`, document filter selector, expandable page-citation badges, Document Management tab) communicating strictly via `httpx.Client` to FastAPI REST/SSE endpoints.
- **Telemetry & Logging:** `structlog` structured JSON logs (`request_id`, `event_id`, stage latencies, token counts, estimated USD cost).
- **Testing & Static Analysis:** `pytest`, `pytest-asyncio`, `pytest-cov` (`>=80%` target), Streamlit `AppTest`, `ruff`, and `pyright` (`@pytest.mark.unit`, `@pytest.mark.integration`, `@pytest.mark.docker`, `@pytest.mark.live`).
