# Production-Ready Advanced RAG AI Agent

A production-hardened Retrieval-Augmented Generation (RAG) application built with **Python 3.12**, **FastAPI**, **Inngest**, **Docker Qdrant**, **PyMuPDF**, **fastembed**, **Google Gemini**, **local Ollama**, and **Streamlit**.

## Key Features
- **Durable Ingestion Workflows (Inngest):** Artifact-offloaded parsing and embedding (`<64 KB` step payloads), `ProcessPoolExecutor` PDF isolation, SHA-256 `doc_hash` deduplication, generation-atomic Qdrant upserts, and stale-generation cleanup.
- **Hybrid Retrieval & Calibrated Reranking:** Named `dense` (`gemini-embedding-001` or `nomic-embed-text`) + `sparse` (`Qdrant/bm25` via `fastembed`) vectors merged with Qdrant `query_points()` (`Prefetch` + `FusionQuery(RRF)`), followed by sigmoid-calibrated cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) and abstention thresholding.
- **Dynamic Complexity-Based Model Routing:**
  - **Easy queries & query condensation** → local **Ollama** (`llama3.2`, zero API cost)
  - **Complex / comparative / multi-doc / deep-history queries** → **Google Gemini** (`gemini-3.5-flash-lite`) with automatic fallback if Ollama is unreachable.
- **Grounded Conversational Chat & Citations:** Real-time FastAPI SSE streaming (`/api/v1/chat`), `<retrieved_context>` XML prompt-injection delimiters, and verified `[Source: filename, p.X]` citations.
- **Multi-Format Parsing & Security:** Supports `.pdf`, `.docx`, `.md`, `.txt`, `.csv` with filename sanitization, magic-byte validation, 50 MB size limits, and path-containment checks.
- **API-Decoupled Streamlit UI:** Chat tab (document filter, top-k slider, expandable citations, routing badge) and Documents tab (upload, status, chunk count, delete).

---

## Quick Start

### 1. Prerequisites
- **Python 3.12** & [`uv`](https://docs.astral.sh/uv/)
- **Docker** (Docker Desktop or `colima` + `docker-compose`)
- **Node.js** (for `inngest-cli` local dev server)
- **Ollama** (`ollama pull llama3.2`) + a **Google Gemini API key**

### 2. Install Dependencies & Configure `.env`
```bash
uv python install 3.12
uv sync --group dev
cp .env.example .env
```
Set your `GEMINI_API_KEY` in `.env` (and adjust `EASY_MODEL` / `EMBEDDING_PROVIDER` if desired).

### 3. Start Services
```bash
# Start Docker Qdrant (port 6333)
docker compose up -d qdrant

# Terminal 1: FastAPI backend (port 8000)
uv run uvicorn rag_agent.api.app:app --host 127.0.0.1 --port 8000

# Terminal 2: Inngest Dev Server (port 8288)
npx --ignore-scripts=false inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery

# Terminal 3: Streamlit UI (port 8501)
uv run streamlit run src/rag_agent/ui/streamlit_app.py
```

Open **`http://localhost:8501`** (and **`http://localhost:8288`** for Inngest traces, **`http://localhost:6333/dashboard`** for Qdrant).

---

## Development & Quality Checks
```bash
CI=true uv run pytest -m "unit or integration" --cov=src/rag_agent --cov-fail-under=80
CI=true uv run ruff check .
CI=true uv run ruff format --check .
CI=true uv run pyright
```
