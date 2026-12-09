# Implementation Plan: Dynamic Complexity-Based AI Model Routing

**Track ID:** `model_routing_20261210`

- [x] Task: Add routing configuration, classifier, and `RoutedLLMProvider`
  - [x] Write failing unit tests `tests/unit/test_model_router.py` covering easy → Ollama routing, complex → Gemini routing, automatic fallback on Ollama connection error, and static backward compatibility (Red).
  - [x] Update `src/rag_agent/config.py`, `.env.example`, `src/rag_agent/providers/router.py`, and `src/rag_agent/providers/factory.py` (Green + Refactor).
- [x] Task: Surface routing metadata in `/api/v1/chat` SSE, `RagApiClient`, and Streamlit UI
  - [x] Write/update tests in `tests/integration/test_api_routes.py` and `tests/unit/test_api_client.py` verifying `routing` metadata in SSE `metadata` event and client response (Red).
  - [x] Update `src/rag_agent/api/routes/chat.py`, `src/rag_agent/ui/api_client.py`, and `src/rag_agent/ui/streamlit_app.py` (Green + Refactor).
- [x] Task: Phase Verification & Checkpoint (Refer to workflow.md)
