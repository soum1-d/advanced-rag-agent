# Track Specification: Dynamic Complexity-Based AI Model Routing

## Overview
Add dynamic per-query LLM routing so simple/easy queries execute locally on **Ollama** (zero API cost, low latency) while complex, multi-hop, or multi-document queries route to **Gemini**, with automatic fallback if local Ollama is unreachable.

## Requirements
- **FR-1 Configuration:** Support `ai_provider="router"` (or `enable_model_routing=True`) with configurable `easy_provider`/`easy_model` (default `ollama`/`llama3.2`) and `complex_provider`/`complex_model` (default `gemini`/`gemini-2.5-flash`).
- **FR-2 Deterministic Complexity Classifier:** Classify queries into `"easy"` or `"complex"` based on analytical/comparative signals, word count/multi-part questions, conversation history depth, multi-document scope, retrieved context length, and borderline reranker confidence.
- **FR-3 Easy → Ollama, Complex → Gemini + Fallback:** Route `condense_query` and simple lookups to `easy_provider`; route complex queries to `complex_provider`; automatically fall back from `easy_provider` to `complex_provider` on connection/timeout errors when configured.
- **FR-4 SSE & UI Telemetry:** Include `routed_tier`, `routed_provider`, `routed_model`, and `route_reason` in `/api/v1/chat` SSE `metadata`, `RagApiClient.chat()`, and Streamlit chat UI badges.
