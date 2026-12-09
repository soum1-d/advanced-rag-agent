# Product Definition

## Overview
**Production-Ready Advanced RAG AI Agent** is an end-to-end, observable Retrieval-Augmented Generation platform inspired by Tech With Tim's Python + FastAPI + Inngest + Qdrant + Streamlit architecture (`https://youtu.be/AUQJ9eeP-Ls`) and hardened with modern hybrid retrieval, multi-format parsing, citation integrity, multi-provider AI abstraction, and automated TDD verification.

## Problem Statement
Baseline tutorial RAG demos work on single small PDFs but fail under real-world workloads:
- Unvalidated uploads and rerun loops trigger runaway API spend and path-traversal risks.
- Basic dense-only vector search misses exact identifiers, loses page metadata, leaves orphaned chunks on re-upload, and breaks on `qdrant-client >= 1.16` (`search()` removal).
- Unbatched embeddings, blocking sync I/O inside async Inngest handlers, and raw chunk payloads inside step state cause timeouts and payload-limit failures.
- Users lack multi-turn conversational context, verifiable page citations, abstention guardrails, and document lifecycle management.

## Target Users & Use Cases
- **Engineers & Builders:** Seeking a production-hardened RAG reference with durable Inngest workflows, structured observability, and clean modular boundaries.
- **Knowledge Workers & Analysts:** Uploading PDFs, DOCX, Markdown, TXT, and CSV documents to ask multi-turn questions with grounded `[Source: filename, p.X]` citations and document filtering.

## Core Goals
1. **Production Reliability & Security:** Sanitized uploads, path-containment guards, content-hashed idempotency, generation-atomic vector swaps, and non-blocking async orchestration.
2. **High-Precision Hybrid Retrieval:** Layout-aware multi-format parsing, dense + sparse (BM25/SPLADE) Qdrant RRF fusion, and cross-encoder reranking with calibrated abstention.
3. **Grounded Multi-Turn Experience:** Conversational query condensation, verified inline citations, indirect prompt-injection framing, SSE streaming chat, and document management UI.
4. **Provider Flexibility & Testability:** Pluggable `OpenAI`, `Gemini`, and `Ollama` adapters, zero import-time side effects, `>=80%` test coverage, and Docker Compose orchestration.
