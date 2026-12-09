# Product Guidelines

## Architectural & Engineering Voice
- **Evidence Over Assumptions:** Every behavior claim, schema change, and performance fix must be backed by executable tests, deterministic validators, or direct command output (aligned with Gravitas engineering standards).
- **Explicit Failure Modes:** Fail fast on misconfiguration (e.g., missing signing key in production, mismatched collection dimensions, missing Docker Qdrant endpoint) with actionable operator messages rather than silent fallbacks.

## UX & Grounding Principles
- **Citation Honesty:** Never fabricate a citation or answer from unsupported model priors when retrieved evidence falls below the calibrated relevance threshold. Return a clear, structured abstention when evidence is insufficient.
- **Transparent Ingestion State:** Surface explicit ingestion status (`queued`, `processing`, `ready`, `failed`), chunk counts, and document actions (upload, filter, reindex, delete) instead of misleading fire-and-forget confirmations.
- **Non-Blocking Interactions:** Stream interactive chat tokens over SSE while keeping heavy document parsing and embedding isolated in durable background workflows.

## Code & Documentation Standards
- Follow PEP 8 / Google Python Style Guide conventions (`conductor/code_styleguides/python.md` and `general.md`), strict type annotations (`pyright`), and `ruff` formatting/linting.
- Keep all modules import-safe with zero network calls, model downloads, or client instantiations at module import time.
- Document non-obvious invariants (e.g., Qdrant `Prefetch` filter placement, RRF vs. reranker score calibration, Inngest step payload size bounds) inline where future maintainers could break them.
