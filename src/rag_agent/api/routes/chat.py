"""SSE streaming chat endpoint with query condensation and citation checks."""

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from rag_agent.chat.citations import verify_citations
from rag_agent.chat.condenser import condense_query
from rag_agent.chat.prompting import build_grounded_messages
from rag_agent.providers.router import RoutedLLMProvider, classify_query_complexity
from rag_agent.schemas import ChatRequest

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


def _sse_event(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("")
async def chat_stream(request: Request, body: ChatRequest) -> StreamingResponse:
    """Condense query, retrieve hybrid chunks, stream tokens, and verify citations."""
    retriever = request.app.state.retriever
    llm = request.app.state.llm_provider

    async def _generate() -> AsyncIterator[str]:
        standalone = await condense_query(body.question, body.history, llm)
        chunks = await retriever.retrieve(
            standalone, top_k=body.top_k, doc_ids=body.doc_ids
        )
        decision = classify_query_complexity(
            question=standalone,
            history=body.history,
            chunks=chunks,
            doc_ids=body.doc_ids,
        )
        target = (
            llm.provider_for_tier(decision.tier)
            if isinstance(llm, RoutedLLMProvider)
            else llm
        )
        routing_info = {
            "tier": decision.tier,
            "reason": decision.reason,
            "provider": str(getattr(target, "provider_name", "unknown")),
            "model": str(getattr(target, "model", "unknown")),
        }
        yield _sse_event(
            "metadata",
            {
                "standalone_query": standalone,
                "routing": routing_info,
                "chunks": [c.model_dump() for c in chunks],
            },
        )

        if not chunks:
            abstention = (
                "I could not find sufficiently relevant evidence in the "
                "indexed documents to answer that question."
            )
            yield _sse_event("delta", {"text": abstention})
            yield _sse_event("citations", {"citations": [], "abstained": True})
            yield _sse_event("done", {"abstained": True})
            return

        messages = build_grounded_messages(standalone, chunks)
        full_parts: list[str] = []
        stream_iter = (
            llm.stream(messages, tier=decision.tier)
            if isinstance(llm, RoutedLLMProvider)
            else llm.stream(messages)
        )
        try:
            async for delta in stream_iter:
                full_parts.append(delta)
                yield _sse_event("delta", {"text": delta})
        except Exception as exc:
            yield _sse_event("error", {"detail": str(exc)})
            yield _sse_event("done", {"abstained": False, "error": True})
            return

        full_answer = "".join(full_parts)
        cleaned, verified = verify_citations(full_answer, chunks)
        yield _sse_event(
            "citations",
            {
                "answer": cleaned,
                "citations": [c.model_dump() for c in verified],
                "abstained": False,
            },
        )
        yield _sse_event("done", {"abstained": False})

    return StreamingResponse(_generate(), media_type="text/event-stream")
