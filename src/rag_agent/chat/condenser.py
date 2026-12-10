"""Multi-turn conversational query condenser."""

from rag_agent.providers.base import LLMProvider
from rag_agent.schemas import ChatMessage


async def condense_query(
    question: str,
    history: list[ChatMessage],
    llm: LLMProvider,
) -> str:
    """Rewrite a follow-up question into a standalone search query."""
    if not history:
        return question

    recent = "\n".join(f"{m.role}: {m.content}" for m in history[-6:])
    messages = [
        {
            "role": "system",
            "content": (
                "Rewrite the follow-up question into a concise, standalone "
                "search query using the conversation history. Output only the query."
            ),
        },
        {
            "role": "user",
            "content": f"History:\n{recent}\n\nFollow-up: {question}",
        },
    ]
    try:
        rewritten = await llm.complete(messages, temperature=0.0, max_tokens=128)
        return rewritten or question
    except Exception:
        return question
