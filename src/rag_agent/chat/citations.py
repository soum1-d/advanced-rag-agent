"""Citation verification against retrieved chunks."""

import re
from collections.abc import Sequence

from rag_agent.schemas import RetrievedChunk

CITATION_RE = re.compile(r"\[Source:\s*([^,\]]+?)(?:,\s*p\.(\d+))?\]")


def verify_citations(
    answer: str,
    retrieved_chunks: Sequence[RetrievedChunk],
) -> tuple[str, list[RetrievedChunk]]:
    """Strip fabricated citations and return matched RetrievedChunk objects."""
    matched: list[RetrievedChunk] = []
    seen_ids: set[str] = set()

    def _replace(match: re.Match[str]) -> str:
        src = match.group(1).strip()
        page_str = match.group(2)
        page_num = int(page_str) if page_str else None
        for chunk in retrieved_chunks:
            if chunk.source == src and (
                page_num is None or chunk.page_number == page_num
            ):
                if chunk.chunk_id not in seen_ids:
                    seen_ids.add(chunk.chunk_id)
                    matched.append(chunk)
                return match.group(0)
        return ""

    cleaned = CITATION_RE.sub(_replace, answer)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned, matched
