"""Section- and page-aware text chunker."""

import re
from typing import Any

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def chunk_pages(
    pages: list[dict[str, Any]],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict[str, Any]]:
    """Split extracted pages/sections into overlapping chunks with metadata."""
    chunks: list[dict[str, Any]] = []
    step = max(chunk_size - chunk_overlap, 1)

    for page in pages:
        text = str(page.get("text", "")).strip()
        if not text:
            continue
        page_num = page.get("page_number")
        heading_match = HEADING_RE.search(text)
        section_heading = (
            heading_match.group(2).strip()
            if heading_match
            else page.get("section_heading")
        )

        start = 0
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if piece:
                chunks.append(
                    {
                        "text": piece,
                        "page_number": page_num,
                        "page_span": str(page_num) if page_num is not None else None,
                        "section_heading": section_heading,
                    }
                )
            if start + chunk_size >= len(text):
                break
            start += step

    return chunks
