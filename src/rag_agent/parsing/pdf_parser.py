"""Process-safe PDF parser using PyMuPDF (fitz)."""

from pathlib import Path
from typing import Any

import pymupdf


def extract_pdf_pages(file_path: Path) -> list[dict[str, Any]]:
    """Extract text per page from a PDF file."""
    pages: list[dict[str, Any]] = []
    with pymupdf.open(file_path) as doc:
        for idx in range(len(doc)):
            page = doc[idx]
            text = str(page.get_text("text") or "").strip()
            if text:
                pages.append({"page_number": idx + 1, "text": text})
    return pages
