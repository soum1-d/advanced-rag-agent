"""Parsers for DOCX, Markdown, TXT, and CSV documents."""

from pathlib import Path
from typing import Any

from docx import Document


def extract_docx_pages(file_path: Path) -> list[dict[str, Any]]:
    """Extract paragraphs from a DOCX file."""
    doc = Document(str(file_path))
    text = "\n\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
    return [{"page_number": 1, "text": text}] if text else []


def extract_text_pages(file_path: Path) -> list[dict[str, Any]]:
    """Extract text from UTF-8 .md, .txt, or .csv files."""
    text = file_path.read_text(encoding="utf-8").strip()
    return [{"page_number": 1, "text": text}] if text else []
