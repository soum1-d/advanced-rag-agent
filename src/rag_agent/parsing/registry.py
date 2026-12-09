"""Multi-format parser registry with ProcessPoolExecutor isolation for PDFs."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from rag_agent.parsing.chunker import chunk_pages
from rag_agent.parsing.office_text_parsers import (
    extract_docx_pages,
    extract_text_pages,
)
from rag_agent.parsing.pdf_parser import extract_pdf_pages


def parse_file_to_chunks(
    file_path: Path,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict[str, Any]]:
    """Parse .pdf, .docx, .md, .txt, or .csv into metadata-rich chunks."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        pages = extract_pdf_pages(file_path)
    elif ext == ".docx":
        pages = extract_docx_pages(file_path)
    elif ext in {".md", ".txt", ".csv"}:
        pages = extract_text_pages(file_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    return chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def parse_file_in_process(
    file_path: Path,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict[str, Any]]:
    """Run PDF parsing in an isolated process (PyMuPDF is not thread-safe)."""
    if file_path.suffix.lower() == ".pdf":
        with ProcessPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                parse_file_to_chunks,
                file_path,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            return future.result()
    return parse_file_to_chunks(
        file_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
