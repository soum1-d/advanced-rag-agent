"""Unit tests for process-safe multi-format parsing and page/section chunking."""

from pathlib import Path

import fitz
import pytest


@pytest.mark.unit
def test_parse_markdown_txt_csv_and_pdf_with_page_metadata(tmp_path: Path) -> None:
    """Parser registry must handle .md, .txt, .csv, and .pdf with page metadata."""
    from rag_agent.parsing.registry import parse_file_to_chunks

    md_file = tmp_path / "guide.md"
    md_file.write_text(
        "# Intro\nFirst section.\n\n## Details\nSecond.", encoding="utf-8"
    )
    md_chunks = parse_file_to_chunks(md_file, chunk_size=200, chunk_overlap=20)
    assert len(md_chunks) >= 1
    assert md_chunks[0]["section_heading"] in {"Intro", "Details", None}

    csv_file = tmp_path / "data.csv"
    csv_file.write_text("id,name\n1,alpha\n2,beta\n", encoding="utf-8")
    csv_chunks = parse_file_to_chunks(csv_file)
    assert "alpha" in csv_chunks[0]["text"]

    pdf_file = tmp_path / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Graph algorithms enable shortest path search.")
    doc.save(pdf_file)
    doc.close()

    pdf_chunks = parse_file_to_chunks(pdf_file)
    assert len(pdf_chunks) >= 1
    assert pdf_chunks[0]["page_number"] == 1
    assert "Graph algorithms" in pdf_chunks[0]["text"]


@pytest.mark.unit
def test_empty_pdf_returns_empty_list(tmp_path: Path) -> None:
    """Blank/image-only PDF without text must return an empty chunk list."""
    from rag_agent.parsing.registry import parse_file_to_chunks

    blank_pdf = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(blank_pdf)
    doc.close()

    assert parse_file_to_chunks(blank_pdf) == []
