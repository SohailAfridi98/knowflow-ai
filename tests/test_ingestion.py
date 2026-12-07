"""Offline tests for document parsing, structure-aware chunking, and ingestion pipeline."""

import io

import pymupdf
import pytest
from docx import Document

from knowflow.ingestion.chunker import TextChunker, estimate_token_count
from knowflow.ingestion.parsers import (
    UnsupportedFileTypeError,
    normalize_whitespace,
    parse_document,
    parse_docx,
    parse_pdf,
    parse_txt,
)
from knowflow.ingestion.pipeline import IngestionPipeline
from knowflow.retrieval.vector_store import QdrantVectorStore
from tests.conftest import DeterministicFakeEmbedder


def _make_sample_pdf_bytes() -> bytes:
    pdf = pymupdf.open()
    page1 = pdf.new_page()
    page1.insert_text((72, 72), "Annual Leave Policy", fontsize=18)
    page1.insert_text(
        (72, 110),
        "Employees receive 24 days of annual vacation leave starting January 2026.",
        fontsize=11,
    )
    page2 = pdf.new_page()
    page2.insert_text((72, 72), "Carryover Rules", fontsize=18)
    page2.insert_text(
        (72, 110),
        "Up to 8 unused days may carry over until June 30 of the following year.",
        fontsize=11,
    )
    data = pdf.tobytes()
    pdf.close()
    return data


def _make_sample_docx_bytes() -> bytes:
    doc = Document()
    doc.add_heading("Expense Guidelines", level=1)
    doc.add_paragraph("Domestic meals are capped at $75 per day during business travel.")
    doc.add_page_break()
    doc.add_heading("Approval Thresholds", level=1)
    doc.add_paragraph("Managers approve expense reports up to $1,000.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_normalize_whitespace_collapses_spaces_and_extra_newlines() -> None:
    raw = "  Line one\t\twith   tabs.\r\n\r\n\r\n\r\nLine two.  "
    assert normalize_whitespace(raw) == "Line one with tabs.\n\nLine two."


def test_parse_txt_extracts_pages_and_headings() -> None:
    text = (
        b"# Handbook Title\n\n"
        b"## 1. Vacation\n"
        b"Employees get 20 days annual leave.\n"
        b"\f"
        b"## 2. Remote Work\n"
        b"Up to 2 days remote per week.\n"
    )

    parsed = parse_txt(text, "handbook.txt")

    assert parsed.filename == "handbook.txt"
    assert parsed.file_type == "txt"
    assert parsed.page_count == 2
    headings = [section.section_heading for section in parsed.sections]
    assert "1. Vacation" in headings
    assert "2. Remote Work" in headings
    assert any(s.page_number == 2 and "2 days remote" in s.text for s in parsed.sections)


def test_parse_pdf_extracts_pages_and_visual_headings() -> None:
    pdf_bytes = _make_sample_pdf_bytes()
    parsed = parse_pdf(pdf_bytes, "leave_policy.pdf")

    assert parsed.file_type == "pdf"
    assert parsed.page_count == 2
    assert any(
        s.page_number == 1
        and s.section_heading == "Annual Leave Policy"
        and "24 days" in s.text
        for s in parsed.sections
    )
    assert any(
        s.page_number == 2
        and s.section_heading == "Carryover Rules"
        and "June 30" in s.text
        for s in parsed.sections
    )


def test_parse_docx_extracts_headings_and_page_breaks() -> None:
    docx_bytes = _make_sample_docx_bytes()
    parsed = parse_docx(docx_bytes, "expenses.docx")

    assert parsed.file_type == "docx"
    assert parsed.page_count == 2
    assert any(
        s.page_number == 1
        and s.section_heading == "Expense Guidelines"
        and "$75" in s.text
        for s in parsed.sections
    )
    assert any(
        s.page_number == 2
        and s.section_heading == "Approval Thresholds"
        and "$1,000" in s.text
        for s in parsed.sections
    )


def test_parse_document_rejects_unsupported_extension() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        parse_document(b"col1,col2\n1,2", "data.csv")


def test_chunker_respects_size_overlap_and_metadata() -> None:
    long_section = "## 1. Policy Overview\n" + "\n\n".join(
        f"Paragraph {i}: Employees must follow Northstar compliance rule number {i} carefully."
        for i in range(1, 25)
    )
    parsed = parse_txt(long_section.encode(), "compliance.txt")
    chunker = TextChunker(chunk_size=60, chunk_overlap=15)

    chunks = chunker.chunk_document(parsed, doc_id="doc-compliance")

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert chunk.doc_id == "doc-compliance"
        assert chunk.filename == "compliance.txt"
        assert chunk.page_number == 1
        assert chunk.section_heading == "1. Policy Overview"
        assert chunk.chunk_index == idx
        assert estimate_token_count(chunk.text) <= 65

    # Consecutive chunks should share overlapping content.
    assert any(
        line in chunks[1].text
        for line in chunks[0].text.split("\n\n")[-2:]
    )


def test_ingestion_pipeline_end_to_end_and_reingest_idempotent(
    fake_embedder: DeterministicFakeEmbedder,
    memory_vector_store: QdrantVectorStore,
) -> None:
    pipeline = IngestionPipeline(
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        chunker=TextChunker(chunk_size=100, chunk_overlap=20),
    )

    content_v1 = b"## 1. Leave\nEmployees receive 20 days annual vacation leave."
    result1 = pipeline.ingest_bytes(content_v1, "leave.txt")
    assert result1.chunk_count == 1
    assert result1.page_count == 1

    # Re-ingesting the same filename replaces previous chunks cleanly.
    content_v2 = b"## 1. Leave\nEmployees receive 24 days annual vacation leave in 2026."
    result2 = pipeline.ingest_bytes(content_v2, "leave.txt")
    assert result2.doc_id == result1.doc_id
    assert result2.chunk_count == 1

    docs = memory_vector_store.list_documents()
    assert len(docs) == 1
    assert docs[0].chunk_count == 1

    query_vec = fake_embedder.embed_query("24 days annual vacation leave 2026")
    hits = memory_vector_store.search(query_vec, top_k=5)
    assert len(hits) == 1
    assert "24 days" in hits[0].text
