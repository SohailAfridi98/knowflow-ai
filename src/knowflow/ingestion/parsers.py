"""Document parsing for PDF, DOCX, and TXT files with page and heading extraction."""

import io
import re
from pathlib import Path

from pydantic import BaseModel, Field

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt"})

_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:(?:section|article|chapter)\s+\d+(?:\.\d+)*[:.\-\s]+|\d+(?:\.\d+){0,2}[.)]\s+)[A-Z].{1,100}$",
    re.IGNORECASE,
)


class UnsupportedFileTypeError(ValueError):
    """Raised when attempting to parse a file with an unsupported extension."""


class ParsedSection(BaseModel):
    """A logical text section extracted from a document page."""

    page_number: int = Field(ge=1)
    section_heading: str | None = None
    text: str


class ParsedDocument(BaseModel):
    """Structured output of parsing a source document."""

    filename: str
    file_type: str
    sections: list[ParsedSection]

    @property
    def page_count(self) -> int:
        if not self.sections:
            return 0
        return max(section.page_number for section in self.sections)


def normalize_whitespace(text: str) -> str:
    """Normalize line breaks and redundant whitespace while preserving paragraphs."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _detect_text_heading(line: str) -> str | None:
    """Heuristically identify a section heading in plain text or PDF lines."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return None

    md_match = _MARKDOWN_HEADING_RE.match(stripped)
    if md_match:
        return md_match.group(2).strip()

    if _NUMBERED_HEADING_RE.match(stripped) and not stripped.endswith("."):
        return stripped

    alpha_chars = [ch for ch in stripped if ch.isalpha()]
    if (
        len(alpha_chars) >= 3
        and len(stripped) <= 80
        and stripped == stripped.upper()
        and not stripped.endswith(".")
    ):
        return stripped

    return None


def _build_sections_from_lines(
    lines: list[str],
    *,
    page_number: int,
    initial_heading: str | None = None,
) -> tuple[list[ParsedSection], str | None]:
    """Group lines on a page into sections keyed by detected headings."""
    sections: list[ParsedSection] = []
    current_heading = initial_heading
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        body = normalize_whitespace("\n".join(buffer))
        if body:
            sections.append(
                ParsedSection(
                    page_number=page_number,
                    section_heading=current_heading,
                    text=body,
                )
            )
        buffer = []

    for raw_line in lines:
        heading = _detect_text_heading(raw_line)
        if heading is not None:
            flush()
            current_heading = heading
            buffer.append(heading)
        else:
            buffer.append(raw_line)

    flush()
    return sections, current_heading


def parse_txt(content: bytes, filename: str) -> ParsedDocument:
    """Parse a UTF-8 plain text document, respecting form-feed page breaks and headings."""
    text = content.decode("utf-8-sig", errors="replace")
    raw_pages = text.split("\f")
    all_sections: list[ParsedSection] = []
    carry_heading: str | None = None

    for page_idx, raw_page in enumerate(raw_pages, start=1):
        page_sections, carry_heading = _build_sections_from_lines(
            raw_page.splitlines(),
            page_number=page_idx,
            initial_heading=carry_heading,
        )
        all_sections.extend(page_sections)

    return ParsedDocument(filename=filename, file_type="txt", sections=all_sections)


def parse_docx(content: bytes, filename: str) -> ParsedDocument:
    """Parse a DOCX document using python-docx, capturing headings and page breaks."""
    from docx import Document
    from docx.oxml.ns import qn

    document = Document(io.BytesIO(content))
    sections: list[ParsedSection] = []
    current_page = 1
    current_heading: str | None = None
    buffer: list[str] = []

    def flush(page_num: int) -> None:
        nonlocal buffer
        body = normalize_whitespace("\n".join(buffer))
        if body:
            sections.append(
                ParsedSection(
                    page_number=page_num,
                    section_heading=current_heading,
                    text=body,
                )
            )
        buffer = []

    for paragraph in document.paragraphs:
        has_page_break = any(
            elem.tag == qn("w:br") and elem.get(qn("w:type")) == "page"
            for elem in paragraph._element.iter()
        ) or any(
            elem.tag == qn("w:lastRenderedPageBreak") for elem in paragraph._element.iter()
        )

        if has_page_break:
            flush(current_page)
            current_page += 1

        text = paragraph.text.strip()
        if not text:
            continue

        style_name = (paragraph.style.name or "").lower() if paragraph.style else ""
        if style_name.startswith("heading") or style_name == "title":
            flush(current_page)
            current_heading = text
            buffer.append(text)
        else:
            detected = _detect_text_heading(text)
            if detected is not None:
                flush(current_page)
                current_heading = detected
                buffer.append(detected)
            else:
                buffer.append(text)

    for table in document.tables:
        table_lines: list[str] = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                table_lines.append(" | ".join(cells))
        if table_lines:
            buffer.append("\n".join(table_lines))

    flush(current_page)
    return ParsedDocument(filename=filename, file_type="docx", sections=sections)


def _parse_pdf_page_lines(
    lines_with_meta: list[tuple[str, float, bool]],
    *,
    page_number: int,
    median_size: float,
    initial_heading: str | None,
) -> tuple[list[ParsedSection], str | None]:
    """Group extracted PDF lines on a single page into sections."""
    page_sections: list[ParsedSection] = []
    current_heading = initial_heading
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        body = normalize_whitespace("\n".join(buffer))
        if body:
            page_sections.append(
                ParsedSection(
                    page_number=page_number,
                    section_heading=current_heading,
                    text=body,
                )
            )
        buffer = []

    for line_text, max_size, is_bold in lines_with_meta:
        is_visual_heading = (
            len(line_text) <= 100
            and not line_text.endswith(".")
            and (max_size >= median_size * 1.2 or (is_bold and max_size > median_size))
        )
        detected_heading = _detect_text_heading(line_text)
        if is_visual_heading or detected_heading is not None:
            flush()
            current_heading = detected_heading or line_text
            buffer.append(current_heading)
        else:
            buffer.append(line_text)

    flush()
    return page_sections, current_heading


def parse_pdf(content: bytes, filename: str) -> ParsedDocument:
    """Parse a PDF document using PyMuPDF, preserving page numbers and headings."""
    import pymupdf

    sections: list[ParsedSection] = []
    carry_heading: str | None = None

    with pymupdf.open(stream=content, filetype="pdf") as pdf_doc:
        for page_index, page in enumerate(pdf_doc, start=1):
            page_dict = page.get_text("dict")
            span_sizes: list[float] = []
            lines_with_meta: list[tuple[str, float, bool]] = []

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    if not spans:
                        continue
                    line_text = "".join(span.get("text", "") for span in spans).strip()
                    if not line_text:
                        continue
                    max_size = max(float(span.get("size", 0.0)) for span in spans)
                    is_bold = any(bool(span.get("flags", 0) & 16) for span in spans)
                    span_sizes.append(max_size)
                    lines_with_meta.append((line_text, max_size, is_bold))

            if not lines_with_meta:
                continue

            sorted_sizes = sorted(span_sizes)
            median_size = sorted_sizes[(len(sorted_sizes) - 1) // 2]
            page_sections, carry_heading = _parse_pdf_page_lines(
                lines_with_meta,
                page_number=page_index,
                median_size=median_size,
                initial_heading=carry_heading,
            )
            sections.extend(page_sections)

    return ParsedDocument(filename=filename, file_type="pdf", sections=sections)


def parse_document(content: bytes, filename: str) -> ParsedDocument:
    """Dispatch document parsing by file extension."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext or '<none>'}' for '{filename}'. "
            f"Supported extensions: {supported}."
        )

    if ext == ".pdf":
        return parse_pdf(content, filename)
    if ext == ".docx":
        return parse_docx(content, filename)
    return parse_txt(content, filename)


def parse_file(path: Path) -> ParsedDocument:
    """Read a file from disk and parse it into structured sections."""
    return parse_document(path.read_bytes(), path.name)
