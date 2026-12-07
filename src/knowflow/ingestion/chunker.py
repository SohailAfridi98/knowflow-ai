"""Structure-aware text chunker producing typed Chunk models."""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence

from pydantic import BaseModel, Field

from knowflow.database.models import DocumentStatus, normalize_roles
from knowflow.ingestion.parsers import ParsedDocument, normalize_whitespace

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


class Chunk(BaseModel):
    """A single indexed text chunk with source, RBAC, and version provenance metadata."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int = Field(ge=1)
    section_heading: str | None = None
    chunk_index: int = Field(ge=0)
    text: str
    workspace_id: str = "default"
    allowed_roles: list[str] = Field(default_factory=lambda: ["All"])
    version: str = "1.0"
    effective_date: str | None = None
    status: DocumentStatus = "active"


def estimate_token_count(text: str) -> int:
    """Fast, deterministic token count approximation without external tokenizers."""
    return len(_TOKEN_RE.findall(text))


def _make_chunk_id(doc_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"knowflow:chunk:{doc_id}:{chunk_index}"))


def _split_oversized_unit(unit: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a long paragraph along sentence boundaries or word windows with overlap."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(unit) if s.strip()]
    if len(sentences) > 1 and all(estimate_token_count(s) <= chunk_size for s in sentences):
        return _pack_units(sentences, chunk_size=chunk_size, chunk_overlap=chunk_overlap, sep=" ")

    words = unit.split()
    if not words:
        return []

    pieces: list[str] = []
    start = 0
    while start < len(words):
        end = start
        token_total = 0
        while end < len(words):
            next_tokens = estimate_token_count(words[end])
            if end > start and token_total + next_tokens > chunk_size:
                break
            token_total += next_tokens
            end += 1

        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break

        overlap_tokens = 0
        next_start = end
        while next_start > start + 1 and overlap_tokens < chunk_overlap:
            next_start -= 1
            overlap_tokens += estimate_token_count(words[next_start])
        start = next_start if next_start < end else end

    return pieces


def _tail_overlap_units(units: list[str], chunk_overlap: int) -> list[str]:
    """Select trailing units up to the configured token overlap budget."""
    if chunk_overlap <= 0 or not units:
        return []

    selected: list[str] = []
    tokens = 0
    for unit in reversed(units):
        unit_tokens = estimate_token_count(unit)
        if selected and tokens + unit_tokens > chunk_overlap:
            break
        selected.append(unit)
        tokens += unit_tokens
        if tokens >= chunk_overlap:
            break

    selected.reverse()
    return selected


def _pack_units(
    units: list[str],
    *,
    chunk_size: int,
    chunk_overlap: int,
    sep: str,
) -> list[str]:
    """Pack text units into token-bounded chunks with configurable overlap."""
    packed: list[str] = []
    current_units: list[str] = []
    current_tokens = 0

    for unit in units:
        unit_tokens = estimate_token_count(unit)
        if unit_tokens > chunk_size:
            if current_units:
                packed.append(sep.join(current_units).strip())
                current_units = []
                current_tokens = 0
            packed.extend(_split_oversized_unit(unit, chunk_size, chunk_overlap))
            continue

        if current_units and current_tokens + unit_tokens > chunk_size:
            packed.append(sep.join(current_units).strip())
            overlap_units = _tail_overlap_units(current_units, chunk_overlap)
            current_units = overlap_units
            current_tokens = sum(estimate_token_count(u) for u in current_units)

            if current_units and current_tokens + unit_tokens > chunk_size:
                current_units = []
                current_tokens = 0

        current_units.append(unit)
        current_tokens += unit_tokens

    if current_units:
        packed.append(sep.join(current_units).strip())

    return [p for p in packed if p]


class TextChunker:
    """Structure-aware chunker respecting section and paragraph boundaries."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(
        self,
        document: ParsedDocument,
        *,
        doc_id: str,
        workspace_id: str = "default",
        allowed_roles: Sequence[str] | str | None = None,
        version: str = "1.0",
        effective_date: str | None = None,
        status: DocumentStatus = "active",
    ) -> list[Chunk]:
        """Split a ParsedDocument into sequential, metadata-rich Chunk models."""
        roles = normalize_roles(allowed_roles)
        chunks: list[Chunk] = []
        chunk_index = 0

        for section in document.sections:
            cleaned = normalize_whitespace(section.text)
            if not cleaned:
                continue

            paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
            text_pieces = _pack_units(
                paragraphs,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                sep="\n\n",
            )

            for piece in text_pieces:
                chunks.append(
                    Chunk(
                        chunk_id=_make_chunk_id(doc_id, chunk_index),
                        doc_id=doc_id,
                        filename=document.filename,
                        page_number=section.page_number,
                        section_heading=section.section_heading,
                        chunk_index=chunk_index,
                        text=piece,
                        workspace_id=workspace_id,
                        allowed_roles=roles,
                        version=version,
                        effective_date=effective_date,
                        status=status,
                    )
                )
                chunk_index += 1

        return chunks
