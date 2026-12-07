"""End-to-end document ingestion pipeline synchronized with Qdrant and SQLite."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from knowflow.core.logging import get_logger
from knowflow.database.models import DocumentMetadata, DocumentStatus, normalize_roles
from knowflow.database.repository import DocumentRepository
from knowflow.ingestion.chunker import Chunk, TextChunker
from knowflow.ingestion.parsers import ParsedDocument, parse_document
from knowflow.retrieval.embedder import Embedder
from knowflow.retrieval.vector_store import VectorStore

logger = get_logger(__name__)


class IngestionResult(BaseModel):
    """Summary returned after ingesting a document into Qdrant and SQLite."""

    doc_id: str
    filename: str
    file_type: str
    workspace_id: str = "default"
    allowed_roles: list[str] = Field(default_factory=lambda: ["All"])
    version: str = "1.0"
    effective_date: str | None = None
    status: DocumentStatus = "active"
    chunk_count: int = Field(ge=0)
    page_count: int = Field(ge=0)


def generate_doc_id(filename: str, workspace_id: str = "default") -> str:
    """Derive a deterministic document ID scoped to filename (and non-default workspace)."""
    if workspace_id == "default":
        seed = f"knowflow:doc:{filename}"
    else:
        seed = f"knowflow:doc:{workspace_id}:{filename}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


class IngestionPipeline:
    """Orchestrates parsing, chunking, embedding, Qdrant upsert, and SQLite registry sync."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: VectorStore,
        chunker: TextChunker | None = None,
        repository: DocumentRepository | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.chunker = chunker or TextChunker()
        self.repository = repository

    def ingest_bytes(
        self,
        content: bytes,
        filename: str,
        *,
        doc_id: str | None = None,
        workspace_id: str = "default",
        allowed_roles: Sequence[str] | str | None = None,
        version: str = "1.0",
        effective_date: str | None = None,
        status: DocumentStatus = "active",
    ) -> IngestionResult:
        """Parse raw file bytes, chunk, embed, index in Qdrant, and record in SQLite."""
        roles = normalize_roles(allowed_roles)
        parsed: ParsedDocument = parse_document(content, filename)
        resolved_doc_id = doc_id or generate_doc_id(parsed.filename, workspace_id=workspace_id)
        chunks: list[Chunk] = self.chunker.chunk_document(
            parsed,
            doc_id=resolved_doc_id,
            workspace_id=workspace_id,
            allowed_roles=roles,
            version=version,
            effective_date=effective_date,
            status=status,
        )

        # Replace any previously indexed chunks for this document ID to keep re-ingestion clean.
        self.vector_store.delete_document(resolved_doc_id)

        if chunks:
            embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])
            self.vector_store.upsert_chunks(chunks, embeddings)

        if self.repository is not None:
            self.repository.upsert_document(
                doc_id=resolved_doc_id,
                filename=parsed.filename,
                file_type=parsed.file_type,
                workspace_id=workspace_id,
                allowed_roles=roles,
                version=version,
                effective_date=effective_date,
                status=status,
                chunk_count=len(chunks),
                page_count=parsed.page_count,
            )

        logger.info(
            "Ingested document",
            extra={
                "doc_id": resolved_doc_id,
                "doc_filename": parsed.filename,
                "file_type": parsed.file_type,
                "workspace_id": workspace_id,
                "status": status,
                "chunk_count": len(chunks),
                "page_count": parsed.page_count,
            },
        )
        return IngestionResult(
            doc_id=resolved_doc_id,
            filename=parsed.filename,
            file_type=parsed.file_type,
            workspace_id=workspace_id,
            allowed_roles=roles,
            version=version,
            effective_date=effective_date,
            status=status,
            chunk_count=len(chunks),
            page_count=parsed.page_count,
        )

    def ingest_file(
        self,
        path: Path,
        *,
        doc_id: str | None = None,
        workspace_id: str = "default",
        allowed_roles: Sequence[str] | str | None = None,
        version: str = "1.0",
        effective_date: str | None = None,
        status: DocumentStatus = "active",
    ) -> IngestionResult:
        """Read a file from disk and run the ingestion pipeline."""
        return self.ingest_bytes(
            path.read_bytes(),
            path.name,
            doc_id=doc_id,
            workspace_id=workspace_id,
            allowed_roles=allowed_roles,
            version=version,
            effective_date=effective_date,
            status=status,
        )

    def update_document_status(
        self,
        doc_id: str,
        status: DocumentStatus,
    ) -> DocumentMetadata | None:
        """Update document status in both SQLite and Qdrant chunk payloads."""
        updated_meta: DocumentMetadata | None = None
        if self.repository is not None:
            updated_meta = self.repository.update_status(doc_id, status)
            if updated_meta is None:
                return None

        self.vector_store.update_document_status(doc_id, status)
        return updated_meta

    def delete_document(self, doc_id: str) -> tuple[bool, int]:
        """Delete document cleanly from both SQLite and Qdrant."""
        deleted_chunks = self.vector_store.delete_document(doc_id)
        deleted_row = False
        if self.repository is not None:
            deleted_row = self.repository.delete_document(doc_id)
        return (deleted_row or deleted_chunks > 0), deleted_chunks
