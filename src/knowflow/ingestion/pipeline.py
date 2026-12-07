"""End-to-end document ingestion pipeline (parse -> normalize -> chunk -> embed -> upsert)."""

import uuid
from pathlib import Path

from pydantic import BaseModel, Field

from knowflow.core.logging import get_logger
from knowflow.ingestion.chunker import Chunk, TextChunker
from knowflow.ingestion.parsers import ParsedDocument, parse_document
from knowflow.retrieval.embedder import Embedder
from knowflow.retrieval.vector_store import VectorStore

logger = get_logger(__name__)


class IngestionResult(BaseModel):
    """Summary returned after ingesting a document into the vector store."""

    doc_id: str
    filename: str
    file_type: str
    chunk_count: int = Field(ge=0)
    page_count: int = Field(ge=0)


def generate_doc_id(filename: str) -> str:
    """Derive a deterministic document ID from the source filename."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"knowflow:doc:{filename}"))


class IngestionPipeline:
    """Orchestrates parsing, chunking, embedding, and upserting documents."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: VectorStore,
        chunker: TextChunker | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.chunker = chunker or TextChunker()

    def ingest_bytes(
        self,
        content: bytes,
        filename: str,
        *,
        doc_id: str | None = None,
    ) -> IngestionResult:
        """Parse raw file bytes, chunk, embed, and index into the vector store."""
        parsed: ParsedDocument = parse_document(content, filename)
        resolved_doc_id = doc_id or generate_doc_id(parsed.filename)
        chunks: list[Chunk] = self.chunker.chunk_document(parsed, doc_id=resolved_doc_id)

        # Replace any previously indexed chunks for this document ID to keep re-ingestion clean.
        self.vector_store.delete_document(resolved_doc_id)

        if chunks:
            embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])
            self.vector_store.upsert_chunks(chunks, embeddings)

        logger.info(
            "Ingested document",
            extra={
                "doc_id": resolved_doc_id,
                "doc_filename": parsed.filename,
                "file_type": parsed.file_type,
                "chunk_count": len(chunks),
                "page_count": parsed.page_count,
            },
        )
        return IngestionResult(
            doc_id=resolved_doc_id,
            filename=parsed.filename,
            file_type=parsed.file_type,
            chunk_count=len(chunks),
            page_count=parsed.page_count,
        )

    def ingest_file(self, path: Path, *, doc_id: str | None = None) -> IngestionResult:
        """Read a file from disk and run the ingestion pipeline."""
        return self.ingest_bytes(path.read_bytes(), path.name, doc_id=doc_id)
