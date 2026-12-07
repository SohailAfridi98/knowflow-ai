"""Qdrant vector store supporting local persistence and in-memory test mode."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from knowflow.core.logging import get_logger

if TYPE_CHECKING:
    from knowflow.ingestion.chunker import Chunk

logger = get_logger(__name__)

DEFAULT_COLLECTION_NAME = "knowflow_chunks"


class RetrievedChunk(BaseModel):
    """A retrieved chunk paired with its similarity score."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int = Field(ge=1)
    section_heading: str | None = None
    chunk_index: int = Field(ge=0)
    text: str
    score: float


class DocumentSummary(BaseModel):
    """High-level summary of an indexed document."""

    doc_id: str
    filename: str
    chunk_count: int = Field(ge=0)
    page_count: int = Field(ge=0)


@runtime_checkable
class VectorStore(Protocol):
    """Interface for vector storage backends."""

    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        ...

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        ...

    def list_documents(self) -> list[DocumentSummary]:
        ...

    def delete_document(self, doc_id: str) -> int:
        ...


class QdrantVectorStore:
    """Qdrant-backed vector store supporting local disk paths and ':memory:' mode."""

    def __init__(
        self,
        location: str = "./storage/qdrant",
        *,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        vector_size: int = 384,
    ) -> None:
        self.location = location
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._client: QdrantClient | None = None
        self._collection_ready = False

    def _get_client(self) -> QdrantClient:
        if self._client is None:
            if self.location == ":memory:":
                self._client = QdrantClient(location=":memory:")
            else:
                path = Path(self.location)
                path.mkdir(parents=True, exist_ok=True)
                self._client = QdrantClient(path=str(path))
        return self._client

    def _ensure_collection(self) -> QdrantClient:
        client = self._get_client()
        if not self._collection_ready:
            if not client.collection_exists(self.collection_name):
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=qmodels.VectorParams(
                        size=self.vector_size,
                        distance=qmodels.Distance.COSINE,
                    ),
                )
            self._collection_ready = True
        return client

    def upsert_chunks(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatched chunks ({len(chunks)}) and embeddings ({len(embeddings)}) counts"
            )
        if not chunks:
            return 0

        client = self._ensure_collection()
        points = [
            qmodels.PointStruct(
                id=chunk.chunk_id,
                vector=list(vector),
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "filename": chunk.filename,
                    "page_number": chunk.page_number,
                    "section_heading": chunk.section_heading,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, embeddings, strict=True)
        ]

        client.upsert(collection_name=self.collection_name, points=points, wait=True)
        logger.info(
            "Upserted chunks to Qdrant",
            extra={"collection": self.collection_name, "chunk_count": len(points)},
        )
        return len(points)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        client = self._ensure_collection()
        response = client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", point.id)),
                    doc_id=str(payload["doc_id"]),
                    filename=str(payload["filename"]),
                    page_number=int(payload["page_number"]),
                    section_heading=payload.get("section_heading"),
                    chunk_index=int(payload["chunk_index"]),
                    text=str(payload["text"]),
                    score=float(point.score),
                )
            )
        return results

    def list_documents(self) -> list[DocumentSummary]:
        client = self._ensure_collection()
        aggregates: dict[str, dict[str, object]] = {}
        offset: object = None

        while True:
            records, next_offset = client.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = record.payload or {}
                doc_id = str(payload.get("doc_id", ""))
                filename = str(payload.get("filename", ""))
                page_number = int(payload.get("page_number", 1))
                if not doc_id:
                    continue
                entry = aggregates.get(doc_id)
                if entry is None:
                    aggregates[doc_id] = {
                        "filename": filename,
                        "chunk_count": 1,
                        "page_count": page_number,
                    }
                else:
                    entry["chunk_count"] = int(entry["chunk_count"]) + 1
                    entry["page_count"] = max(int(entry["page_count"]), page_number)

            if next_offset is None:
                break
            offset = next_offset

        summaries = [
            DocumentSummary(
                doc_id=doc_id,
                filename=str(info["filename"]),
                chunk_count=int(info["chunk_count"]),
                page_count=int(info["page_count"]),
            )
            for doc_id, info in aggregates.items()
        ]
        summaries.sort(key=lambda doc: (doc.filename.lower(), doc.doc_id))
        return summaries

    def delete_document(self, doc_id: str) -> int:
        client = self._ensure_collection()
        doc_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="doc_id",
                    match=qmodels.MatchValue(value=doc_id),
                )
            ]
        )
        count_result = client.count(
            collection_name=self.collection_name,
            count_filter=doc_filter,
            exact=True,
        )
        deleted_count = int(count_result.count)
        if deleted_count > 0:
            client.delete(
                collection_name=self.collection_name,
                points_selector=qmodels.FilterSelector(filter=doc_filter),
                wait=True,
            )
            logger.info(
                "Deleted document from Qdrant",
                extra={"doc_id": doc_id, "deleted_chunks": deleted_count},
            )
        return deleted_count

    def close(self) -> None:
        """Close the underlying Qdrant client if open."""
        if self._client is not None:
            self._client.close()
            self._client = None
            self._collection_ready = False
