"""Version 1 REST endpoints for document governance, ingestion, and grounded Q&A."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field

from knowflow.agents.graph import AgenticOrchestrator
from knowflow.agents.state import AgenticQueryResponse
from knowflow.database.models import DocumentMetadata, DocumentStatus
from knowflow.database.repository import DocumentRepository
from knowflow.ingestion.parsers import SUPPORTED_EXTENSIONS, UnsupportedFileTypeError
from knowflow.ingestion.pipeline import IngestionPipeline, IngestionResult
from knowflow.llm.gemini_client import LLMConfigurationError
from knowflow.llm.qa_service import QAService, QueryResponse
from knowflow.retrieval.hybrid_retriever import RetrievalMode
from knowflow.retrieval.vector_store import RetrievalFilter

router = APIRouter(prefix="/api/v1", tags=["v1"])


class DocumentListResponse(BaseModel):
    """Response payload for listing indexed documents with SQLite governance metadata."""

    documents: list[DocumentMetadata]
    total: int = Field(ge=0)


class DocumentStatusUpdateRequest(BaseModel):
    """Request payload for updating a document's lifecycle status."""

    status: DocumentStatus


class DeleteDocumentResponse(BaseModel):
    """Response payload confirming document removal from SQLite and Qdrant."""

    doc_id: str
    deleted: bool
    deleted_chunks: int = Field(ge=0)


class QueryRequest(BaseModel):
    """Request payload for pre-filtered grounded Q&A queries."""

    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, gt=0, le=50)
    role: str = Field(default="All", min_length=1)
    workspace_id: str = Field(default="default", min_length=1)
    include_archived: bool = True
    retrieval_mode: RetrievalMode = "hybrid_rerank"


class AgenticQueryRequest(BaseModel):
    """Request payload for the Phase 3 LangGraph agentic orchestrator."""

    question: str = Field(min_length=1)
    role: str = Field(default="All", min_length=1)
    workspace_id: str = Field(default="default", min_length=1)
    include_archived: bool = True
    top_k: int | None = Field(default=None, gt=0, le=50)
    max_retries: int = Field(default=2, ge=0, le=5)


def _get_ingestion_pipeline(request: Request) -> IngestionPipeline:
    return request.app.state.ingestion_pipeline


def _get_repository(request: Request) -> DocumentRepository:
    return request.app.state.repository


def _get_qa_service(request: Request) -> QAService:
    return request.app.state.qa_service


def _get_agent_orchestrator(request: Request) -> AgenticOrchestrator:
    return request.app.state.agent_orchestrator


@router.post("/documents/upload", response_model=IngestionResult)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    workspace_id: Annotated[str, Form()] = "default",
    allowed_roles: Annotated[str | None, Form()] = None,
    version: Annotated[str, Form()] = "1.0",
    effective_date: Annotated[str | None, Form()] = None,
    status: Annotated[DocumentStatus, Form()] = "active",
) -> IngestionResult:
    """Ingest an uploaded PDF, DOCX, or TXT document into Qdrant and SQLite."""
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="Uploaded file must include a filename.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext or '<none>'}'. Supported types: {supported}.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    pipeline = _get_ingestion_pipeline(request)
    try:
        return pipeline.ingest_bytes(
            content,
            filename,
            workspace_id=workspace_id.strip() or "default",
            allowed_roles=allowed_roles,
            version=version.strip() or "1.0",
            effective_date=(
                effective_date.strip()
                if isinstance(effective_date, str) and effective_date.strip()
                else None
            ),
            status=status,
        )
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/documents", response_model=DocumentListResponse)
def list_documents(
    request: Request,
    workspace_id: Annotated[str | None, Query()] = None,
    status: Annotated[DocumentStatus | None, Query()] = None,
) -> DocumentListResponse:
    """Return rich document metadata from SQLite, optionally filtered by workspace/status."""
    repository = _get_repository(request)
    documents = repository.list_documents(workspace_id=workspace_id, status=status)
    return DocumentListResponse(documents=documents, total=len(documents))


@router.patch("/documents/{doc_id}/status", response_model=DocumentMetadata)
def update_document_status(
    request: Request,
    doc_id: str,
    payload: DocumentStatusUpdateRequest,
) -> DocumentMetadata:
    """Update document status ('active' | 'archived') in both SQLite and Qdrant."""
    pipeline = _get_ingestion_pipeline(request)
    updated = pipeline.update_document_status(doc_id, payload.status)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return updated


@router.delete("/documents/{doc_id}", response_model=DeleteDocumentResponse)
def delete_document(request: Request, doc_id: str) -> DeleteDocumentResponse:
    """Delete a document cleanly from both SQLite and Qdrant."""
    pipeline = _get_ingestion_pipeline(request)
    deleted, deleted_chunks = pipeline.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return DeleteDocumentResponse(
        doc_id=doc_id,
        deleted=True,
        deleted_chunks=deleted_chunks,
    )


@router.post("/query", response_model=QueryResponse)
def query_documents(request: Request, payload: QueryRequest) -> QueryResponse:
    """Retrieve pre-filtered chunks and generate a grounded answer with citations."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be blank.")

    retrieval_filter = RetrievalFilter(
        workspace_id=payload.workspace_id.strip() or "default",
        role=payload.role.strip() or "All",
        include_archived=payload.include_archived,
    )
    qa_service = _get_qa_service(request)
    try:
        return qa_service.answer(
            question,
            top_k=payload.top_k,
            retrieval_mode=payload.retrieval_mode,
            filters=retrieval_filter,
        )
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/agent/query", response_model=AgenticQueryResponse)
def agentic_query_documents(
    request: Request,
    payload: AgenticQueryRequest,
) -> AgenticQueryResponse:
    """Execute the LangGraph agentic orchestrator with routing, retries, RBAC, and verification."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be blank.")

    retrieval_filter = RetrievalFilter(
        workspace_id=payload.workspace_id.strip() or "default",
        role=payload.role.strip() or "All",
        include_archived=payload.include_archived,
    )
    orchestrator = _get_agent_orchestrator(request)
    try:
        return orchestrator.run(
            question,
            filters=retrieval_filter,
            top_k=payload.top_k,
            max_retries=payload.max_retries,
        )
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
