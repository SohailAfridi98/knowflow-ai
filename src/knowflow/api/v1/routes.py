"""Version 1 REST endpoints for document ingestion, listing, and grounded Q&A."""

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from knowflow.ingestion.parsers import SUPPORTED_EXTENSIONS, UnsupportedFileTypeError
from knowflow.ingestion.pipeline import IngestionPipeline, IngestionResult
from knowflow.llm.gemini_client import LLMConfigurationError
from knowflow.llm.qa_service import QAService, QueryResponse
from knowflow.retrieval.vector_store import DocumentSummary, VectorStore

router = APIRouter(prefix="/api/v1", tags=["v1"])


class DocumentListResponse(BaseModel):
    """Response payload for listing indexed documents."""

    documents: list[DocumentSummary]
    total: int = Field(ge=0)


class QueryRequest(BaseModel):
    """Request payload for grounded Q&A queries."""

    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, gt=0, le=50)


def _get_ingestion_pipeline(request: Request) -> IngestionPipeline:
    return request.app.state.ingestion_pipeline


def _get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


def _get_qa_service(request: Request) -> QAService:
    return request.app.state.qa_service


@router.post("/documents/upload", response_model=IngestionResult)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
) -> IngestionResult:
    """Ingest an uploaded PDF, DOCX, or TXT document into the vector store."""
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
        return pipeline.ingest_bytes(content, filename)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/documents", response_model=DocumentListResponse)
def list_documents(request: Request) -> DocumentListResponse:
    """Return summaries of all documents currently indexed in the vector store."""
    vector_store = _get_vector_store(request)
    documents = vector_store.list_documents()
    return DocumentListResponse(documents=documents, total=len(documents))


@router.post("/query", response_model=QueryResponse)
def query_documents(request: Request, payload: QueryRequest) -> QueryResponse:
    """Retrieve relevant chunks and generate a grounded answer with citations."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be blank.")

    qa_service = _get_qa_service(request)
    try:
        return qa_service.answer(question, top_k=payload.top_k)
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
