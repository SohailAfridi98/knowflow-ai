"""FastAPI application entrypoint for KnowFlow AI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from knowflow import __version__
from knowflow.agents.graph import AgenticOrchestrator
from knowflow.api.v1.routes import router as v1_router
from knowflow.core.config import Settings, get_settings
from knowflow.core.logging import configure_logging, get_logger
from knowflow.database.models import DocumentStatus
from knowflow.database.repository import DocumentRepository
from knowflow.ingestion.chunker import TextChunker
from knowflow.ingestion.pipeline import IngestionPipeline
from knowflow.llm.gemini_client import GeminiClient, LLMClient
from knowflow.llm.qa_service import QAService
from knowflow.retrieval.bm25_index import BM25Index
from knowflow.retrieval.embedder import Embedder, LocalBGEEmbedder
from knowflow.retrieval.hybrid_retriever import HybridRetriever
from knowflow.retrieval.reranker import LocalCrossEncoderReranker, Reranker
from knowflow.retrieval.vector_store import QdrantVectorStore, VectorStore
from knowflow.ui.client import SAMPLE_CORPUS_SPECS

logger = get_logger(__name__)

DEFAULT_SAMPLE_DOCS_DIR = Path("evals/sample_docs")


class HealthResponse(BaseModel):
    """Response schema for the service health check."""

    status: str
    app_name: str
    environment: str


def _seed_sample_corpus_if_empty(
    *,
    pipeline: IngestionPipeline,
    repository: DocumentRepository,
    docs_dir: Path,
) -> int:
    """Ingest the 4 sample enterprise policies when SQLite starts empty."""
    if repository.list_documents():
        return 0
    if not docs_dir.is_dir():
        logger.warning(
            "Sample docs directory not found; skipping auto-seed",
            extra={"docs_dir": str(docs_dir)},
        )
        return 0

    seeded = 0
    for spec in SAMPLE_CORPUS_SPECS:
        file_path = docs_dir / spec.filename
        if not file_path.is_file():
            logger.warning(
                "Missing sample corpus document during auto-seed",
                extra={"doc_filename": spec.filename},
            )
            continue
        pipeline.ingest_file(
            file_path,
            workspace_id="default",
            allowed_roles=spec.allowed_roles,
            version=spec.version,
            effective_date=spec.effective_date,
            status=cast(DocumentStatus, spec.status),
        )
        seeded += 1

    logger.info(
        "Auto-seeded sample enterprise corpus",
        extra={"seeded_documents": seeded, "docs_dir": str(docs_dir)},
    )
    return seeded


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
    repository: DocumentRepository | None = None,
    reranker: Reranker | None = None,
    llm_client: LLMClient | None = None,
    orchestrator: AgenticOrchestrator | None = None,
    sample_docs_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    active_settings = settings or get_settings()
    configure_logging(
        level="DEBUG" if active_settings.debug else "INFO",
        secret_values=active_settings.secret_values(),
    )

    active_embedder: Embedder = embedder or LocalBGEEmbedder(
        model_name=active_settings.embedding_model,
    )
    active_vector_store: VectorStore = vector_store or QdrantVectorStore(
        location=active_settings.qdrant_path,
        url=active_settings.qdrant_url,
        vector_size=active_embedder.dimension,
    )
    active_repository: DocumentRepository = repository or DocumentRepository(
        database_url=active_settings.database_url,
    )
    active_reranker: Reranker = reranker or LocalCrossEncoderReranker()
    active_retriever = HybridRetriever(
        embedder=active_embedder,
        vector_store=active_vector_store,
        bm25_index=BM25Index(),
        reranker=active_reranker,
    )

    api_key = (
        active_settings.gemini_api_key.get_secret_value()
        if active_settings.gemini_api_key is not None
        else None
    )
    active_llm_client: LLMClient = llm_client or GeminiClient(
        api_key=api_key,
        model=active_settings.gemini_model,
    )
    chunker = TextChunker(
        chunk_size=active_settings.chunk_size,
        chunk_overlap=active_settings.chunk_overlap,
    )
    ingestion_pipeline = IngestionPipeline(
        embedder=active_embedder,
        vector_store=active_vector_store,
        chunker=chunker,
        repository=active_repository,
    )
    qa_service = QAService(
        embedder=active_embedder,
        vector_store=active_vector_store,
        llm_client=active_llm_client,
        retriever=active_retriever,
        default_top_k=active_settings.retrieval_top_k,
        default_retrieval_mode="hybrid_rerank",
    )
    agent_orchestrator = orchestrator or AgenticOrchestrator(
        retriever=active_retriever,
        llm_client=active_llm_client,
        default_top_k=active_settings.retrieval_top_k,
    )
    resolved_sample_docs_dir = sample_docs_dir or DEFAULT_SAMPLE_DOCS_DIR

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting application",
            extra={
                "app_name": active_settings.app_name,
                "environment": active_settings.app_env,
                "debug": active_settings.debug,
                "auto_seed_sample_corpus": active_settings.auto_seed_sample_corpus,
            },
        )
        if active_settings.auto_seed_sample_corpus:
            _seed_sample_corpus_if_empty(
                pipeline=ingestion_pipeline,
                repository=active_repository,
                docs_dir=resolved_sample_docs_dir,
            )
        yield
        if isinstance(active_vector_store, QdrantVectorStore):
            active_vector_store.close()
        active_repository.close()
        logger.info(
            "Shutting down application",
            extra={
                "app_name": active_settings.app_name,
                "environment": active_settings.app_env,
            },
        )

    application = FastAPI(
        title=active_settings.app_name,
        version=__version__,
        debug=active_settings.debug,
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.state.settings = active_settings
    application.state.embedder = active_embedder
    application.state.vector_store = active_vector_store
    application.state.repository = active_repository
    application.state.reranker = active_reranker
    application.state.retriever = active_retriever
    application.state.llm_client = active_llm_client
    application.state.ingestion_pipeline = ingestion_pipeline
    application.state.qa_service = qa_service
    application.state.agent_orchestrator = agent_orchestrator

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health_check() -> HealthResponse:
        return HealthResponse(
            status="ok",
            app_name=active_settings.app_name,
            environment=active_settings.app_env,
        )

    application.include_router(v1_router)

    if active_settings.frontend_dist_dir:
        dist_path = Path(active_settings.frontend_dist_dir)
        if dist_path.is_dir():
            application.mount(
                "/",
                StaticFiles(directory=str(dist_path), html=True),
                name="frontend",
            )
            logger.info(
                "Mounted static frontend bundle",
                extra={"frontend_dist_dir": str(dist_path)},
            )

    return application


app = create_app()
