"""Offline tests for single-container HF Space deployment (static SPA, auto-seed, relative URLs)."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from knowflow.api.main import create_app
from knowflow.core.config import Settings
from knowflow.database.repository import DocumentRepository
from knowflow.retrieval.vector_store import QdrantVectorStore
from knowflow.ui.client import SAMPLE_CORPUS_SPECS
from tests.conftest import DeterministicFakeEmbedder, DeterministicFakeReranker, FakeLLMClient


def test_settings_frontend_dist_dir_and_auto_seed_defaults() -> None:
    defaults = Settings(_env_file=None)
    assert defaults.frontend_dist_dir is None
    assert defaults.auto_seed_sample_corpus is False

    blank = Settings(_env_file=None, frontend_dist_dir="   ", auto_seed_sample_corpus=True)
    assert blank.frontend_dist_dir is None
    assert blank.auto_seed_sample_corpus is True


def test_static_frontend_mount_serves_spa_without_shadowing_api_routes(
    tmp_path: Path,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
    fake_llm_client: FakeLLMClient,
) -> None:
    dist_dir = tmp_path / "frontend_dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text(
        "<!doctype html><html><body><div id='root'>KnowFlow SPA</div></body></html>",
        encoding="utf-8",
    )

    settings = Settings(
        _env_file=None,
        qdrant_path=":memory:",
        database_url="sqlite:///:memory:",
        frontend_dist_dir=str(dist_dir),
        auto_seed_sample_corpus=False,
    )
    app = create_app(
        settings=settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=memory_repository,
        reranker=fake_reranker,
        llm_client=fake_llm_client,
    )

    with TestClient(app) as client:
        # Root serves built React SPA
        spa_resp = client.get("/")
        assert spa_resp.status_code == 200
        assert "KnowFlow SPA" in spa_resp.text

        # API routes remain reachable and are NOT shadowed by StaticFiles
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        docs_resp = client.get("/api/v1/documents")
        assert docs_resp.status_code == 200
        assert docs_resp.json()["total"] == 0


def test_auto_seed_sample_corpus_populates_empty_registry_once(
    tmp_path: Path,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    fake_llm_client: FakeLLMClient,
) -> None:
    db_path = tmp_path / "knowflow.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    settings = Settings(
        _env_file=None,
        qdrant_path=":memory:",
        database_url=db_url,
        auto_seed_sample_corpus=True,
    )
    app = create_app(
        settings=settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=DocumentRepository(database_url=db_url),
        reranker=fake_reranker,
        llm_client=fake_llm_client,
        sample_docs_dir=Path("evals/sample_docs"),
    )

    with TestClient(app) as client:
        docs_resp = client.get("/api/v1/documents")
        assert docs_resp.status_code == 200
        docs = docs_resp.json()["documents"]
        assert len(docs) == 4
        by_name = {doc["filename"]: doc for doc in docs}
        for spec in SAMPLE_CORPUS_SPECS:
            assert spec.filename in by_name
            doc = by_name[spec.filename]
            assert doc["version"] == spec.version
            assert doc["effective_date"] == spec.effective_date
            assert doc["status"] == spec.status
            assert set(doc["allowed_roles"]) == set(spec.allowed_roles)

        # Verify chunks are indexed in Qdrant as well
        assert len(memory_vector_store.list_documents()) == 4

    # Second startup against persisted SQLite DB must not re-embed or duplicate
    embed_calls_after_first = fake_embedder.embed_documents_calls
    app_second = create_app(
        settings=settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=DocumentRepository(database_url=db_url),
        reranker=fake_reranker,
        llm_client=fake_llm_client,
        sample_docs_dir=Path("evals/sample_docs"),
    )
    with TestClient(app_second) as client:
        assert client.get("/api/v1/documents").json()["total"] == 4
    assert fake_embedder.embed_documents_calls == embed_calls_after_first


def test_frontend_client_supports_relative_same_origin_urls_and_dockerfile_hf() -> None:
    client_ts = Path("frontend/src/api/client.ts").read_text(encoding="utf-8")
    assert "export function resolveApiBaseUrl" in client_ts
    assert 'if (configured === "")' in client_ts
    assert "return isProd ? \"\" : DEFAULT_DEV_API_BASE_URL" in client_ts
    assert re.search(r"http://127\.0\.0\.1:8000", client_ts) is not None

    dockerfile_hf = Path("Dockerfile.hf").read_text(encoding="utf-8")
    assert 'VITE_API_BASE_URL="" npm run build' in dockerfile_hf
    assert "FRONTEND_DIST_DIR=/app/frontend_dist" in dockerfile_hf
    assert "AUTO_SEED_SAMPLE_CORPUS=true" in dockerfile_hf
    assert "QDRANT_PATH=/tmp/knowflow_storage/qdrant" in dockerfile_hf
    assert "DATABASE_URL=sqlite:////tmp/knowflow_storage/knowflow.db" in dockerfile_hf
    assert "--port" in dockerfile_hf and "7860" in dockerfile_hf
