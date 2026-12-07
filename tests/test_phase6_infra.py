"""Offline tests for Phase 6 PostgreSQL config, Qdrant server mode, and CORS middleware."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from knowflow.api.main import create_app
from knowflow.core.config import DEFAULT_CORS_ORIGINS, Settings
from knowflow.database.repository import (
    DocumentRepository,
    build_engine_config,
    normalize_database_url,
)
from knowflow.retrieval import vector_store as vector_store_module
from knowflow.retrieval.vector_store import QdrantVectorStore
from tests.conftest import DeterministicFakeEmbedder, DeterministicFakeReranker, FakeLLMClient


def test_settings_qdrant_url_and_cors_origins_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QDRANT_URL", "")
    monkeypatch.setenv("CORS_ORIGINS", "")
    default_settings = Settings(_env_file=None)
    assert default_settings.qdrant_url is None
    assert default_settings.cors_origins == list(DEFAULT_CORS_ORIGINS)

    monkeypatch.setenv("QDRANT_URL", " http://qdrant:6333 ")
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5173, https://app.knowflow.ai")
    csv_settings = Settings(_env_file=None)
    assert csv_settings.qdrant_url == "http://qdrant:6333"
    assert csv_settings.cors_origins == ["http://localhost:5173", "https://app.knowflow.ai"]

    monkeypatch.setenv("CORS_ORIGINS", '["http://localhost:3000", "http://localhost:8501"]')
    json_settings = Settings(_env_file=None)
    assert json_settings.cors_origins == ["http://localhost:3000", "http://localhost:8501"]


def test_qdrant_vector_store_init_branches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []

    class DummyQdrantClient:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(kwargs)

        def close(self) -> None:
            pass

    monkeypatch.setattr(vector_store_module, "QdrantClient", DummyQdrantClient)

    # 1. In-memory mode
    mem_store = QdrantVectorStore(location=":memory:")
    mem_store._get_client()
    assert calls[-1] == {"location": ":memory:"}

    # 2. Local disk path mode (creates target directory)
    disk_dir = tmp_path / "qdrant_local"
    disk_store = QdrantVectorStore(location=str(disk_dir))
    disk_store._get_client()
    assert disk_dir.is_dir()
    assert calls[-1] == {"path": str(disk_dir)}

    # 3. Server URL mode takes precedence over local path
    url_store = QdrantVectorStore(location=str(disk_dir), url="http://qdrant:6333")
    url_store._get_client()
    assert calls[-1] == {"url": "http://qdrant:6333"}


def test_sqlalchemy_engine_config_for_postgresql_and_sqlite(tmp_path: Path) -> None:
    # Bare postgresql:// gets normalized to postgresql+psycopg://
    assert (
        normalize_database_url("postgresql://knowflow:secret@postgres:5432/knowflow")
        == "postgresql+psycopg://knowflow:secret@postgres:5432/knowflow"
    )

    pg_url, pg_kwargs = build_engine_config(
        "postgresql+psycopg://knowflow:knowflow@postgres:5432/knowflow"
    )
    assert pg_url.startswith("postgresql+psycopg://")
    assert pg_kwargs["pool_pre_ping"] is True
    assert "poolclass" not in pg_kwargs
    assert pg_kwargs["connect_args"] == {}

    # Instantiate real SQLAlchemy engine offline (does not connect until first query)
    pg_engine = create_engine(pg_url, **pg_kwargs)
    try:
        assert pg_engine.dialect.name == "postgresql"
        assert pg_engine.dialect.driver == "psycopg"
    finally:
        pg_engine.dispose()

    # SQLite file mode creates parent directory and disables check_same_thread
    sqlite_file = tmp_path / "nested" / "knowflow.db"
    sqlite_url, sqlite_kwargs = build_engine_config(f"sqlite:///{sqlite_file}")
    assert sqlite_url.startswith("sqlite:///")
    assert sqlite_file.parent.is_dir()
    assert sqlite_kwargs["connect_args"] == {"check_same_thread": False}


def test_cors_middleware_allows_configured_origins_and_blocks_unknown(
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
    fake_llm_client: FakeLLMClient,
) -> None:
    settings = Settings(
        _env_file=None,
        qdrant_path=":memory:",
        database_url="sqlite:///:memory:",
        cors_origins=["http://localhost:5173", "http://localhost:3000", "http://localhost:8501"],
    )
    test_app = create_app(
        settings=settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=memory_repository,
        reranker=fake_reranker,
        llm_client=fake_llm_client,
    )

    with TestClient(test_app) as client:
        # Allowed React dev server origin
        health_resp = client.get("/health", headers={"Origin": "http://localhost:5173"})
        assert health_resp.status_code == 200
        assert health_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

        # Preflight OPTIONS check for API route
        preflight = client.options(
            "/api/v1/agent/query",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type, X-User-Role, X-Workspace-Id",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "http://localhost:3000"

        # Unlisted origin must not be echoed back
        blocked = client.get("/health", headers={"Origin": "https://evil.example.com"})
        assert blocked.status_code == 200
        assert "access-control-allow-origin" not in blocked.headers


def test_docker_compose_yaml_defines_full_stack_services() -> None:
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert set(services.keys()) == {"postgres", "qdrant", "backend", "frontend"}
    assert "healthcheck" in services["postgres"]
    assert services["backend"]["environment"]["QDRANT_URL"] == "http://qdrant:6333"
    assert "postgresql+psycopg://" in services["backend"]["environment"]["DATABASE_URL"]
    assert "3000:80" in services["frontend"]["ports"]
    assert (
        services["frontend"]["build"]["args"]["VITE_API_BASE_URL"]
        == "${VITE_API_BASE_URL:-http://localhost:8000}"
    )
    assert set(compose["volumes"].keys()) == {"postgres_data", "qdrant_data"}
    assert Path("frontend/Dockerfile").is_file()
    assert Path("frontend/package.json").is_file()
