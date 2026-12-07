"""SQLAlchemy repository for document metadata persistence."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import Engine, create_engine, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from knowflow.database.models import (
    VALID_STATUSES,
    AuditLogEntry,
    AuditLogRecord,
    Base,
    DocumentMetadata,
    DocumentRecord,
    DocumentStatus,
    normalize_roles,
)


def normalize_database_url(database_url: str) -> str:
    """Ensure bare postgresql:// URIs use the installed psycopg v3 driver."""
    if database_url.startswith("postgresql://"):
        return database_url.replace("postgresql://", "postgresql+psycopg://", 1)
    if database_url.startswith("postgres://"):
        return database_url.replace("postgres://", "postgresql+psycopg://", 1)
    return database_url


def build_engine_config(database_url: str) -> tuple[str, dict[str, object]]:
    """Build SQLAlchemy create_engine URL and kwargs for SQLite or PostgreSQL."""
    normalized_url = normalize_database_url(database_url)
    url = make_url(normalized_url)
    connect_args: dict[str, object] = {}
    engine_kwargs: dict[str, object] = {}

    if url.drivername.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        if url.database in (None, "", ":memory:"):
            engine_kwargs["poolclass"] = StaticPool
        else:
            db_path = Path(url.database)
            db_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        engine_kwargs["pool_pre_ping"] = True

    engine_kwargs["connect_args"] = connect_args
    return normalized_url, engine_kwargs


class DocumentRepository:
    """SQLite/PostgreSQL-backed CRUD repository for indexed document metadata and audit logs."""

    def __init__(self, database_url: str = "sqlite:///./storage/knowflow.db") -> None:
        self.database_url = database_url
        self._engine: Engine | None = None
        self._session_factory: sessionmaker[Session] | None = None

    def _ensure_initialized(self) -> sessionmaker[Session]:
        if self._session_factory is None:
            resolved_url, engine_kwargs = build_engine_config(self.database_url)
            self._engine = create_engine(resolved_url, **engine_kwargs)
            Base.metadata.create_all(self._engine)
            self._session_factory = sessionmaker(
                bind=self._engine,
                expire_on_commit=False,
            )
        return self._session_factory

    def upsert_document(
        self,
        *,
        doc_id: str,
        filename: str,
        file_type: str,
        chunk_count: int,
        page_count: int = 0,
        workspace_id: str = "default",
        allowed_roles: Sequence[str] | str | None = None,
        version: str = "1.0",
        effective_date: str | None = None,
        status: DocumentStatus = "active",
    ) -> DocumentMetadata:
        """Create or update a document metadata record."""
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of: active, archived.")

        roles = normalize_roles(allowed_roles)
        session_factory = self._ensure_initialized()
        with session_factory() as session:
            existing = session.get(DocumentRecord, doc_id)
            if existing is None:
                record = DocumentRecord(
                    doc_id=doc_id,
                    filename=filename,
                    file_type=file_type,
                    workspace_id=workspace_id,
                    allowed_roles=roles,
                    version=version,
                    effective_date=effective_date,
                    status=status,
                    chunk_count=chunk_count,
                    page_count=page_count,
                    created_at=datetime.now(tz=UTC),
                )
                session.add(record)
            else:
                existing.filename = filename
                existing.file_type = file_type
                existing.workspace_id = workspace_id
                existing.allowed_roles = roles
                existing.version = version
                existing.effective_date = effective_date
                existing.status = status
                existing.chunk_count = chunk_count
                existing.page_count = page_count
                record = existing

            session.commit()
            session.refresh(record)
            return DocumentMetadata.model_validate(record)

    def get_document(self, doc_id: str) -> DocumentMetadata | None:
        """Fetch a document record by doc_id."""
        session_factory = self._ensure_initialized()
        with session_factory() as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                return None
            return DocumentMetadata.model_validate(record)

    def list_documents(
        self,
        *,
        workspace_id: str | None = None,
        status: DocumentStatus | None = None,
    ) -> list[DocumentMetadata]:
        """List documents optionally filtered by workspace_id and/or status."""
        if status is not None and status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of: active, archived.")

        session_factory = self._ensure_initialized()
        with session_factory() as session:
            stmt = select(DocumentRecord)
            if workspace_id is not None:
                stmt = stmt.where(DocumentRecord.workspace_id == workspace_id)
            if status is not None:
                stmt = stmt.where(DocumentRecord.status == status)
            stmt = stmt.order_by(DocumentRecord.filename.asc(), DocumentRecord.doc_id.asc())
            records = session.scalars(stmt).all()
            return [DocumentMetadata.model_validate(rec) for rec in records]

    def update_status(self, doc_id: str, status: DocumentStatus) -> DocumentMetadata | None:
        """Update the lifecycle status ('active' | 'archived') of an existing document."""
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of: active, archived.")

        session_factory = self._ensure_initialized()
        with session_factory() as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                return None
            record.status = status
            session.commit()
            session.refresh(record)
            return DocumentMetadata.model_validate(record)

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document record by doc_id. Returns True if a row was deleted."""
        session_factory = self._ensure_initialized()
        with session_factory() as session:
            record = session.get(DocumentRecord, doc_id)
            if record is None:
                return False
            session.delete(record)
            session.commit()
            return True

    def record_audit_log(
        self,
        *,
        user_role: str,
        workspace_id: str,
        question: str,
        route_taken: str,
        retrieved_doc_ids: Sequence[str],
        abstained: bool,
        conflict_count: int,
        latency_ms: float,
    ) -> AuditLogEntry:
        """Persist an immutable query audit record in SQLite."""
        unique_doc_ids = list(dict.fromkeys(str(doc_id) for doc_id in retrieved_doc_ids if doc_id))
        session_factory = self._ensure_initialized()
        with session_factory() as session:
            record = AuditLogRecord(
                timestamp=datetime.now(tz=UTC),
                user_role=user_role,
                workspace_id=workspace_id,
                question=question,
                route_taken=route_taken,
                retrieved_doc_ids=unique_doc_ids,
                abstained=abstained,
                conflict_count=conflict_count,
                latency_ms=round(float(latency_ms), 2),
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return AuditLogEntry.model_validate(record)

    def list_audit_logs(
        self,
        *,
        user_role: str | None = None,
        workspace_id: str | None = None,
        limit: int = 50,
    ) -> list[AuditLogEntry]:
        """List audit log records newest-first, optionally filtered by role and workspace."""
        if limit <= 0:
            raise ValueError("limit must be positive")

        session_factory = self._ensure_initialized()
        with session_factory() as session:
            stmt = select(AuditLogRecord)
            if user_role is not None:
                stmt = stmt.where(AuditLogRecord.user_role == user_role)
            if workspace_id is not None:
                stmt = stmt.where(AuditLogRecord.workspace_id == workspace_id)
            stmt = stmt.order_by(
                AuditLogRecord.timestamp.desc(),
                AuditLogRecord.id.desc(),
            ).limit(limit)
            records = session.scalars(stmt).all()
            return [AuditLogEntry.model_validate(rec) for rec in records]

    def close(self) -> None:
        """Dispose the SQLAlchemy engine if initialized."""
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None
            self._session_factory = None
