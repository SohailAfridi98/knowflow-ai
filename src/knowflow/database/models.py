"""SQLAlchemy ORM models and Pydantic schemas for the document metadata registry."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

DocumentStatus = Literal["active", "archived"]
VALID_STATUSES: frozenset[str] = frozenset({"active", "archived"})


class Base(DeclarativeBase):
    """Declarative base for KnowFlow SQLAlchemy models."""


class DocumentRecord(Base):
    """SQLite registry record for an ingested enterprise document."""

    __tablename__ = "documents"

    doc_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    file_type: Mapped[str] = mapped_column(String(32), nullable=False)
    workspace_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        default="default",
        index=True,
    )
    allowed_roles: Mapped[list[str]] = mapped_column(
        JSON,
        nullable=False,
        default=lambda: ["All"],
    )
    version: Mapped[str] = mapped_column(String(64), nullable=False, default="1.0")
    effective_date: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="active",
        index=True,
    )
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(tz=UTC),
    )


class AuditLogRecord(Base):
    """Append-only SQLite audit log recording every query execution."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(tz=UTC),
        index=True,
    )
    user_role: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default="All",
        index=True,
    )
    workspace_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        default="default",
        index=True,
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    route_taken: Mapped[str] = mapped_column(String(64), nullable=False)
    retrieved_doc_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    conflict_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)


class AuditLogEntry(BaseModel):
    """Typed audit log record returned by the repository and API."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    timestamp: datetime
    user_role: str
    workspace_id: str
    question: str
    route_taken: str
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    abstained: bool = False
    conflict_count: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class DocumentMetadata(BaseModel):
    """Typed document metadata returned by the SQLite registry and API."""

    model_config = ConfigDict(from_attributes=True)

    doc_id: str
    filename: str
    file_type: str
    workspace_id: str = "default"
    allowed_roles: list[str] = Field(default_factory=lambda: ["All"])
    version: str = "1.0"
    effective_date: str | None = None
    status: DocumentStatus = "active"
    chunk_count: int = Field(default=0, ge=0)
    page_count: int = Field(default=0, ge=0)
    created_at: datetime


def normalize_roles(roles: Sequence[str] | str | None) -> list[str]:
    """Normalize a role list or comma-separated string into deduplicated role names."""
    if roles is None:
        return ["All"]
    if isinstance(roles, str):
        raw_items = roles.split(",")
    else:
        raw_items = list(roles)

    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_items:
        role = item.strip()
        if not role:
            continue
        key = role.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(role)
    return cleaned or ["All"]
