"""Offline unit tests for the SQLite document metadata registry."""

from __future__ import annotations

import pytest

from knowflow.database.models import normalize_roles
from knowflow.database.repository import DocumentRepository


def test_normalize_roles_handles_strings_lists_and_defaults() -> None:
    assert normalize_roles(None) == ["All"]
    assert normalize_roles("") == ["All"]
    assert normalize_roles("HR, Finance, hr ") == ["HR", "Finance"]
    assert normalize_roles(["Engineering", "Legal", "engineering"]) == ["Engineering", "Legal"]


def test_sqlite_repository_crud_and_filtering(memory_repository: DocumentRepository) -> None:
    doc1 = memory_repository.upsert_document(
        doc_id="doc-hr",
        filename="hr_leave_policy_2026.txt",
        file_type="txt",
        workspace_id="people",
        allowed_roles=["HR", "All"],
        version="2026.1",
        effective_date="2026-01-01",
        status="active",
        chunk_count=4,
        page_count=2,
    )
    assert doc1.doc_id == "doc-hr"
    assert doc1.workspace_id == "people"
    assert doc1.allowed_roles == ["HR", "All"]
    assert doc1.status == "active"

    memory_repository.upsert_document(
        doc_id="doc-fin",
        filename="finance_budget_2025.txt",
        file_type="txt",
        workspace_id="finance",
        allowed_roles=["Finance"],
        version="2025.3",
        effective_date="2025-04-01",
        status="archived",
        chunk_count=3,
        page_count=1,
    )

    assert len(memory_repository.list_documents()) == 2
    assert [d.doc_id for d in memory_repository.list_documents(workspace_id="people")] == ["doc-hr"]
    assert [d.doc_id for d in memory_repository.list_documents(status="archived")] == ["doc-fin"]

    # Upsert updates existing record without duplicating
    updated_doc1 = memory_repository.upsert_document(
        doc_id="doc-hr",
        filename="hr_leave_policy_2026.txt",
        file_type="txt",
        workspace_id="people",
        allowed_roles=["HR"],
        version="2026.2",
        effective_date="2026-02-01",
        status="active",
        chunk_count=5,
        page_count=2,
    )
    assert updated_doc1.version == "2026.2"
    assert updated_doc1.chunk_count == 5
    assert updated_doc1.allowed_roles == ["HR"]

    # Status update
    archived = memory_repository.update_status("doc-hr", "archived")
    assert archived is not None
    assert archived.status == "archived"
    assert memory_repository.update_status("missing-id", "active") is None

    # Delete
    assert memory_repository.delete_document("doc-hr") is True
    assert memory_repository.delete_document("doc-hr") is False
    assert memory_repository.get_document("doc-hr") is None


def test_sqlite_repository_rejects_invalid_status(memory_repository: DocumentRepository) -> None:
    with pytest.raises(ValueError, match="Invalid status"):
        memory_repository.upsert_document(
            doc_id="doc-bad",
            filename="bad.txt",
            file_type="txt",
            chunk_count=1,
            status="deleted",  # type: ignore[arg-type]
        )
