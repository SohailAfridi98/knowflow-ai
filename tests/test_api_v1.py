"""Offline API integration tests for v1 ingestion, governance metadata, RBAC, and Q&A."""

from __future__ import annotations

import io

from docx import Document
from fastapi.testclient import TestClient

from knowflow.api.main import create_app
from knowflow.core.config import Settings
from knowflow.database.repository import DocumentRepository
from knowflow.llm.gemini_client import GeminiClient
from knowflow.retrieval.vector_store import QdrantVectorStore
from tests.conftest import DeterministicFakeEmbedder, DeterministicFakeReranker, FakeLLMClient


def test_upload_list_status_delete_and_query_flow(
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
    fake_llm_client: FakeLLMClient,
) -> None:
    test_app = create_app(
        settings=test_settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=memory_repository,
        reranker=fake_reranker,
        llm_client=fake_llm_client,
    )

    with TestClient(test_app) as client:
        # 1. Upload TXT document with governance metadata
        txt_bytes = (
            b"## 1. Vacation Policy\n"
            b"Full-time employees receive 24 days of annual paid vacation leave.\n"
        )
        upload_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("hr_leave_policy_2026.txt", txt_bytes, "text/plain")},
            data={
                "workspace_id": "default",
                "allowed_roles": "HR, All",
                "version": "2026.1",
                "effective_date": "2026-01-01",
                "status": "active",
            },
        )
        assert upload_resp.status_code == 200
        upload_body = upload_resp.json()
        hr_doc_id = upload_body["doc_id"]
        assert upload_body["filename"] == "hr_leave_policy_2026.txt"
        assert upload_body["allowed_roles"] == ["HR", "All"]
        assert upload_body["version"] == "2026.1"
        assert upload_body["effective_date"] == "2026-01-01"
        assert upload_body["status"] == "active"

        # 2. Upload Finance-only DOCX document
        doc = Document()
        doc.add_heading("Confidential Finance Plan", level=1)
        doc.add_paragraph("Executive bonus reserve budget is $5M strictly for Finance team.")
        docx_buf = io.BytesIO()
        doc.save(docx_buf)
        docx_resp = client.post(
            "/api/v1/documents/upload",
            files={
                "file": (
                    "finance_confidential_2026.docx",
                    docx_buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
            data={
                "workspace_id": "default",
                "allowed_roles": "Finance",
                "version": "2026.2",
                "status": "active",
            },
        )
        assert docx_resp.status_code == 200
        fin_doc_id = docx_resp.json()["doc_id"]

        # 3. List documents with SQLite metadata and filters
        list_resp = client.get("/api/v1/documents", params={"workspace_id": "default"})
        assert list_resp.status_code == 200
        list_body = list_resp.json()
        assert list_body["total"] == 2
        filenames = {doc["filename"] for doc in list_body["documents"]}
        assert filenames == {"hr_leave_policy_2026.txt", "finance_confidential_2026.docx"}

        # 4. RBAC query: HR receives 0 chunks from Finance-only document
        hr_query_resp = client.post(
            "/api/v1/query",
            json={
                "question": "What is the executive bonus reserve budget $5M?",
                "top_k": 5,
                "role": "HR",
                "workspace_id": "default",
                "retrieval_mode": "hybrid_rerank",
            },
        )
        assert hr_query_resp.status_code == 200
        hr_query_body = hr_query_resp.json()
        assert hr_query_body["retrieval_mode"] == "hybrid_rerank"
        assert all(
            chunk["filename"] != "finance_confidential_2026.docx"
            for chunk in hr_query_body["retrieved_chunks"]
        )

        # 5. Admin sees Finance-only document
        admin_query_resp = client.post(
            "/api/v1/query",
            json={
                "question": "What is the executive bonus reserve budget $5M?",
                "top_k": 5,
                "role": "Admin",
                "workspace_id": "default",
                "retrieval_mode": "hybrid",
            },
        )
        assert admin_query_resp.status_code == 200
        admin_body = admin_query_resp.json()
        assert any(
            chunk["filename"] == "finance_confidential_2026.docx"
            for chunk in admin_body["retrieved_chunks"]
        )

        # 6. PATCH status to archived -> syncs to SQLite and Qdrant
        patch_resp = client.patch(
            f"/api/v1/documents/{hr_doc_id}/status",
            json={"status": "archived"},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["status"] == "archived"

        active_list = client.get("/api/v1/documents", params={"status": "active"}).json()
        assert active_list["total"] == 1
        assert active_list["documents"][0]["doc_id"] == fin_doc_id

        # Query with include_archived=False excludes the archived HR document
        active_only_query = client.post(
            "/api/v1/query",
            json={
                "question": "How many annual vacation days do employees receive?",
                "role": "Admin",
                "include_archived": False,
                "retrieval_mode": "bm25",
            },
        )
        assert active_only_query.status_code == 200
        assert all(
            chunk["doc_id"] != hr_doc_id
            for chunk in active_only_query.json()["retrieved_chunks"]
        )

        # 7. DELETE removes document from both SQLite and Qdrant
        del_resp = client.delete(f"/api/v1/documents/{fin_doc_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert del_resp.json()["deleted_chunks"] >= 1

        assert client.delete(f"/api/v1/documents/{fin_doc_id}").status_code == 404
        assert memory_repository.get_document(fin_doc_id) is None
        assert all(doc.doc_id != fin_doc_id for doc in memory_vector_store.list_documents())


def test_upload_rejects_unsupported_file_type_with_400(
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
    fake_llm_client: FakeLLMClient,
) -> None:
    test_app = create_app(
        settings=test_settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=memory_repository,
        reranker=fake_reranker,
        llm_client=fake_llm_client,
    )

    with TestClient(test_app) as client:
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("spreadsheet.xlsx", b"binary-content", "application/octet-stream")},
        )
        assert resp.status_code == 400
        assert "Unsupported file type" in resp.json()["detail"]

        empty_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert empty_resp.status_code == 400


def test_upload_sanitizes_path_traversal_filename_and_rejects_invalid_names(
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
    fake_llm_client: FakeLLMClient,
) -> None:
    test_app = create_app(
        settings=test_settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=memory_repository,
        reranker=fake_reranker,
        llm_client=fake_llm_client,
    )

    with TestClient(test_app) as client:
        posix_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("../../nested/policy.txt", b"Annual leave is 24 days.", "text/plain")},
        )
        assert posix_resp.status_code == 200
        assert posix_resp.json()["filename"] == "policy.txt"

        win_resp = client.post(
            "/api/v1/documents/upload",
            files={
                "file": (
                    r"..\..\nested\win_policy.txt",
                    b"Remote work requires manager approval.",
                    "text/plain",
                )
            },
        )
        assert win_resp.status_code == 200
        assert win_resp.json()["filename"] == "win_policy.txt"

        stored_names = {doc.filename for doc in memory_repository.list_documents()}
        assert stored_names == {"policy.txt", "win_policy.txt"}

        for bad_name in (".", ".."):
            bad_resp = client.post(
                "/api/v1/documents/upload",
                files={"file": (bad_name, b"invalid name payload", "text/plain")},
            )
            assert bad_resp.status_code == 400
            assert "valid filename" in bad_resp.json()["detail"]


def test_query_returns_503_when_gemini_key_missing(
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    test_app = create_app(
        settings=test_settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=memory_repository,
        reranker=fake_reranker,
        llm_client=GeminiClient(api_key=None, model="gemini-2.5-flash"),
    )

    with TestClient(test_app) as client:
        client.post(
            "/api/v1/documents/upload",
            files={"file": ("policy.txt", b"Annual leave is 24 days.", "text/plain")},
        )
        resp = client.post(
            "/api/v1/query",
            json={"question": "How many days of annual leave?", "retrieval_mode": "dense"},
        )
        assert resp.status_code == 503
        assert "GEMINI_API_KEY" in resp.json()["detail"]
