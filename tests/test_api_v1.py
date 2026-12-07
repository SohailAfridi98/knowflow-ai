"""Offline API integration tests for Phase 1 v1 endpoints."""

import io

from docx import Document
from fastapi.testclient import TestClient

from knowflow.api.main import create_app
from knowflow.core.config import Settings
from knowflow.llm.gemini_client import GeminiClient
from knowflow.retrieval.vector_store import QdrantVectorStore
from tests.conftest import DeterministicFakeEmbedder, FakeLLMClient


def test_upload_list_and_query_flow(
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    memory_vector_store: QdrantVectorStore,
    fake_llm_client: FakeLLMClient,
) -> None:
    test_app = create_app(
        settings=test_settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        llm_client=fake_llm_client,
    )

    with TestClient(test_app) as client:
        # 1. Upload TXT document
        txt_bytes = (
            b"## 1. Vacation Policy\n"
            b"Full-time employees receive 24 days of annual paid vacation leave.\n"
        )
        upload_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("hr_leave_policy_2026.txt", txt_bytes, "text/plain")},
        )
        assert upload_resp.status_code == 200
        upload_body = upload_resp.json()
        assert upload_body["filename"] == "hr_leave_policy_2026.txt"
        assert upload_body["file_type"] == "txt"
        assert upload_body["chunk_count"] >= 1

        # 2. Upload DOCX document
        doc = Document()
        doc.add_heading("Meal Limits", level=1)
        doc.add_paragraph("Domestic travel meals are capped at $75 per day.")
        docx_buf = io.BytesIO()
        doc.save(docx_buf)
        docx_resp = client.post(
            "/api/v1/documents/upload",
            files={
                "file": (
                    "expense_policy_2025.docx",
                    docx_buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert docx_resp.status_code == 200
        assert docx_resp.json()["file_type"] == "docx"

        # 3. List documents
        list_resp = client.get("/api/v1/documents")
        assert list_resp.status_code == 200
        list_body = list_resp.json()
        assert list_body["total"] == 2
        filenames = {doc["filename"] for doc in list_body["documents"]}
        assert filenames == {"hr_leave_policy_2026.txt", "expense_policy_2025.docx"}

        # 4. Query grounded answer
        query_resp = client.post(
            "/api/v1/query",
            json={"question": "How many annual vacation days do employees receive?", "top_k": 2},
        )
        assert query_resp.status_code == 200
        query_body = query_resp.json()
        assert "hr_leave_policy_2026.txt" in query_body["answer"]
        assert len(query_body["citations"]) == 1
        assert query_body["citations"][0]["filename"] == "hr_leave_policy_2026.txt"
        assert len(query_body["retrieved_chunks"]) <= 2
        assert query_body["latency_ms"] >= 0.0


def test_upload_rejects_unsupported_file_type_with_400(
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    memory_vector_store: QdrantVectorStore,
    fake_llm_client: FakeLLMClient,
) -> None:
    test_app = create_app(
        settings=test_settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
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


def test_query_returns_503_when_gemini_key_missing(
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    memory_vector_store: QdrantVectorStore,
) -> None:
    test_app = create_app(
        settings=test_settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        llm_client=GeminiClient(api_key=None, model="gemini-2.5-flash"),
    )

    with TestClient(test_app) as client:
        client.post(
            "/api/v1/documents/upload",
            files={"file": ("policy.txt", b"Annual leave is 24 days.", "text/plain")},
        )
        resp = client.post(
            "/api/v1/query",
            json={"question": "How many days of annual leave?"},
        )
        assert resp.status_code == 503
        assert "GEMINI_API_KEY" in resp.json()["detail"]
