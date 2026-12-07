"""Offline unit tests for Streamlit UI API client, formatting helpers, and demo notebook."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from knowflow.ui.client import (
    SAMPLE_CORPUS_SPECS,
    KnowFlowAPIClient,
    KnowFlowAPIError,
    build_trace_summary,
    extract_structured_rows,
    format_citations_markdown,
    format_conflict_card,
)


def _mock_client(handler: object) -> KnowFlowAPIClient:
    transport = httpx.MockTransport(handler)  # type: ignore[arg-type]
    http_client = httpx.Client(transport=transport)
    return KnowFlowAPIClient(base_url="http://testserver", http_client=http_client)


def test_api_client_health_documents_status_and_delete() -> None:
    recorded: list[tuple[str, str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append((request.method, request.url.path, dict(request.headers)))
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={"status": "ok", "app_name": "KnowFlow AI", "environment": "test"},
            )
        if request.url.path == "/api/v1/documents" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "documents": [{"doc_id": "d1", "filename": "policy.txt", "status": "active"}],
                    "total": 1,
                },
            )
        if request.url.path == "/api/v1/documents/d1/status" and request.method == "PATCH":
            return httpx.Response(
                200,
                json={"doc_id": "d1", "filename": "policy.txt", "status": "archived"},
            )
        if request.url.path == "/api/v1/documents/d1" and request.method == "DELETE":
            return httpx.Response(
                200,
                json={"doc_id": "d1", "deleted": True, "deleted_chunks": 3},
            )
        return httpx.Response(404, json={"detail": "Not found"})

    client = _mock_client(handler)
    assert client.health()["status"] == "ok"

    docs = client.list_documents(workspace_id="default")
    assert len(docs) == 1 and docs[0]["doc_id"] == "d1"

    updated = client.update_document_status("d1", "archived")
    assert updated["status"] == "archived"

    deleted = client.delete_document("d1")
    assert deleted["deleted"] is True and deleted["deleted_chunks"] == 3


def test_api_client_query_sends_rbac_headers_and_raises_on_http_error() -> None:
    captured_headers: list[dict[str, str]] = []
    captured_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        if request.content:
            captured_bodies.append(json.loads(request.content.decode("utf-8")))
        if request.url.path == "/api/v1/agent/query":
            return httpx.Response(
                200,
                json={
                    "answer": "24 days [hr_leave_policy_2026.txt, p. 1].",
                    "route": "multi_doc_compare",
                    "output_format": "comparison_matrix",
                    "structured_payload": {"format": "comparison_matrix", "rows": []},
                    "citations": [],
                    "conflicts": [],
                    "abstained": False,
                    "trace": {
                        "route": "multi_doc_compare",
                        "sub_queries": ["q1", "q2"],
                        "retry_count": 0,
                        "retrieval_mode": "hybrid_rerank",
                        "retrieved_chunk_count": 4,
                        "verification_passed": True,
                        "latency_ms": 120.5,
                    },
                    "retrieved_chunks": [],
                },
            )
        if request.url.path == "/api/v1/query":
            return httpx.Response(503, json={"detail": "GEMINI_API_KEY is required."})
        if request.url.path == "/api/v1/audit-logs":
            return httpx.Response(
                200,
                json={
                    "logs": [{"id": 1, "user_role": "HR", "workspace_id": "people"}],
                    "total": 1,
                },
            )
        return httpx.Response(404, json={"detail": "Not found"})

    client = _mock_client(handler)
    agent_resp = client.query_agent(
        question="Compare leave policies",
        role="HR",
        workspace_id="people",
        output_format="comparison_matrix",
    )
    assert agent_resp["route"] == "multi_doc_compare"
    assert captured_headers[0]["x-user-role"] == "HR"
    assert captured_headers[0]["x-workspace-id"] == "people"
    assert captured_bodies[0]["output_format"] == "comparison_matrix"

    with pytest.raises(KnowFlowAPIError) as exc_info:
        client.query_baseline(question="Test", role="HR", workspace_id="people")
    assert exc_info.value.status_code == 503
    assert "GEMINI_API_KEY" in exc_info.value.detail

    logs = client.list_audit_logs(user_role="HR", workspace_id="people", limit=10)
    assert len(logs) == 1 and logs[0]["user_role"] == "HR"


def test_load_sample_corpus_uploads_all_four_policies() -> None:
    uploaded_files: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", errors="ignore")
        for spec in SAMPLE_CORPUS_SPECS:
            if f'filename="{spec.filename}"' in body:
                uploaded_files.append(spec.filename)
                return httpx.Response(
                    200,
                    json={
                        "doc_id": f"id-{spec.filename}",
                        "filename": spec.filename,
                        "chunk_count": 5,
                        "status": spec.status,
                    },
                )
        return httpx.Response(400, json={"detail": "Unknown file"})

    client = _mock_client(handler)
    results = client.load_sample_corpus(docs_dir=Path("evals/sample_docs"), workspace_id="default")

    assert len(results) == 4
    assert uploaded_files == [spec.filename for spec in SAMPLE_CORPUS_SPECS]


def test_formatting_and_structured_payload_helpers() -> None:
    cites = format_citations_markdown(
        [
            {
                "filename": "hr_leave_policy_2026.txt",
                "page_number": 1,
                "section_heading": "1. Annual Paid Vacation",
            },
            {"filename": "expense_policy_2025.txt", "page_number": 2, "section_heading": None},
        ]
    )
    assert len(cites) == 2
    assert "`hr_leave_policy_2026.txt`" in cites[0]
    assert "1. Annual Paid Vacation" in cites[0]
    assert "Page 2" in cites[1]

    card = format_conflict_card(
        {
            "topic": "Annual vacation days",
            "doc_a": "employee_handbook_2024.txt",
            "value_a": "20 days",
            "doc_b": "hr_leave_policy_2026.txt",
            "value_b": "24 days",
            "authoritative_doc": "hr_leave_policy_2026.txt",
            "resolution_reason": "Active 2026 policy supersedes archived 2024 handbook.",
        }
    )
    assert card["authoritative_doc"] == "hr_leave_policy_2026.txt"
    assert card["doc_a_value"] == "20 days"
    assert card["doc_b_value"] == "24 days"

    fmt_cm, rows_cm, meta_cm = extract_structured_rows(
        {"format": "comparison_matrix", "rows": [{"topic": "Leave", "rule_value": "24 days"}]}
    )
    assert fmt_cm == "comparison_matrix" and len(rows_cm) == 1 and meta_cm == {}

    fmt_vc, rows_vc, meta_vc = extract_structured_rows(
        {
            "format": "version_changelog",
            "old_version": "2024.1",
            "new_version": "2026.1",
            "changes": [{"change_type": "modified", "topic": "Leave"}],
        }
    )
    assert fmt_vc == "version_changelog"
    assert len(rows_vc) == 1
    assert meta_vc == {"old_version": "2024.1", "new_version": "2026.1"}

    fmt_cc, rows_cc, _ = extract_structured_rows(
        {"format": "compliance_checklist", "items": [{"requirement": "Submit receipts"}]}
    )
    assert fmt_cc == "compliance_checklist" and len(rows_cc) == 1
    assert extract_structured_rows(None) == ("", [], {})

    agent_trace = build_trace_summary(
        {
            "route": "version_diff",
            "trace": {
                "route": "version_diff",
                "sub_queries": ["q1", "q2"],
                "retry_count": 1,
                "retrieval_mode": "hybrid_rerank",
                "retrieved_chunk_count": 6,
                "verification_passed": True,
                "latency_ms": 420.0,
            },
        },
        is_agentic=True,
    )
    assert agent_trace["route"] == "version_diff"
    assert agent_trace["retry_count"] == 1
    assert agent_trace["verification_passed"] is True

    base_trace = build_trace_summary(
        {"retrieval_mode": "hybrid", "retrieved_chunks": [{}, {}], "latency_ms": 38.2},
        is_agentic=False,
    )
    assert base_trace["route"] == "baseline:hybrid"
    assert base_trace["retrieved_chunk_count"] == 2
    assert base_trace["latency_ms"] == 38.2


def test_colab_demo_notebook_is_valid_nbformat_json() -> None:
    nb_path = Path("notebooks/demo.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4
    source_all = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "GEMINI_API_KEY" in source_all
    assert "--benchmark-all" in source_all
