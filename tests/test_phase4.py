"""Offline tests for Phase 4 structured outputs, audit logs, role headers, and 4-way benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from knowflow.agents.graph import REWRITE_SYSTEM_PROMPT, VERIFICATION_SYSTEM_PROMPT
from knowflow.agents.query_router import ROUTER_SYSTEM_PROMPT
from knowflow.agents.structured_outputs import (
    COMPARISON_MATRIX_SYSTEM_PROMPT,
    COMPLIANCE_CHECKLIST_SYSTEM_PROMPT,
    VERSION_CHANGELOG_SYSTEM_PROMPT,
    ComparisonMatrixPayload,
    ComplianceChecklistPayload,
    VersionChangelogPayload,
)
from knowflow.api.main import create_app
from knowflow.core.config import Settings
from knowflow.database.repository import DocumentRepository
from knowflow.evaluation.runner import DEFAULT_DATASET_PATH, DEFAULT_DOCS_DIR, run_benchmark_all
from knowflow.ingestion.chunker import TextChunker
from knowflow.ingestion.pipeline import IngestionPipeline
from knowflow.retrieval.vector_store import QdrantVectorStore
from tests.conftest import DeterministicFakeEmbedder, DeterministicFakeReranker


class StructuredPhase4LLM:
    """Offline mock LLM returning typed JSON for routing, verification, and structured outputs."""

    def __init__(self, *, break_structured_json: bool = False) -> None:
        self.break_structured_json = break_structured_json

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        if system_prompt == ROUTER_SYSTEM_PROMPT:
            if "compare" in user_prompt.lower():
                return json.dumps(
                    {
                        "route": "multi_doc_compare",
                        "sub_queries": [
                            "annual vacation leave 2024 handbook",
                            "annual vacation leave 2026 HR policy",
                        ],
                        "reason": "Multi-document policy comparison.",
                    }
                )
            if "change" in user_prompt.lower() or "changelog" in user_prompt.lower():
                return json.dumps(
                    {
                        "route": "version_diff",
                        "sub_queries": [
                            "annual vacation leave 2024 archived",
                            "annual vacation leave 2026 active",
                        ],
                        "reason": "Version diff.",
                    }
                )
            return json.dumps(
                {
                    "route": "direct_lookup",
                    "sub_queries": ["compliance reporting deadline"],
                    "reason": "Direct lookup.",
                }
            )

        if system_prompt == REWRITE_SYSTEM_PROMPT:
            return "annual vacation leave policy 2024 2026"

        if system_prompt == VERIFICATION_SYSTEM_PROMPT:
            has_both = (
                "employee_handbook_2024.txt" in user_prompt
                and "hr_leave_policy_2026.txt" in user_prompt
            )
            conflicts = (
                [
                    {
                        "topic": "Annual paid vacation leave",
                        "doc_a": "employee_handbook_2024.txt",
                        "value_a": "20 days per year",
                        "doc_b": "hr_leave_policy_2026.txt",
                        "value_b": "24 days per year",
                        "authoritative_doc": "hr_leave_policy_2026.txt",
                        "resolution_reason": "2026 active policy supersedes 2024 handbook.",
                    }
                ]
                if has_both
                else []
            )
            auth = (
                "hr_leave_policy_2026.txt"
                if "hr_leave_policy_2026.txt" in user_prompt
                else "expense_policy_2025.txt"
            )
            return json.dumps(
                {
                    "supported": True,
                    "abstain": False,
                    "authoritative_source": auth,
                    "conflicts": conflicts,
                }
            )

        if system_prompt in (
            COMPARISON_MATRIX_SYSTEM_PROMPT,
            VERSION_CHANGELOG_SYSTEM_PROMPT,
            COMPLIANCE_CHECKLIST_SYSTEM_PROMPT,
        ):
            if self.break_structured_json:
                return "not-valid-json"

            if system_prompt == COMPARISON_MATRIX_SYSTEM_PROMPT:
                return json.dumps(
                    {
                        "format": "comparison_matrix",
                        "rows": [
                            {
                                "topic": "Annual paid vacation leave",
                                "document": "employee_handbook_2024.txt",
                                "rule_value": "20 days per calendar year",
                                "effective_date": "2024-01-01",
                                "status": "archived",
                                "authoritative": False,
                                "citation": "[employee_handbook_2024.txt, p. 1]",
                            },
                            {
                                "topic": "Annual paid vacation leave",
                                "document": "hr_leave_policy_2026.txt",
                                "rule_value": "24 days per calendar year",
                                "effective_date": "2026-01-01",
                                "status": "active",
                                "authoritative": True,
                                "citation": "[hr_leave_policy_2026.txt, p. 1]",
                            },
                        ],
                    }
                )

            if system_prompt == VERSION_CHANGELOG_SYSTEM_PROMPT:
                return json.dumps(
                    {
                        "format": "version_changelog",
                        "old_version": "2024.1",
                        "new_version": "2026.1",
                        "changes": [
                            {
                                "change_type": "modified",
                                "topic": "Annual vacation days",
                                "previous_rule": "20 days per year",
                                "new_rule": "24 days per year",
                                "citation": "[hr_leave_policy_2026.txt, p. 1]",
                            }
                        ],
                    }
                )

            return json.dumps(
                {
                    "format": "compliance_checklist",
                    "items": [
                        {
                            "requirement": "Submit itemized receipts for expenses exceeding $25",
                            "owner_role": "Employee",
                            "deadline_or_frequency": "Within 30 calendar days",
                            "source_citation": "[expense_policy_2025.txt, p. 1]",
                        }
                    ],
                }
            )

        return (
            "The 2026 HR leave policy provides 24 days [hr_leave_policy_2026.txt, p. 1], "
            "superseding the 20-day allowance in [employee_handbook_2024.txt, p. 1]. "
            "Expenses over $25 require receipts within 30 days [expense_policy_2025.txt, p. 1]."
        )


def _seed_phase4_docs(
    embedder: DeterministicFakeEmbedder,
    vector_store: QdrantVectorStore,
    repository: DocumentRepository,
) -> dict[str, str]:
    pipeline = IngestionPipeline(
        embedder=embedder,
        vector_store=vector_store,
        chunker=TextChunker(chunk_size=180, chunk_overlap=20),
        repository=repository,
    )
    r2024 = pipeline.ingest_bytes(
        b"## Annual Leave\nEmployees receive 20 days annual paid vacation leave in 2024.\n",
        "employee_handbook_2024.txt",
        workspace_id="default",
        allowed_roles=["All"],
        version="2024.1",
        effective_date="2024-01-01",
        status="archived",
    )
    r2026 = pipeline.ingest_bytes(
        b"## Annual Leave\nEmployees receive 24 days annual paid vacation leave in 2026.\n",
        "hr_leave_policy_2026.txt",
        workspace_id="default",
        allowed_roles=["All"],
        version="2026.1",
        effective_date="2026-01-01",
        status="active",
    )
    rexp = pipeline.ingest_bytes(
        b"## Receipts\nItemized receipts required over $25 within 30 calendar days in Expensify.\n",
        "expense_policy_2025.txt",
        workspace_id="default",
        allowed_roles=["All"],
        version="2025.2",
        effective_date="2025-04-01",
        status="active",
    )
    rfin = pipeline.ingest_bytes(
        b"## Finance Reserve\nConfidential CFO bonus reserve is $8M strictly for Finance.\n",
        "finance_secret_2026.txt",
        workspace_id="finance-ws",
        allowed_roles=["Finance"],
        version="2026.1",
        effective_date="2026-01-01",
        status="active",
    )
    return {
        "2024": r2024.doc_id,
        "2026": r2026.doc_id,
        "expense": rexp.doc_id,
        "finance": rfin.doc_id,
    }


def test_all_three_structured_output_formats_via_agent_endpoint(
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    _seed_phase4_docs(fake_embedder, memory_vector_store, memory_repository)
    test_app = create_app(
        settings=test_settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=memory_repository,
        reranker=fake_reranker,
        llm_client=StructuredPhase4LLM(),
    )

    with TestClient(test_app) as client:
        # 1. comparison_matrix
        cm_resp = client.post(
            "/api/v1/agent/query",
            json={
                "question": "Compare annual vacation leave in 2024 vs 2026.",
                "output_format": "comparison_matrix",
            },
        )
        assert cm_resp.status_code == 200
        cm_body = cm_resp.json()
        assert cm_body["output_format"] == "comparison_matrix"
        assert cm_body["answer"]
        validated_cm = ComparisonMatrixPayload.model_validate(cm_body["structured_payload"])
        assert len(validated_cm.rows) == 2
        assert any(
            row.authoritative and row.document == "hr_leave_policy_2026.txt"
            for row in validated_cm.rows
        )

        # 2. version_changelog
        vc_resp = client.post(
            "/api/v1/agent/query",
            json={
                "question": "What changed in annual vacation leave between 2024 and 2026?",
                "output_format": "version_changelog",
            },
        )
        assert vc_resp.status_code == 200
        vc_body = vc_resp.json()
        assert vc_body["output_format"] == "version_changelog"
        validated_vc = VersionChangelogPayload.model_validate(vc_body["structured_payload"])
        assert validated_vc.old_version == "2024.1"
        assert validated_vc.new_version == "2026.1"
        assert len(validated_vc.changes) == 1
        assert validated_vc.changes[0].change_type == "modified"

        # 3. compliance_checklist
        cc_resp = client.post(
            "/api/v1/agent/query",
            json={
                "question": "What are the itemized receipt compliance rules and deadline?",
                "output_format": "compliance_checklist",
            },
        )
        assert cc_resp.status_code == 200
        cc_body = cc_resp.json()
        assert cc_body["output_format"] == "compliance_checklist"
        validated_cc = ComplianceChecklistPayload.model_validate(cc_body["structured_payload"])
        assert len(validated_cc.items) == 1
        assert validated_cc.items[0].owner_role == "Employee"
        assert "30 calendar days" in validated_cc.items[0].deadline_or_frequency

        # 4. narrative default returns structured_payload=None
        nar_resp = client.post(
            "/api/v1/agent/query",
            json={"question": "What are the itemized receipt rules?"},
        )
        assert nar_resp.status_code == 200
        assert nar_resp.json()["output_format"] == "narrative"
        assert nar_resp.json()["structured_payload"] is None


def test_structured_output_deterministic_fallback_when_llm_json_invalid(
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    _seed_phase4_docs(fake_embedder, memory_vector_store, memory_repository)
    test_app = create_app(
        settings=test_settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=memory_repository,
        reranker=fake_reranker,
        llm_client=StructuredPhase4LLM(break_structured_json=True),
    )

    with TestClient(test_app) as client:
        for fmt, schema_cls in (
            ("comparison_matrix", ComparisonMatrixPayload),
            ("version_changelog", VersionChangelogPayload),
            ("compliance_checklist", ComplianceChecklistPayload),
        ):
            resp = client.post(
                "/api/v1/agent/query",
                json={
                    "question": "Compare annual vacation leave in 2024 vs 2026.",
                    "output_format": fmt,
                },
            )
            assert resp.status_code == 200
            payload = resp.json()["structured_payload"]
            assert payload is not None
            schema_cls.model_validate(payload)


def test_audit_logging_and_header_resolution_across_query_and_agent_endpoints(
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    doc_ids = _seed_phase4_docs(fake_embedder, memory_vector_store, memory_repository)
    test_app = create_app(
        settings=test_settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=memory_repository,
        reranker=fake_reranker,
        llm_client=StructuredPhase4LLM(),
    )

    with TestClient(test_app) as client:
        # 1. Baseline /query with X-User-Role and X-Workspace-Id headers overriding body defaults
        q_resp = client.post(
            "/api/v1/query",
            headers={"X-User-Role": "Finance", "X-Workspace-Id": "finance-ws"},
            json={
                "question": "What is the confidential CFO bonus reserve?",
                "role": "All",
                "workspace_id": "default",
                "retrieval_mode": "hybrid",
            },
        )
        assert q_resp.status_code == 200
        assert any(
            c["doc_id"] == doc_ids["finance"] for c in q_resp.json()["retrieved_chunks"]
        )

        # 2. Agentic /agent/query with X-User-Role header (HR) falling back to body workspace_id
        a_resp = client.post(
            "/api/v1/agent/query",
            headers={"X-User-Role": "HR"},
            json={
                "question": "Compare annual vacation leave in 2024 vs 2026.",
                "workspace_id": "default",
                "output_format": "comparison_matrix",
            },
        )
        assert a_resp.status_code == 200

        # 3. GET /api/v1/audit-logs returns newest-first with full audit metadata
        all_logs_resp = client.get("/api/v1/audit-logs")
        assert all_logs_resp.status_code == 200
        all_logs = all_logs_resp.json()
        assert all_logs["total"] == 2
        newest, older = all_logs["logs"][0], all_logs["logs"][1]

        assert newest["user_role"] == "HR"
        assert newest["workspace_id"] == "default"
        assert newest["route_taken"] == "multi_doc_compare"
        assert newest["conflict_count"] == 1
        assert newest["abstained"] is False
        assert len(newest["retrieved_doc_ids"]) >= 1

        assert older["user_role"] == "Finance"
        assert older["workspace_id"] == "finance-ws"
        assert older["route_taken"] == "baseline:hybrid"
        assert doc_ids["finance"] in older["retrieved_doc_ids"]

        # 4. Filter audit logs by user_role and workspace_id
        fin_logs = client.get(
            "/api/v1/audit-logs",
            params={"user_role": "Finance", "workspace_id": "finance-ws"},
        ).json()
        assert fin_logs["total"] == 1
        assert fin_logs["logs"][0]["user_role"] == "Finance"

        hr_logs = client.get("/api/v1/audit-logs", params={"user_role": "HR", "limit": 1}).json()
        assert hr_logs["total"] == 1
        assert hr_logs["logs"][0]["user_role"] == "HR"


def test_benchmark_all_offline_smoke_json_and_markdown(
    tmp_path: Path,
    test_settings: Settings,
) -> None:
    output_file = tmp_path / "phase4_benchmark_all.json"
    report = run_benchmark_all(
        docs_dir=DEFAULT_DOCS_DIR,
        dataset_path=DEFAULT_DATASET_PATH,
        output_path=output_file,
        top_k=5,
        max_retries=2,
        offline_smoke=True,
        settings=test_settings,
    )

    assert output_file.exists()
    persisted = json.loads(output_file.read_text(encoding="utf-8"))
    assert persisted["mode"] == "offline_smoke"
    pipeline_names = [row["pipeline"] for row in persisted["pipelines"]]
    assert pipeline_names == ["dense", "hybrid", "hybrid_rerank", "agentic"]

    md = report.markdown_table
    assert "| Pipeline | Recall@5 | MRR | Conflict Detection | Abstention Accuracy |" in md
    assert "Basic Vector RAG (`dense`)" in md
    assert "Hybrid RAG (`hybrid`)" in md
    assert "Hybrid + Reranking (`hybrid_rerank`)" in md
    assert "Agentic Verified RAG (`agentic`)" in md

    # Verify CLI invocation --benchmark-all --offline-smoke cleanly with no RuntimeWarning
    cli_output = tmp_path / "cli_benchmark.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning",
            "-m",
            "knowflow.evaluation.runner",
            "--benchmark-all",
            "--offline-smoke",
            "--output",
            str(cli_output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert cli_output.exists()
    assert "Agentic Verified RAG (`agentic`)" in proc.stdout
