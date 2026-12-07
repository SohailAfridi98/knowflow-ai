"""Offline tests for the Phase 3 LangGraph agentic orchestrator and /api/v1/agent/query."""

from __future__ import annotations

import json
from collections.abc import Sequence

from fastapi.testclient import TestClient

from knowflow.agents.graph import (
    REWRITE_SYSTEM_PROMPT,
    VERIFICATION_SYSTEM_PROMPT,
    AgenticOrchestrator,
)
from knowflow.agents.query_router import ROUTER_SYSTEM_PROMPT, QueryRouter
from knowflow.api.main import create_app
from knowflow.core.config import Settings
from knowflow.database.repository import DocumentRepository
from knowflow.ingestion.chunker import TextChunker
from knowflow.ingestion.pipeline import IngestionPipeline
from knowflow.llm.gemini_client import GeminiClient
from knowflow.retrieval.bm25_index import BM25Index
from knowflow.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode
from knowflow.retrieval.vector_store import QdrantVectorStore, RetrievalFilter, RetrievedChunk
from tests.conftest import DeterministicFakeEmbedder, DeterministicFakeReranker


class ScriptedAgentLLM:
    """Offline mock LLM that returns scripted JSON/text per prompt stage."""

    def __init__(
        self,
        *,
        route_json: dict[str, object] | None = None,
        rewrite_text: str = "annual vacation leave policy details",
        answer_text: str = "Employees receive 24 days [hr_leave_policy_2026.txt, p. 1].",
        verify_json: dict[str, object] | None = None,
    ) -> None:
        self.route_json = route_json or {
            "route": "direct_lookup",
            "sub_queries": [],
            "reason": "Direct factual lookup.",
        }
        self.rewrite_text = rewrite_text
        self.answer_text = answer_text
        self.verify_json = verify_json or {
            "supported": True,
            "abstain": False,
            "authoritative_source": "hr_leave_policy_2026.txt",
            "conflicts": [],
        }
        self.calls: list[str] = []

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        if system_prompt == ROUTER_SYSTEM_PROMPT:
            self.calls.append("route")
            return json.dumps(self.route_json)
        if system_prompt == REWRITE_SYSTEM_PROMPT:
            self.calls.append("rewrite")
            return self.rewrite_text
        if system_prompt == VERIFICATION_SYSTEM_PROMPT:
            self.calls.append("verify")
            return json.dumps(self.verify_json)
        self.calls.append("generate")
        return self.answer_text


class RecordingRetriever(HybridRetriever):
    """HybridRetriever subclass that logs every filter/query call (for RBAC & retry assertions)."""

    def __init__(
        self,
        *,
        embedder: DeterministicFakeEmbedder,
        vector_store: QdrantVectorStore,
        reranker: DeterministicFakeReranker,
        force_empty_attempts: int = 0,
    ) -> None:
        super().__init__(
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=BM25Index(),
            reranker=reranker,
        )
        self.force_empty_attempts = force_empty_attempts
        self.calls: list[dict[str, object]] = []

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rerank",
        filters: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]:
        call_index = len(self.calls)
        self.calls.append({"query": query, "mode": mode, "filters": filters})
        if call_index < self.force_empty_attempts:
            return []
        return super().retrieve(query, top_k=top_k, mode=mode, filters=filters)


def _seed_phase3_corpus(
    embedder: DeterministicFakeEmbedder,
    vector_store: QdrantVectorStore,
    repository: DocumentRepository,
) -> IngestionPipeline:
    pipeline = IngestionPipeline(
        embedder=embedder,
        vector_store=vector_store,
        chunker=TextChunker(chunk_size=180, chunk_overlap=20),
        repository=repository,
    )
    pipeline.ingest_bytes(
        (
            b"## 2. Annual Leave (2024 Policy)\n"
            b"Full-time employees receive 20 days of annual paid vacation leave per calendar year. "
            b"Up to 5 unused days carry over until March 31.\n"
        ),
        "employee_handbook_2024.txt",
        workspace_id="default",
        allowed_roles=["All"],
        version="2024.1",
        effective_date="2024-01-01",
        status="archived",
    )
    pipeline.ingest_bytes(
        (
            b"## 1. Annual Paid Vacation Entitlement (2026)\n"
            b"Effective January 1, 2026, full-time employees receive 24 days of annual paid "
            b"vacation leave per calendar year. Up to 8 unused days carry over until June 30.\n"
        ),
        "hr_leave_policy_2026.txt",
        workspace_id="default",
        allowed_roles=["All"],
        version="2026.1",
        effective_date="2026-01-01",
        status="active",
    )
    pipeline.ingest_bytes(
        (
            b"## 1. Meals and Travel\n"
            b"Domestic meals are capped at $75 per day during authorized business travel.\n"
        ),
        "expense_policy_2025.txt",
        workspace_id="default",
        allowed_roles=["All"],
        version="2025.2",
        effective_date="2025-04-01",
        status="active",
    )
    pipeline.ingest_bytes(
        (
            b"## Executive Bonus Reserve\n"
            b"The confidential CFO executive bonus reserve pool is $4.2M for Finance leadership.\n"
        ),
        "finance_confidential_2026.txt",
        workspace_id="default",
        allowed_roles=["Finance"],
        version="2026.1",
        effective_date="2026-01-01",
        status="active",
    )
    return pipeline


def test_direct_lookup_happy_path(
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    _seed_phase3_corpus(fake_embedder, memory_vector_store, memory_repository)
    retriever = RecordingRetriever(
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        reranker=fake_reranker,
    )
    llm = ScriptedAgentLLM(
        route_json={"route": "direct_lookup", "sub_queries": ["domestic meal cap"]},
        answer_text="The domestic meal cap is $75 per day [expense_policy_2025.txt, p. 1].",
        verify_json={
            "supported": True,
            "abstain": False,
            "authoritative_source": "expense_policy_2025.txt",
            "conflicts": [],
        },
    )
    orchestrator = AgenticOrchestrator(retriever=retriever, llm_client=llm)

    resp = orchestrator.run(
        "What is the daily domestic meal cap?",
        filters=RetrievalFilter(workspace_id="default", role="All", include_archived=False),
    )

    assert resp.route == "direct_lookup"
    assert resp.abstained is False
    assert resp.trace.verification_passed is True
    assert resp.trace.retrieval_mode == "hybrid"
    assert resp.trace.retry_count == 0
    assert resp.authoritative_source == "expense_policy_2025.txt"
    assert len(resp.citations) == 1
    assert resp.citations[0].filename == "expense_policy_2025.txt"
    assert resp.conflicts == []


def test_multi_doc_compare_detects_conflict_and_resolves_authority(
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    _seed_phase3_corpus(fake_embedder, memory_vector_store, memory_repository)
    retriever = RecordingRetriever(
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        reranker=fake_reranker,
    )
    # Intentionally have LLM name the older archived doc as authoritative_doc to confirm
    # deterministic authority resolution ("active" > "archived", newer effective_date) overrides it.
    llm = ScriptedAgentLLM(
        route_json={
            "route": "multi_doc_compare",
            "sub_queries": [
                "annual vacation leave 2024 handbook",
                "annual vacation leave 2026 HR policy",
            ],
        },
        answer_text=(
            "The 2024 handbook granted 20 days [employee_handbook_2024.txt, p. 1], "
            "while the 2026 HR leave policy grants 24 days [hr_leave_policy_2026.txt, p. 1]."
        ),
        verify_json={
            "supported": True,
            "abstain": False,
            "authoritative_source": "employee_handbook_2024.txt",
            "conflicts": [
                {
                    "topic": "Annual paid vacation leave",
                    "doc_a": "employee_handbook_2024.txt",
                    "value_a": "20 days",
                    "doc_b": "hr_leave_policy_2026.txt",
                    "value_b": "24 days",
                    "authoritative_doc": "employee_handbook_2024.txt",
                    "resolution_reason": "LLM guessed older doc",
                }
            ],
        },
    )
    orchestrator = AgenticOrchestrator(retriever=retriever, llm_client=llm)

    resp = orchestrator.run(
        "Compare annual vacation leave in the 2024 handbook vs 2026 HR policy.",
        filters=RetrievalFilter(workspace_id="default", role="All", include_archived=True),
    )

    assert resp.route == "multi_doc_compare"
    assert resp.abstained is False
    assert resp.trace.retrieval_mode == "hybrid_rerank"
    assert len(resp.trace.sub_queries) == 2
    assert len(resp.conflicts) == 1
    conflict = resp.conflicts[0]
    assert conflict.authoritative_doc == "hr_leave_policy_2026.txt"
    assert "active" in conflict.resolution_reason
    assert "2026-01-01" in conflict.resolution_reason
    assert resp.authoritative_source == "hr_leave_policy_2026.txt"
    assert {c.filename for c in resp.citations} == {
        "employee_handbook_2024.txt",
        "hr_leave_policy_2026.txt",
    }


def test_version_diff_includes_archived_while_preserving_rbac(
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    _seed_phase3_corpus(fake_embedder, memory_vector_store, memory_repository)
    retriever = RecordingRetriever(
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        reranker=fake_reranker,
    )
    llm = ScriptedAgentLLM(
        route_json={
            "route": "version_diff",
            "sub_queries": [
                "vacation carryover deadline 2024 archived",
                "vacation carryover deadline 2026 active",
            ],
        },
        answer_text=(
            "Carryover increased from 5 days by March 31 [employee_handbook_2024.txt, p. 1] "
            "to 8 days by June 30 [hr_leave_policy_2026.txt, p. 1]."
        ),
        verify_json={
            "supported": True,
            "abstain": False,
            "authoritative_source": "hr_leave_policy_2026.txt",
            "conflicts": [],
        },
    )
    orchestrator = AgenticOrchestrator(retriever=retriever, llm_client=llm)

    # Caller passes include_archived=False and role="HR": version_diff must retrieve both
    # active and archived versions while strictly keeping role="HR" and workspace_id="default".
    resp = orchestrator.run(
        "How did the vacation carryover deadline change from 2024 to 2026?",
        filters=RetrievalFilter(workspace_id="default", role="HR", include_archived=False),
    )

    assert resp.route == "version_diff"
    assert resp.abstained is False
    retrieved_statuses = {c.status for c in resp.retrieved_chunks}
    assert {"active", "archived"}.issubset(retrieved_statuses)
    assert all(
        call["filters"].role == "HR" and call["filters"].include_archived is True  # type: ignore[union-attr]
        for call in retriever.calls
    )
    assert all(c.filename != "finance_confidential_2026.txt" for c in resp.retrieved_chunks)


def test_bounded_self_correction_stops_after_max_retries_without_infinite_loop(
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    _seed_phase3_corpus(fake_embedder, memory_vector_store, memory_repository)
    retriever = RecordingRetriever(
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        reranker=fake_reranker,
        force_empty_attempts=10,  # Always empty -> forces full retry exhaustion
    )
    llm = ScriptedAgentLLM(
        route_json={"route": "direct_lookup", "sub_queries": ["401k employer match"]},
        rewrite_text="401k retirement contribution match percentage",
    )
    orchestrator = AgenticOrchestrator(
        retriever=retriever,
        llm_client=llm,
        default_max_retries=2,
    )

    resp = orchestrator.run(
        "What is the 401(k) employer match percentage?",
        filters=RetrievalFilter(workspace_id="default", role="All", include_archived=True),
        max_retries=2,
    )

    assert resp.abstained is True
    assert resp.trace.retry_count == 2
    assert resp.trace.verification_passed is False
    assert len(retriever.calls) == 3  # Initial attempt + 2 bounded retries
    assert llm.calls.count("rewrite") == 2


def test_bounded_self_correction_recovers_after_rewrite_retry(
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    _seed_phase3_corpus(fake_embedder, memory_vector_store, memory_repository)
    retriever = RecordingRetriever(
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        reranker=fake_reranker,
        force_empty_attempts=1,  # Attempt 0 empty, retry 1 succeeds
    )
    llm = ScriptedAgentLLM(
        route_json={"route": "direct_lookup", "sub_queries": ["meal cap"]},
        rewrite_text="domestic meals capped at $75 per day travel",
        answer_text="Domestic meals are capped at $75 per day [expense_policy_2025.txt, p. 1].",
        verify_json={
            "supported": True,
            "abstain": False,
            "authoritative_source": "expense_policy_2025.txt",
            "conflicts": [],
        },
    )
    orchestrator = AgenticOrchestrator(retriever=retriever, llm_client=llm)

    resp = orchestrator.run("What is the domestic meal cap?", max_retries=2)

    assert resp.abstained is False
    assert resp.trace.retry_count == 1
    assert resp.trace.verification_passed is True
    assert len(retriever.calls) == 2


def test_early_abstain_route_skips_retrieval(
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
) -> None:
    retriever = RecordingRetriever(
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        reranker=fake_reranker,
    )
    llm = ScriptedAgentLLM(
        route_json={"route": "abstain", "sub_queries": [], "reason": "Out of scope weather query."}
    )
    orchestrator = AgenticOrchestrator(retriever=retriever, llm_client=llm)

    resp = orchestrator.run("What is the weather in Tokyo right now?")

    assert resp.route == "abstain"
    assert resp.abstained is True
    assert resp.trace.retrieved_chunk_count == 0
    assert retriever.calls == []


def test_rbac_isolation_enforced_across_initial_and_retry_loops(
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    _seed_phase3_corpus(fake_embedder, memory_vector_store, memory_repository)
    retriever = RecordingRetriever(
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        reranker=fake_reranker,
    )
    llm = ScriptedAgentLLM(
        route_json={"route": "direct_lookup", "sub_queries": ["CFO executive bonus reserve $4.2M"]},
        rewrite_text="confidential CFO executive bonus reserve pool $4.2M Finance",
        answer_text="CFO bonus reserve is $4.2M [finance_confidential_2026.txt, p. 1].",
        verify_json={
            "supported": True,
            "abstain": False,
            "authoritative_source": "finance_confidential_2026.txt",
            "conflicts": [],
        },
    )
    orchestrator = AgenticOrchestrator(retriever=retriever, llm_client=llm)

    # HR role must NEVER see Finance-only chunks across initial attempt OR rewrite retries.
    hr_resp = orchestrator.run(
        "What is the confidential CFO executive bonus reserve pool $4.2M?",
        filters=RetrievalFilter(workspace_id="default", role="HR", include_archived=True),
        max_retries=2,
    )
    assert hr_resp.abstained is True
    assert all(
        chunk.filename != "finance_confidential_2026.txt"
        for chunk in hr_resp.retrieved_chunks
    )
    assert all(
        call["filters"].role == "HR"  # type: ignore[union-attr]
        for call in retriever.calls
    )

    # Admin role retrieves Finance-only document and answers cleanly.
    admin_resp = orchestrator.run(
        "What is the confidential CFO executive bonus reserve pool $4.2M?",
        filters=RetrievalFilter(workspace_id="default", role="Admin", include_archived=True),
        max_retries=2,
    )
    assert admin_resp.abstained is False
    assert admin_resp.authoritative_source == "finance_confidential_2026.txt"
    assert any(
        chunk.filename == "finance_confidential_2026.txt"
        for chunk in admin_resp.retrieved_chunks
    )


def test_query_router_falls_back_deterministically_on_invalid_llm_output() -> None:
    class BrokenRouterLLM:
        def generate(self, *, system_prompt: str, user_prompt: str) -> str:
            return "not-valid-json-at-all"

    router = QueryRouter(llm_client=BrokenRouterLLM())
    decision = router.route("How did the annual leave carryover deadline change from 2024 to 2026?")
    assert decision.route == "version_diff"
    assert len(decision.sub_queries) >= 2


def test_agent_query_api_endpoint_contract_and_baseline_compatibility(
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    _seed_phase3_corpus(fake_embedder, memory_vector_store, memory_repository)
    scripted_llm = ScriptedAgentLLM(
        route_json={"route": "direct_lookup", "sub_queries": ["domestic meals $75"]},
        answer_text="Domestic meals are capped at $75 per day [expense_policy_2025.txt, p. 1].",
        verify_json={
            "supported": True,
            "abstain": False,
            "authoritative_source": "expense_policy_2025.txt",
            "conflicts": [],
        },
    )
    test_app = create_app(
        settings=test_settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=memory_repository,
        reranker=fake_reranker,
        llm_client=scripted_llm,
    )

    with TestClient(test_app) as client:
        # Phase 3 agentic endpoint
        agent_resp = client.post(
            "/api/v1/agent/query",
            json={
                "question": "What is the daily domestic meal cap?",
                "role": "All",
                "workspace_id": "default",
                "include_archived": False,
                "top_k": 5,
                "max_retries": 2,
            },
        )
        assert agent_resp.status_code == 200
        body = agent_resp.json()
        assert body["route"] == "direct_lookup"
        assert body["abstained"] is False
        assert body["authoritative_source"] == "expense_policy_2025.txt"
        assert body["trace"]["verification_passed"] is True
        assert body["trace"]["retry_count"] == 0
        assert isinstance(body["conflicts"], list)
        assert len(body["citations"]) == 1

        # Existing Phase 1/2 fast baseline endpoint remains intact
        baseline_resp = client.post(
            "/api/v1/query",
            json={
                "question": "What is the daily domestic meal cap?",
                "role": "All",
                "workspace_id": "default",
                "retrieval_mode": "hybrid_rerank",
            },
        )
        assert baseline_resp.status_code == 200
        assert "expense_policy_2025.txt" in baseline_resp.json()["answer"]


def test_agent_query_endpoint_returns_503_when_gemini_key_missing(
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    _seed_phase3_corpus(fake_embedder, memory_vector_store, memory_repository)
    test_app = create_app(
        settings=test_settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=memory_repository,
        reranker=fake_reranker,
        llm_client=GeminiClient(api_key=None, model="gemini-2.5-flash"),
    )

    with TestClient(test_app) as client:
        resp = client.post(
            "/api/v1/agent/query",
            json={"question": "What is the daily domestic meal cap?"},
        )
        assert resp.status_code == 503
        assert "GEMINI_API_KEY" in resp.json()["detail"]


def test_empty_subqueries_guard(
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
) -> None:
    """Confirm type compatibility with Sequence-based helpers."""
    chunks: Sequence[RetrievedChunk] = memory_vector_store.fetch_chunks()
    assert list(chunks) == []
