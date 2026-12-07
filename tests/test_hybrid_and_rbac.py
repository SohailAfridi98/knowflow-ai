"""Offline tests for RRF math, BM25, reranker laziness, hybrid modes, and RBAC pre-filtering."""

from __future__ import annotations

import pytest

from knowflow.database.repository import DocumentRepository
from knowflow.ingestion.chunker import TextChunker
from knowflow.ingestion.pipeline import IngestionPipeline
from knowflow.retrieval.bm25_index import BM25Index
from knowflow.retrieval.hybrid_retriever import (
    HybridRetriever,
    RetrievalMode,
    reciprocal_rank_fusion,
)
from knowflow.retrieval.reranker import LocalCrossEncoderReranker
from knowflow.retrieval.vector_store import QdrantVectorStore, RetrievalFilter, RetrievedChunk
from tests.conftest import DeterministicFakeEmbedder, DeterministicFakeReranker


def _chunk(chunk_id: str, filename: str, text: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=f"doc-{filename}",
        filename=filename,
        page_number=1,
        section_heading="Section",
        chunk_index=0,
        text=text,
        score=score,
    )


def test_local_cross_encoder_reranker_is_lazy_on_init() -> None:
    reranker = LocalCrossEncoderReranker()
    assert reranker._model is None
    assert reranker.rerank("anything", [], top_k=5) == []
    assert reranker._model is None


def test_reciprocal_rank_fusion_math_and_ordering() -> None:
    c1 = _chunk("c1", "a.txt", "chunk one")
    c2 = _chunk("c2", "b.txt", "chunk two")
    c3 = _chunk("c3", "c.txt", "chunk three")

    dense_list = [c1, c2]  # c1 rank 1, c2 rank 2
    bm25_list = [c2, c3]  # c2 rank 1, c3 rank 2

    fused = reciprocal_rank_fusion([dense_list, bm25_list], k=60)

    # c2 appears in both lists: 1/(60+2) + 1/(60+1)
    expected_c2 = round(1.0 / 62 + 1.0 / 61, 8)
    expected_c1 = round(1.0 / 61, 8)
    expected_c3 = round(1.0 / 62, 8)

    assert [c.chunk_id for c in fused] == ["c2", "c1", "c3"]
    assert fused[0].score == pytest.approx(expected_c2)
    assert fused[1].score == pytest.approx(expected_c1)
    assert fused[2].score == pytest.approx(expected_c3)


def _seed_governed_corpus(
    embedder: DeterministicFakeEmbedder,
    vector_store: QdrantVectorStore,
    repository: DocumentRepository,
) -> tuple[IngestionPipeline, dict[str, str]]:
    pipeline = IngestionPipeline(
        embedder=embedder,
        vector_store=vector_store,
        chunker=TextChunker(chunk_size=150, chunk_overlap=20),
        repository=repository,
    )
    doc_ids: dict[str, str] = {}

    res_fin = pipeline.ingest_bytes(
        b"## Executive Compensation\nCFO executive bonus pool budget is $2.5M confidential.",
        "finance_only_2026.txt",
        workspace_id="default",
        allowed_roles=["Finance"],
        version="2026.1",
        effective_date="2026-01-01",
        status="active",
    )
    doc_ids["finance"] = res_fin.doc_id

    res_hr = pipeline.ingest_bytes(
        b"## HR Leave Policy\nFull-time employees get 24 days annual vacation leave in 2026.",
        "hr_leave_2026.txt",
        workspace_id="default",
        allowed_roles=["HR"],
        version="2026.1",
        effective_date="2026-01-01",
        status="active",
    )
    doc_ids["hr"] = res_hr.doc_id

    res_all = pipeline.ingest_bytes(
        b"## General Handbook\nOffice hours are 9:00 AM to 5:00 PM local time.",
        "general_handbook_2026.txt",
        workspace_id="default",
        allowed_roles=["All"],
        version="2026.1",
        effective_date="2026-01-01",
        status="active",
    )
    doc_ids["all"] = res_all.doc_id

    res_arch = pipeline.ingest_bytes(
        b"## Legacy Leave\nArchived 2024 policy provided 20 days annual vacation leave.",
        "legacy_handbook_2024.txt",
        workspace_id="default",
        allowed_roles=["All"],
        version="2024.1",
        effective_date="2024-01-01",
        status="archived",
    )
    doc_ids["archived"] = res_arch.doc_id

    res_other_ws = pipeline.ingest_bytes(
        b"## Engineering Runbook\nCFO executive bonus pool incident runbook in workspace eng.",
        "eng_runbook.txt",
        workspace_id="engineering",
        allowed_roles=["All"],
        version="1.0",
        status="active",
    )
    doc_ids["other_ws"] = res_other_ws.doc_id

    return pipeline, doc_ids


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "hybrid_rerank"])
def test_rbac_pre_filtering_isolates_finance_docs_from_hr_across_all_modes(
    mode: RetrievalMode,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    _seed_governed_corpus(fake_embedder, memory_vector_store, memory_repository)
    retriever = HybridRetriever(
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        bm25_index=BM25Index(),
        reranker=fake_reranker,
    )

    # HR role querying exact terms from Finance-only document must receive ZERO Finance chunks.
    hr_filter = RetrievalFilter(workspace_id="default", role="HR", include_archived=True)
    hr_hits = retriever.retrieve(
        "CFO executive bonus pool budget $2.5M confidential",
        top_k=5,
        mode=mode,
        filters=hr_filter,
    )
    assert all(chunk.filename != "finance_only_2026.txt" for chunk in hr_hits)
    assert all(chunk.workspace_id == "default" for chunk in hr_hits)
    assert all("HR" in chunk.allowed_roles or "All" in chunk.allowed_roles for chunk in hr_hits)

    # Admin role sees Finance-only document cleanly in the same workspace.
    admin_filter = RetrievalFilter(workspace_id="default", role="Admin", include_archived=True)
    admin_hits = retriever.retrieve(
        "CFO executive bonus pool budget $2.5M confidential",
        top_k=5,
        mode=mode,
        filters=admin_filter,
    )
    assert any(chunk.filename == "finance_only_2026.txt" for chunk in admin_hits)
    assert all(chunk.workspace_id == "default" for chunk in admin_hits)

    if mode == "hybrid_rerank":
        assert fake_reranker.calls >= 2


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "hybrid_rerank"])
def test_archived_status_pre_filtering_across_all_modes(
    mode: RetrievalMode,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    _seed_governed_corpus(fake_embedder, memory_vector_store, memory_repository)
    retriever = HybridRetriever(
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        bm25_index=BM25Index(),
        reranker=fake_reranker,
    )

    active_only = RetrievalFilter(workspace_id="default", role="Admin", include_archived=False)
    hits_active = retriever.retrieve(
        "Archived 2024 policy 20 days annual vacation leave",
        top_k=5,
        mode=mode,
        filters=active_only,
    )
    assert all(chunk.status == "active" for chunk in hits_active)
    assert all(chunk.filename != "legacy_handbook_2024.txt" for chunk in hits_active)

    with_archived = RetrievalFilter(workspace_id="default", role="Admin", include_archived=True)
    hits_all = retriever.retrieve(
        "Archived 2024 policy 20 days annual vacation leave",
        top_k=5,
        mode=mode,
        filters=with_archived,
    )
    assert any(chunk.filename == "legacy_handbook_2024.txt" for chunk in hits_all)


def test_status_update_and_delete_stay_in_sync_between_sqlite_and_qdrant(
    fake_embedder: DeterministicFakeEmbedder,
    memory_vector_store: QdrantVectorStore,
    memory_repository: DocumentRepository,
) -> None:
    pipeline, doc_ids = _seed_governed_corpus(fake_embedder, memory_vector_store, memory_repository)
    hr_id = doc_ids["hr"]

    # Archive HR doc -> syncs to both SQLite and Qdrant payloads
    updated = pipeline.update_document_status(hr_id, "archived")
    assert updated is not None
    assert updated.status == "archived"

    active_chunks = memory_vector_store.fetch_chunks(
        filters=RetrievalFilter(workspace_id="default", role="Admin", include_archived=False)
    )
    assert all(chunk.doc_id != hr_id for chunk in active_chunks)

    # Delete HR doc -> removed from both SQLite and Qdrant
    deleted, deleted_chunks = pipeline.delete_document(hr_id)
    assert deleted is True
    assert deleted_chunks >= 1
    assert memory_repository.get_document(hr_id) is None
    assert all(doc.doc_id != hr_id for doc in memory_vector_store.list_documents())
