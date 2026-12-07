"""Offline unit tests for embedder laziness, Qdrant vector store, Gemini client, and QA service."""

import pytest

from knowflow.ingestion.chunker import Chunk
from knowflow.llm.gemini_client import GeminiClient, LLMConfigurationError
from knowflow.llm.qa_service import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    QAService,
    extract_citations,
)
from knowflow.retrieval.embedder import LocalBGEEmbedder
from knowflow.retrieval.vector_store import QdrantVectorStore, RetrievedChunk
from tests.conftest import DeterministicFakeEmbedder, FakeLLMClient


def test_local_bge_embedder_is_lazy_on_init() -> None:
    embedder = LocalBGEEmbedder()
    assert embedder.dimension == 384
    assert embedder._model is None


def test_qdrant_memory_upsert_search_list_and_delete(
    fake_embedder: DeterministicFakeEmbedder,
    memory_vector_store: QdrantVectorStore,
) -> None:
    chunks = [
        Chunk(
            chunk_id="11111111-1111-5111-8111-111111111111",
            doc_id="doc-leave",
            filename="hr_leave_policy_2026.txt",
            page_number=1,
            section_heading="1. Annual Paid Vacation",
            chunk_index=0,
            text="Employees receive 24 days of annual paid vacation leave in 2026.",
        ),
        Chunk(
            chunk_id="22222222-2222-5222-8222-222222222222",
            doc_id="doc-expense",
            filename="expense_policy_2025.txt",
            page_number=2,
            section_heading="2. Lodging Limits",
            chunk_index=0,
            text="Hotel rates are capped at $350 per night in Tier-1 cities like London.",
        ),
    ]
    vectors = fake_embedder.embed_documents([c.text for c in chunks])
    upserted = memory_vector_store.upsert_chunks(chunks, vectors)
    assert upserted == 2

    docs = memory_vector_store.list_documents()
    assert len(docs) == 2
    assert {d.filename for d in docs} == {"hr_leave_policy_2026.txt", "expense_policy_2025.txt"}

    query_vec = fake_embedder.embed_query("Tier-1 hotel rate cap London $350")
    results = memory_vector_store.search(query_vec, top_k=2)
    assert len(results) == 2
    assert results[0].filename == "expense_policy_2025.txt"
    assert results[0].page_number == 2

    deleted = memory_vector_store.delete_document("doc-expense")
    assert deleted == 1
    remaining_docs = memory_vector_store.list_documents()
    assert len(remaining_docs) == 1
    assert remaining_docs[0].doc_id == "doc-leave"


def test_gemini_client_raises_clear_error_only_when_invoked_without_api_key() -> None:
    client = GeminiClient(api_key=None, model="gemini-2.5-flash")
    assert client._client is None

    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
        client.generate(system_prompt="Be concise.", user_prompt="Hello")


def test_extract_citations_only_returns_verified_retrieved_sources() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="hr_leave_policy_2026.txt",
            page_number=1,
            section_heading="1. Annual Leave",
            chunk_index=0,
            text="24 days annual leave.",
            score=0.92,
        )
    ]
    answer = (
        "Employees get 24 days [hr_leave_policy_2026.txt, p. 1]. "
        "Fake source [hallucinated.txt, p. 9] should be ignored."
    )
    citations = extract_citations(answer, chunks)

    assert len(citations) == 1
    assert citations[0].filename == "hr_leave_policy_2026.txt"
    assert citations[0].page_number == 1
    assert citations[0].chunk_id == "c1"


def test_qa_service_returns_grounded_response_with_citations(
    fake_embedder: DeterministicFakeEmbedder,
    memory_vector_store: QdrantVectorStore,
    fake_llm_client: FakeLLMClient,
) -> None:
    chunk = Chunk(
        chunk_id="33333333-3333-5333-8333-333333333333",
        doc_id="doc-leave",
        filename="hr_leave_policy_2026.txt",
        page_number=1,
        section_heading="1. Annual Leave",
        chunk_index=0,
        text="Full-time employees receive 24 days of paid annual vacation leave per year.",
    )
    memory_vector_store.upsert_chunks([chunk], fake_embedder.embed_documents([chunk.text]))

    qa_service = QAService(
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        llm_client=fake_llm_client,
        default_top_k=3,
    )
    response = qa_service.answer("How many annual vacation days do employees receive?")

    assert "[hr_leave_policy_2026.txt, p. 1]" in response.answer
    assert len(response.citations) == 1
    assert response.citations[0].filename == "hr_leave_policy_2026.txt"
    assert len(response.retrieved_chunks) == 1
    assert response.latency_ms >= 0.0
    assert len(fake_llm_client.calls) == 1
    assert "hr_leave_policy_2026.txt, p. 1" in fake_llm_client.calls[0]["user_prompt"]


def test_qa_service_handles_empty_index_without_calling_llm(
    fake_embedder: DeterministicFakeEmbedder,
    memory_vector_store: QdrantVectorStore,
    fake_llm_client: FakeLLMClient,
) -> None:
    qa_service = QAService(
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        llm_client=fake_llm_client,
    )
    response = qa_service.answer("What is the 401k match?")

    assert response.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert response.citations == []
    assert response.retrieved_chunks == []
    assert fake_llm_client.calls == []
