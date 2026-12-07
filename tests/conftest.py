"""Shared offline test doubles for embeddings, reranking, LLM generation, and in-memory stores."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator, Sequence

import pytest

from knowflow.core.config import Settings
from knowflow.database.repository import DocumentRepository
from knowflow.retrieval.vector_store import QdrantVectorStore, RetrievedChunk

_WORD_RE = re.compile(r"[a-z0-9$]+")


class DeterministicFakeEmbedder:
    """Offline hash-based embedder preserving lexical cosine similarity with zero downloads."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim
        self.embed_documents_calls: int = 0
        self.embed_query_calls: int = 0

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = _WORD_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.embed_documents_calls += 1
        return [self._encode_one(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        self.embed_query_calls += 1
        return self._encode_one(query)


class DeterministicFakeReranker:
    """Offline mock reranker scoring chunks by lexical query overlap without model downloads."""

    def __init__(self) -> None:
        self.calls: int = 0

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        self.calls += 1
        query_terms = set(_WORD_RE.findall(query.lower()))
        scored: list[RetrievedChunk] = []
        for chunk in chunks:
            doc_terms = set(_WORD_RE.findall(f"{chunk.section_heading or ''} {chunk.text}".lower()))
            overlap = len(query_terms & doc_terms) / max(len(query_terms), 1)
            combined_score = round(overlap + 0.01 * chunk.score, 6)
            scored.append(chunk.model_copy(update={"score": combined_score}))
        scored.sort(key=lambda item: (item.score, item.chunk_id), reverse=True)
        return scored[:top_k]


class FakeLLMClient:
    """Offline mock LLM client that records prompts and returns a configurable response."""

    def __init__(self, response_text: str | None = None) -> None:
        self.response_text = response_text
        self.calls: list[dict[str, str]] = []

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        if self.response_text is not None:
            return self.response_text

        match = re.search(r"\[Source 1:\s*([^,\]]+),\s*p\.\s*(\d+)", user_prompt)
        if match:
            filename, page = match.group(1).strip(), match.group(2).strip()
            return f"Based on the policy context, this is documented in [{filename}, p. {page}]."
        return "Insufficient evidence in the provided documents."


@pytest.fixture
def fake_embedder() -> DeterministicFakeEmbedder:
    return DeterministicFakeEmbedder(dim=64)


@pytest.fixture
def fake_reranker() -> DeterministicFakeReranker:
    return DeterministicFakeReranker()


@pytest.fixture
def memory_vector_store(
    fake_embedder: DeterministicFakeEmbedder,
) -> Iterator[QdrantVectorStore]:
    store = QdrantVectorStore(location=":memory:", vector_size=fake_embedder.dimension)
    yield store
    store.close()


@pytest.fixture
def memory_repository() -> Iterator[DocumentRepository]:
    repo = DocumentRepository(database_url="sqlite:///:memory:")
    yield repo
    repo.close()


@pytest.fixture
def fake_llm_client() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        _env_file=None,
        app_name="KnowFlow Test",
        app_env="testing",
        debug=False,
        qdrant_path=":memory:",
        database_url="sqlite:///:memory:",
        chunk_size=120,
        chunk_overlap=20,
        retrieval_top_k=5,
    )
