"""Unified pre-filtered retriever supporting dense, BM25, RRF hybrid, and reranked modes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from knowflow.retrieval.bm25_index import BM25Index
from knowflow.retrieval.embedder import Embedder
from knowflow.retrieval.reranker import LocalCrossEncoderReranker, Reranker
from knowflow.retrieval.vector_store import RetrievalFilter, RetrievedChunk, VectorStore

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
VALID_RETRIEVAL_MODES: frozenset[str] = frozenset({"dense", "bm25", "hybrid", "hybrid_rerank"})


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked chunk lists using Reciprocal Rank Fusion (1 / (k + rank))."""
    if k <= 0:
        raise ValueError("RRF constant k must be positive")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, RetrievedChunk] = {}

    for ranked in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, chunk in enumerate(ranked, start=1):
            if chunk.chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk.chunk_id)
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (1.0 / (k + rank))
            if chunk.chunk_id not in chunks_by_id:
                chunks_by_id[chunk.chunk_id] = chunk

    fused = [
        chunks_by_id[chunk_id].model_copy(update={"score": round(score, 8)})
        for chunk_id, score in scores.items()
    ]
    fused.sort(key=lambda item: (item.score, item.chunk_id), reverse=True)
    return fused[:top_k] if top_k is not None else fused


class HybridRetriever:
    """Unified retriever enforcing strict pre-filters across dense, BM25, RRF, and reranking."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25_index: BM25Index | None = None,
        reranker: Reranker | None = None,
        rrf_k: int = 60,
        candidate_multiplier: int = 3,
        min_candidates: int = 15,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_index = bm25_index or BM25Index()
        self.reranker = reranker or LocalCrossEncoderReranker()
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier
        self.min_candidates = min_candidates

    def _candidate_pool_size(self, top_k: int) -> int:
        return max(top_k * self.candidate_multiplier, self.min_candidates)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rerank",
        filters: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve pre-filtered chunks using the requested retrieval strategy."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if mode not in VALID_RETRIEVAL_MODES:
            valid = ", ".join(sorted(VALID_RETRIEVAL_MODES))
            raise ValueError(f"Unsupported retrieval mode '{mode}'. Choose from: {valid}.")

        active_filter = filters or RetrievalFilter()

        if mode == "dense":
            query_vector = self.embedder.embed_query(query)
            return self.vector_store.search(query_vector, top_k=top_k, filters=active_filter)

        if mode == "bm25":
            return self.bm25_index.search(
                query,
                self.vector_store,
                top_k=top_k,
                filters=active_filter,
            )

        candidate_k = self._candidate_pool_size(top_k)
        query_vector = self.embedder.embed_query(query)
        dense_candidates = self.vector_store.search(
            query_vector,
            top_k=candidate_k,
            filters=active_filter,
        )
        bm25_candidates = self.bm25_index.search(
            query,
            self.vector_store,
            top_k=candidate_k,
            filters=active_filter,
        )

        if mode == "hybrid":
            return reciprocal_rank_fusion(
                [dense_candidates, bm25_candidates],
                k=self.rrf_k,
                top_k=top_k,
            )

        fused_candidates = reciprocal_rank_fusion(
            [dense_candidates, bm25_candidates],
            k=self.rrf_k,
            top_k=candidate_k,
        )
        return self.reranker.rerank(query, fused_candidates, top_k=top_k)
