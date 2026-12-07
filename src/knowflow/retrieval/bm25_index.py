"""Lightweight pre-filtered BM25 keyword search over indexed chunks."""

from __future__ import annotations

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from knowflow.retrieval.vector_store import RetrievalFilter, RetrievedChunk, VectorStore

_BM25_TOKEN_RE = re.compile(r"[a-z0-9$]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text into normalized lowercase lexical terms for BM25."""
    return _BM25_TOKEN_RE.findall(text.lower())


class BM25Index:
    """Stateless BM25Okapi scorer honoring strict RBAC/workspace/status pre-filters."""

    def search_chunks(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
        filters: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Filter chunks first, then score and return top_k matches with BM25Okapi."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        filtered: list[RetrievedChunk] = []
        for chunk in chunks:
            if filters is not None and not filters.matches(
                workspace_id=chunk.workspace_id,
                allowed_roles=chunk.allowed_roles,
                status=chunk.status,
            ):
                continue
            filtered.append(chunk)

        if not filtered:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return [chunk.model_copy(update={"score": 0.0}) for chunk in filtered[:top_k]]

        corpus_tokens = [
            tokenize_for_bm25(f"{chunk.section_heading or ''} {chunk.text}")
            for chunk in filtered
        ]
        bm25 = BM25Okapi(corpus_tokens)
        raw_scores = bm25.get_scores(query_tokens)

        query_set = set(query_tokens)
        scored: list[tuple[float, int, RetrievedChunk]] = []
        for chunk, tokens, score in zip(filtered, corpus_tokens, raw_scores, strict=True):
            overlap = len(query_set & set(tokens))
            scored.append((float(score), overlap, chunk))

        # Rank by BM25 score; break ties and small-corpus negative IDF via lexical overlap.
        scored.sort(key=lambda item: (item[0], item[1], -item[2].chunk_index), reverse=True)

        return [
            chunk.model_copy(update={"score": round(score, 6)})
            for score, _overlap, chunk in scored[:top_k]
        ]

    def search(
        self,
        query: str,
        vector_store: VectorStore,
        *,
        top_k: int = 5,
        filters: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Fetch pre-filtered chunks from vector_store and rank with BM25."""
        candidates = vector_store.fetch_chunks(filters=filters)
        return self.search_chunks(query, candidates, top_k=top_k, filters=filters)
