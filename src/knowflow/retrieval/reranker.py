"""Reranker protocol and lazy-loaded local CrossEncoder reranker."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from knowflow.core.logging import get_logger
from knowflow.retrieval.vector_store import RetrievedChunk

logger = get_logger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@runtime_checkable
class Reranker(Protocol):
    """Interface for reranking candidate chunks against a query."""

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        ...


class LocalCrossEncoderReranker:
    """Lazy-loaded sentence-transformers CrossEncoder for local CPU reranking."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        self.model_name = model_name
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is None:
            logger.info(
                "Loading cross-encoder reranker model",
                extra={"reranker_model": self.model_name},
            )
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not chunks:
            return []

        model = self._load_model()
        pairs = [(query, chunk.text) for chunk in chunks]
        raw_scores = model.predict(pairs)

        scored = [
            chunk.model_copy(update={"score": float(score)})
            for chunk, score in zip(chunks, raw_scores, strict=True)
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]
