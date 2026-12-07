"""Embedding protocol and lazy-loaded local BGE embedder."""

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from knowflow.core.logging import get_logger

logger = get_logger(__name__)

_BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@runtime_checkable
class Embedder(Protocol):
    """Interface for text embedding providers."""

    @property
    def dimension(self) -> int:
        """Dimensionality of output embedding vectors."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed one or more document chunks."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        ...


class LocalBGEEmbedder:
    """Lazy-loaded sentence-transformers embedder defaulting to BAAI/bge-small-en-v1.5 (384d)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        vector_size: int = 384,
        normalize_embeddings: bool = True,
        query_instruction: str | None = None,
    ) -> None:
        self.model_name = model_name
        self._vector_size = vector_size
        self.normalize_embeddings = normalize_embeddings
        if query_instruction is not None:
            self.query_instruction = query_instruction
        elif "bge" in model_name.lower():
            self.query_instruction = _BGE_QUERY_INSTRUCTION
        else:
            self.query_instruction = ""
        self._model: Any = None

    @property
    def dimension(self) -> int:
        if self._model is not None:
            dim = self._model.get_sentence_embedding_dimension()
            if isinstance(dim, int) and dim > 0:
                return dim
        return self._vector_size

    def _load_model(self) -> Any:
        if self._model is None:
            logger.info("Loading embedding model", extra={"embedding_model": self.model_name})
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(
            list(texts),
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, query: str) -> list[float]:
        model = self._load_model()
        prefixed = f"{self.query_instruction}{query}" if self.query_instruction else query
        vector = model.encode(
            prefixed,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        return vector.tolist()
