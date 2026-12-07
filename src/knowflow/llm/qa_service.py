"""Grounded Q&A service combining pre-filtered hybrid retrieval with citation-enforced synthesis."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence

from pydantic import BaseModel, Field

from knowflow.core.logging import get_logger
from knowflow.llm.gemini_client import LLMClient
from knowflow.retrieval.embedder import Embedder
from knowflow.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode
from knowflow.retrieval.vector_store import RetrievalFilter, RetrievedChunk, VectorStore

logger = get_logger(__name__)

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient evidence: the indexed documents do not contain enough information "
    "to answer this question."
)

GROUNDED_SYSTEM_PROMPT = """\
You are KnowFlow AI, an enterprise document intelligence assistant.
Answer the user's question strictly using the provided context excerpts.

Rules:
1. Rely ONLY on facts explicitly stated in the provided context. Do not use outside knowledge.
2. Cite every factual claim inline using the exact format [filename, p. X], \
for example [hr_leave_policy_2026.txt, p. 1].
3. If different documents contain conflicting or updated policies, mention both with their \
inline citations and clearly identify the more recent effective policy when stated.
4. If the provided context does not contain enough information to answer the question, respond \
explicitly that there is insufficient evidence in the provided documents and do not guess.
"""

_CITATION_PATTERN = re.compile(
    r"\[([^\]\[,]+?),\s*(?:p\.?|page)\s*(\d+)\]",
    re.IGNORECASE,
)


class Citation(BaseModel):
    """A verified citation linking an answer reference to a retrieved chunk."""

    filename: str
    page_number: int = Field(ge=1)
    section_heading: str | None = None
    chunk_id: str


class QueryResponse(BaseModel):
    """Typed response returned by the grounded Q&A service."""

    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    latency_ms: float = Field(ge=0.0)
    retrieval_mode: RetrievalMode = "dense"


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with source and governance metadata headers."""
    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        meta_parts: list[str] = []
        if chunk.section_heading:
            meta_parts.append(f"Section: {chunk.section_heading}")
        if chunk.version:
            meta_parts.append(f"Version: {chunk.version}")
        if chunk.effective_date:
            meta_parts.append(f"Effective: {chunk.effective_date}")
        if chunk.status != "active":
            meta_parts.append(f"Status: {chunk.status}")

        meta_suffix = f" | {' | '.join(meta_parts)}" if meta_parts else ""
        header = f"[Source {index}: {chunk.filename}, p. {chunk.page_number}{meta_suffix}]"
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Build the grounded user prompt combining formatted context and the question."""
    context = format_context(chunks)
    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Provide a concise, grounded answer with inline [filename, p. X] citations."
    )


def extract_citations(answer: str, chunks: Sequence[RetrievedChunk]) -> list[Citation]:
    """Extract inline [filename, p. X] citations verified against retrieved chunks."""
    chunk_lookup: dict[tuple[str, int], RetrievedChunk] = {}
    for chunk in chunks:
        key = (chunk.filename.lower(), chunk.page_number)
        if key not in chunk_lookup:
            chunk_lookup[key] = chunk

    seen: set[tuple[str, int]] = set()
    citations: list[Citation] = []
    for filename_raw, page_raw in _CITATION_PATTERN.findall(answer):
        key = (filename_raw.strip().lower(), int(page_raw))
        if key in seen or key not in chunk_lookup:
            continue
        seen.add(key)
        matched = chunk_lookup[key]
        citations.append(
            Citation(
                filename=matched.filename,
                page_number=matched.page_number,
                section_heading=matched.section_heading,
                chunk_id=matched.chunk_id,
            )
        )
    return citations


class QAService:
    """Executes pre-filtered retrieve-then-synthesize grounded Q&A."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: VectorStore,
        llm_client: LLMClient,
        retriever: HybridRetriever | None = None,
        default_top_k: int = 5,
        default_retrieval_mode: RetrievalMode = "dense",
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.retriever = retriever or HybridRetriever(
            embedder=embedder,
            vector_store=vector_store,
        )
        self.default_top_k = default_top_k
        self.default_retrieval_mode: RetrievalMode = default_retrieval_mode

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        retrieval_mode: RetrievalMode | None = None,
        filters: RetrievalFilter | None = None,
    ) -> QueryResponse:
        """Retrieve relevant pre-filtered chunks and synthesize a grounded, cited answer."""
        start = time.perf_counter()
        k = top_k if top_k is not None else self.default_top_k
        mode: RetrievalMode = retrieval_mode or self.default_retrieval_mode

        retrieved_chunks = self.retriever.retrieve(
            question,
            top_k=k,
            mode=mode,
            filters=filters,
        )

        if not retrieved_chunks:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return QueryResponse(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                citations=[],
                retrieved_chunks=[],
                latency_ms=latency_ms,
                retrieval_mode=mode,
            )

        user_prompt = build_user_prompt(question, retrieved_chunks)
        answer_text = self.llm_client.generate(
            system_prompt=GROUNDED_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        citations = extract_citations(answer_text, retrieved_chunks)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        logger.info(
            "Answered query",
            extra={
                "top_k": k,
                "retrieval_mode": mode,
                "retrieved_chunks": len(retrieved_chunks),
                "citations": len(citations),
                "latency_ms": latency_ms,
            },
        )
        return QueryResponse(
            answer=answer_text,
            citations=citations,
            retrieved_chunks=retrieved_chunks,
            latency_ms=latency_ms,
            retrieval_mode=mode,
        )
