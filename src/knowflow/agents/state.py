"""Typed schemas and LangGraph state definitions for the Phase 3 agentic orchestrator."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

from knowflow.llm.qa_service import Citation
from knowflow.retrieval.hybrid_retriever import RetrievalMode
from knowflow.retrieval.vector_store import RetrievalFilter, RetrievedChunk

QueryRoute = Literal["direct_lookup", "multi_doc_compare", "version_diff", "abstain"]
VALID_QUERY_ROUTES: frozenset[str] = frozenset(
    {"direct_lookup", "multi_doc_compare", "version_diff", "abstain"}
)

OutputFormat = Literal[
    "narrative",
    "comparison_matrix",
    "version_changelog",
    "compliance_checklist",
]
VALID_OUTPUT_FORMATS: frozenset[str] = frozenset(
    {"narrative", "comparison_matrix", "version_changelog", "compliance_checklist"}
)


class RouteDecision(BaseModel):
    """Structured output of the query router and decomposer."""

    route: QueryRoute
    sub_queries: list[str] = Field(default_factory=list)
    reason: str = ""


class ConflictItem(BaseModel):
    """A detected contradiction between two policy documents with authority resolution."""

    topic: str
    doc_a: str
    value_a: str
    doc_b: str
    value_b: str
    authoritative_doc: str
    resolution_reason: str


class AgentTrace(BaseModel):
    """Execution trace summarizing routing, retries, retrieval, and verification."""

    route: QueryRoute
    sub_queries: list[str] = Field(default_factory=list)
    retry_count: int = Field(default=0, ge=0)
    retrieval_mode: RetrievalMode = "hybrid"
    retrieved_chunk_count: int = Field(default=0, ge=0)
    verification_passed: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)


class AgenticQueryResponse(BaseModel):
    """Typed response returned by the Phase 3/4 LangGraph agentic orchestrator."""

    answer: str
    route: QueryRoute
    output_format: OutputFormat = "narrative"
    structured_payload: dict[str, Any] | None = None
    citations: list[Citation] = Field(default_factory=list)
    conflicts: list[ConflictItem] = Field(default_factory=list)
    authoritative_source: str | None = None
    abstained: bool = False
    trace: AgentTrace
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)


class AgentGraphState(TypedDict, total=False):
    """Mutable state threaded through LangGraph nodes."""

    question: str
    active_query: str
    filters: RetrievalFilter
    top_k: int
    max_retries: int
    output_format: OutputFormat

    route: QueryRoute
    sub_queries: list[str]
    retrieval_mode: RetrievalMode
    retrieved_chunks: list[RetrievedChunk]
    evidence_sufficient: bool
    retry_count: int

    answer: str
    structured_payload: dict[str, Any] | None
    citations: list[Citation]
    conflicts: list[ConflictItem]
    authoritative_source: str | None
    verification_passed: bool
    abstained: bool
    abstain_reason: str
