"""LangGraph stateful agentic orchestrator with conditional routing, retries, and verification."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence
from typing import Any

from langgraph.graph import END, START, StateGraph

from knowflow.agents.query_router import QueryRouter, extract_json_object
from knowflow.agents.state import (
    AgentGraphState,
    AgenticQueryResponse,
    AgentTrace,
    ConflictItem,
    OutputFormat,
    QueryRoute,
)
from knowflow.agents.structured_outputs import StructuredOutputExtractor
from knowflow.core.logging import get_logger
from knowflow.llm.gemini_client import LLMClient, LLMConfigurationError
from knowflow.llm.qa_service import (
    GROUNDED_SYSTEM_PROMPT,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    build_user_prompt,
    extract_citations,
    format_context,
)
from knowflow.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode
from knowflow.retrieval.vector_store import RetrievalFilter, RetrievedChunk

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9$]+")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_EFFECTIVE_DATE_RE = re.compile(
    r"Effective\s+Date:\s*([A-Za-z]+\s+\d{1,2},\s+20\d{2}|20\d{2}-\d{2}-\d{2})"
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "between",
        "both",
        "by",
        "can",
        "compare",
        "conflict",
        "did",
        "do",
        "does",
        "during",
        "employee",
        "employees",
        "for",
        "from",
        "full",
        "get",
        "handbook",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "many",
        "may",
        "much",
        "must",
        "of",
        "on",
        "or",
        "per",
        "policies",
        "policy",
        "receive",
        "regarding",
        "rules",
        "sections",
        "systems",
        "than",
        "that",
        "the",
        "their",
        "they",
        "this",
        "time",
        "to",
        "under",
        "update",
        "updated",
        "versus",
        "vs",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "within",
        "work",
        "year",
    }
)

REWRITE_SYSTEM_PROMPT = """\
You are a query rewriting assistant for enterprise document search.
The previous search did not retrieve enough relevant evidence.
Rewrite the query into a concise, keyword-rich search query targeting specific enterprise policy \
terms, limits, dates, or procedures. Return ONLY the rewritten query text on a single line.
"""

VERIFICATION_SYSTEM_PROMPT = """\
You are a strict verification and contradiction-detection auditor for KnowFlow AI.
Given retrieved document excerpts, a user question, and a draft answer:
1. Verify whether every factual claim in the draft answer is strictly supported by the excerpts \
("supported": true/false).
2. Determine if the excerpts lack sufficient evidence to answer ("abstain": true/false).
3. Detect contradictions or policy changes across different documents ONLY when they are directly \
relevant to the user's question (e.g., if the user asks about annual vacation days, report ONLY \
annual leave/vacation contradictions and IGNORE unrelated discrepancies about remote work, \
stipends, or other topics that happen to appear in the same retrieved excerpts). If no \
question-relevant contradiction exists, return an empty list []. For each relevant contradiction, \
output a conflict item with topic, doc_a, value_a, doc_b, value_b, authoritative_doc, \
resolution_reason.
4. Identify the single most authoritative document filename ("authoritative_source") using \
status ("active" > "archived") and newer effective_date.

Return ONLY valid JSON:
{
  "supported": true,
  "abstain": false,
  "authoritative_source": "<filename or null>",
  "conflicts": [
    {
      "topic": "...",
      "doc_a": "...",
      "value_a": "...",
      "doc_b": "...",
      "value_b": "...",
      "authoritative_doc": "...",
      "resolution_reason": "..."
    }
  ]
}
"""

_ABSTAIN_PHRASES: tuple[str, ...] = (
    "insufficient evidence",
    "do not contain enough information",
    "cannot answer this question",
    "not mentioned in the provided",
    "no information in the provided",
    "not addressed in the provided",
)


def extract_content_terms(text: str) -> set[str]:
    """Extract meaningful domain terms from a query for evidence sufficiency checks."""
    tokens = _TOKEN_RE.findall(text.lower())
    return {t for t in tokens if t not in _STOPWORDS and (len(t) > 1 or t.isdigit())}


def _infer_effective_date(chunk: RetrievedChunk) -> str:
    """Return explicit ISO effective_date or infer YYYY-01-01 from text/filename."""
    if chunk.effective_date:
        return chunk.effective_date
    match = _EFFECTIVE_DATE_RE.search(chunk.text)
    if match:
        raw_date = match.group(1)
        year_match = _YEAR_RE.search(raw_date)
        if year_match:
            return f"{year_match.group(1)}-01-01"
    year_in_name = _YEAR_RE.search(chunk.filename)
    if year_in_name:
        return f"{year_in_name.group(1)}-01-01"
    return ""


def _authority_sort_key(chunk: RetrievedChunk) -> tuple[int, str, str, float]:
    """Deterministic authority ordering: active > archived, newer effective_date, version, score."""
    status_rank = 1 if chunk.status == "active" else 0
    date_key = _infer_effective_date(chunk)
    return (status_rank, date_key, chunk.version or "", chunk.score)


def resolve_authoritative_doc(
    doc_a: str,
    doc_b: str,
    chunks_by_filename: dict[str, RetrievedChunk],
) -> tuple[str, str]:
    """Resolve which of two documents is authoritative using status and effective_date."""
    chunk_a = chunks_by_filename.get(doc_a.lower())
    chunk_b = chunks_by_filename.get(doc_b.lower())

    if chunk_a is not None and chunk_b is not None:
        key_a = _authority_sort_key(chunk_a)
        key_b = _authority_sort_key(chunk_b)
        winner, loser = (chunk_a, chunk_b) if key_a >= key_b else (chunk_b, chunk_a)
        reasons: list[str] = []
        if winner.status != loser.status:
            reasons.append(f"status '{winner.status}' supersedes '{loser.status}'")
        win_date = _infer_effective_date(winner)
        lose_date = _infer_effective_date(loser)
        if win_date and lose_date and win_date != lose_date:
            reasons.append(f"effective date {win_date} is more recent than {lose_date}")
        if not reasons:
            reasons.append(f"{winner.filename} (v{winner.version}) takes precedence")
        return winner.filename, "; ".join(reasons)

    year_a = _YEAR_RE.search(doc_a)
    year_b = _YEAR_RE.search(doc_b)
    if year_a and year_b and year_a.group(1) != year_b.group(1):
        if year_a.group(1) > year_b.group(1):
            return doc_a, f"{doc_a} reflects a newer policy year ({year_a.group(1)})."
        return doc_b, f"{doc_b} reflects a newer policy year ({year_b.group(1)})."

    return doc_b, f"{doc_b} selected as the more recent authoritative policy."


def select_authoritative_source(chunks: Sequence[RetrievedChunk]) -> str | None:
    """Pick the single highest-authority document among retrieved chunks."""
    if not chunks:
        return None
    best = max(chunks, key=_authority_sort_key)
    return best.filename


def evaluate_chunk_sufficiency(
    question: str,
    chunks: Sequence[RetrievedChunk],
) -> bool:
    """Assess whether retrieved chunks contain sufficient topical evidence to answer."""
    if not chunks:
        return False

    content_terms = extract_content_terms(question)
    if not content_terms:
        return True

    combined_text = " ".join(f"{c.section_heading or ''} {c.text}" for c in chunks).lower()
    chunk_tokens = set(_TOKEN_RE.findall(combined_text))
    matched_terms = {
        term
        for term in content_terms
        if term in chunk_tokens
        or (len(term) >= 3 and any(tok.startswith(term) for tok in chunk_tokens))
    }

    min_required = max(1, math.ceil(len(content_terms) * 0.5))
    return len(matched_terms) >= min_required


def _merge_subquery_chunks(
    per_query_results: Sequence[Sequence[RetrievedChunk]],
    *,
    top_k: int,
) -> list[RetrievedChunk]:
    """Deduplicate multi-subquery results while preserving multi-document coverage."""
    best_by_id: dict[str, RetrievedChunk] = {}
    for result_list in per_query_results:
        for chunk in result_list:
            existing = best_by_id.get(chunk.chunk_id)
            if existing is None or chunk.score > existing.score:
                best_by_id[chunk.chunk_id] = chunk

    ordered = sorted(best_by_id.values(), key=lambda c: (c.score, c.chunk_id), reverse=True)
    if len(ordered) <= top_k:
        return ordered

    # Preserve at least one top chunk per distinct document before filling remaining slots.
    selected: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    seen_docs: set[str] = set()

    for chunk in ordered:
        if chunk.doc_id not in seen_docs and len(selected) < top_k:
            selected.append(chunk)
            seen_ids.add(chunk.chunk_id)
            seen_docs.add(chunk.doc_id)

    for chunk in ordered:
        if chunk.chunk_id not in seen_ids and len(selected) < top_k:
            selected.append(chunk)
            seen_ids.add(chunk.chunk_id)

    return selected


class AgenticOrchestrator:
    """LangGraph-powered orchestrator with routing, bounded retries, RBAC, and verification."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        llm_client: LLMClient,
        router: QueryRouter | None = None,
        default_top_k: int = 5,
        default_max_retries: int = 2,
    ) -> None:
        self.retriever = retriever
        self.llm_client = llm_client
        self.router = router or QueryRouter(llm_client=llm_client)
        self.structured_extractor = StructuredOutputExtractor(llm_client=llm_client)
        self.default_top_k = default_top_k
        self.default_max_retries = default_max_retries
        self._graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        builder: StateGraph[AgentGraphState] = StateGraph(AgentGraphState)

        builder.add_node("route_query", self._node_route_query)
        builder.add_node("retrieve_direct", self._node_retrieve_direct)
        builder.add_node("retrieve_multi_doc", self._node_retrieve_multi_doc)
        builder.add_node("retrieve_version_diff", self._node_retrieve_version_diff)
        builder.add_node("evaluate_evidence", self._node_evaluate_evidence)
        builder.add_node("rewrite_query", self._node_rewrite_query)
        builder.add_node("generate_and_verify", self._node_generate_and_verify)
        builder.add_node("abstain", self._node_abstain)

        builder.add_edge(START, "route_query")
        builder.add_conditional_edges(
            "route_query",
            self._edge_after_route,
            {
                "direct_lookup": "retrieve_direct",
                "multi_doc_compare": "retrieve_multi_doc",
                "version_diff": "retrieve_version_diff",
                "abstain": "abstain",
            },
        )

        builder.add_edge("retrieve_direct", "evaluate_evidence")
        builder.add_edge("retrieve_multi_doc", "evaluate_evidence")
        builder.add_edge("retrieve_version_diff", "evaluate_evidence")

        builder.add_conditional_edges(
            "evaluate_evidence",
            self._edge_after_evidence,
            {
                "sufficient": "generate_and_verify",
                "retry": "rewrite_query",
                "abstain": "abstain",
            },
        )

        builder.add_conditional_edges(
            "rewrite_query",
            self._edge_after_rewrite,
            {
                "direct_lookup": "retrieve_direct",
                "multi_doc_compare": "retrieve_multi_doc",
                "version_diff": "retrieve_version_diff",
            },
        )

        builder.add_edge("generate_and_verify", END)
        builder.add_edge("abstain", END)
        return builder.compile()

    def _node_route_query(self, state: AgentGraphState) -> dict[str, Any]:
        decision = self.router.route(state["question"])
        return {
            "route": decision.route,
            "sub_queries": decision.sub_queries,
            "active_query": state["question"],
            "retry_count": 0,
            "abstained": decision.route == "abstain",
            "abstain_reason": decision.reason if decision.route == "abstain" else "",
        }

    def _edge_after_route(self, state: AgentGraphState) -> QueryRoute:
        return state["route"]

    def _node_retrieve_direct(self, state: AgentGraphState) -> dict[str, Any]:
        mode: RetrievalMode = "hybrid"
        chunks = self.retriever.retrieve(
            state["active_query"],
            top_k=state["top_k"],
            mode=mode,
            filters=state["filters"],
        )
        return {"retrieval_mode": mode, "retrieved_chunks": chunks}

    def _node_retrieve_multi_doc(self, state: AgentGraphState) -> dict[str, Any]:
        mode: RetrievalMode = "hybrid_rerank"
        queries = state.get("sub_queries") or [state["active_query"]]
        per_query: list[list[RetrievedChunk]] = [
            self.retriever.retrieve(
                sub_q,
                top_k=state["top_k"],
                mode=mode,
                filters=state["filters"],
            )
            for sub_q in queries
        ]
        merged = _merge_subquery_chunks(per_query, top_k=max(state["top_k"], 6))
        return {"retrieval_mode": mode, "retrieved_chunks": merged}

    def _node_retrieve_version_diff(self, state: AgentGraphState) -> dict[str, Any]:
        mode: RetrievalMode = "hybrid_rerank"
        base_filter = state["filters"]
        # Always preserve RBAC role and workspace isolation while including archived versions.
        version_filter = RetrievalFilter(
            workspace_id=base_filter.workspace_id,
            role=base_filter.role,
            include_archived=True,
        )
        queries = state.get("sub_queries") or [state["active_query"]]
        per_query: list[list[RetrievedChunk]] = [
            self.retriever.retrieve(
                sub_q,
                top_k=state["top_k"],
                mode=mode,
                filters=version_filter,
            )
            for sub_q in queries
        ]
        merged = _merge_subquery_chunks(per_query, top_k=max(state["top_k"], 6))
        return {"retrieval_mode": mode, "retrieved_chunks": merged}

    def _node_evaluate_evidence(self, state: AgentGraphState) -> dict[str, Any]:
        chunks = state.get("retrieved_chunks", [])
        sufficient = evaluate_chunk_sufficiency(state["question"], chunks)
        return {"evidence_sufficient": sufficient}

    def _edge_after_evidence(self, state: AgentGraphState) -> str:
        if state.get("evidence_sufficient", False):
            return "sufficient"
        if state.get("retry_count", 0) < state.get("max_retries", self.default_max_retries):
            return "retry"
        return "abstain"

    def _node_rewrite_query(self, state: AgentGraphState) -> dict[str, Any]:
        next_retry = state.get("retry_count", 0) + 1
        current_query = state.get("active_query", state["question"])

        rewritten = ""
        try:
            candidate = self.llm_client.generate(
                system_prompt=REWRITE_SYSTEM_PROMPT,
                user_prompt=(
                    f"Original question: {state['question']}\n"
                    f"Previous query attempt {next_retry}: {current_query}\n"
                    "Rewrite for better policy document recall:"
                ),
            ).strip()
            if candidate and len(candidate) <= 300:
                rewritten = candidate.splitlines()[0].strip()
        except LLMConfigurationError:
            raise
        except Exception as exc:
            logger.warning(
                "Query rewrite failed; using deterministic expansion",
                extra={"error_type": type(exc).__name__},
            )

        if not rewritten or rewritten.lower() == current_query.lower():
            terms = " ".join(sorted(extract_content_terms(state["question"])))
            rewritten = f"{terms} policy guideline details" if terms else state["question"]

        updated_subs = [rewritten]
        if state["route"] in ("multi_doc_compare", "version_diff"):
            updated_subs = [
                f"{rewritten} policy rule effective date",
                f"{rewritten} policy update version changes",
            ]

        return {
            "retry_count": next_retry,
            "active_query": rewritten,
            "sub_queries": updated_subs,
        }

    def _edge_after_rewrite(self, state: AgentGraphState) -> str:
        route = state.get("route", "direct_lookup")
        if route in ("multi_doc_compare", "version_diff"):
            return route
        return "direct_lookup"

    def _node_generate_and_verify(self, state: AgentGraphState) -> dict[str, Any]:
        chunks = state.get("retrieved_chunks", [])
        if not chunks:
            return self._node_abstain(state)

        user_prompt = build_user_prompt(state["question"], chunks)
        draft_answer = self.llm_client.generate(
            system_prompt=GROUNDED_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        ).strip()

        citations = extract_citations(draft_answer, chunks)
        chunks_by_filename: dict[str, RetrievedChunk] = {}
        for chunk in chunks:
            key = chunk.filename.lower()
            if key not in chunks_by_filename or _authority_sort_key(chunk) > _authority_sort_key(
                chunks_by_filename[key]
            ):
                chunks_by_filename[key] = chunk

        verification_raw = ""
        try:
            verification_raw = self.llm_client.generate(
                system_prompt=VERIFICATION_SYSTEM_PROMPT,
                user_prompt=(
                    f"Context:\n{format_context(chunks)}\n\n"
                    f"Question: {state['question']}\n\n"
                    f"Draft Answer:\n{draft_answer}"
                ),
            )
        except LLMConfigurationError:
            raise
        except Exception as exc:
            logger.warning(
                "Verification pass failed; using deterministic verification fallback",
                extra={"error_type": type(exc).__name__},
            )

        parsed_verification = extract_json_object(verification_raw) if verification_raw else None
        lower_answer = draft_answer.lower()
        answer_looks_abstained = any(phrase in lower_answer for phrase in _ABSTAIN_PHRASES)

        supported = not answer_looks_abstained
        should_abstain = answer_looks_abstained
        conflicts: list[ConflictItem] = []
        authoritative_source: str | None = None

        if parsed_verification is not None:
            if isinstance(parsed_verification.get("supported"), bool):
                supported = bool(parsed_verification["supported"])
            if isinstance(parsed_verification.get("abstain"), bool):
                should_abstain = should_abstain or bool(parsed_verification["abstain"])

            raw_auth = parsed_verification.get("authoritative_source")
            if isinstance(raw_auth, str) and raw_auth.strip():
                matched_chunk = chunks_by_filename.get(raw_auth.strip().lower())
                authoritative_source = matched_chunk.filename if matched_chunk else raw_auth.strip()

            raw_conflicts = parsed_verification.get("conflicts")
            if isinstance(raw_conflicts, list):
                for entry in raw_conflicts:
                    if not isinstance(entry, dict):
                        continue
                    doc_a = str(entry.get("doc_a", "")).strip()
                    doc_b = str(entry.get("doc_b", "")).strip()
                    if not doc_a or not doc_b:
                        continue
                    auth_doc, reason = resolve_authoritative_doc(doc_a, doc_b, chunks_by_filename)
                    llm_reason = str(entry.get("resolution_reason", "")).strip()
                    if llm_reason and llm_reason not in reason:
                        final_reason = f"{reason} ({llm_reason})"
                    else:
                        final_reason = reason
                    conflicts.append(
                        ConflictItem(
                            topic=str(entry.get("topic", "Policy discrepancy")).strip()
                            or "Policy discrepancy",
                            doc_a=doc_a,
                            value_a=str(entry.get("value_a", "")).strip(),
                            doc_b=doc_b,
                            value_b=str(entry.get("value_b", "")).strip(),
                            authoritative_doc=auth_doc,
                            resolution_reason=final_reason,
                        )
                    )

        if should_abstain or not supported:
            return {
                "answer": draft_answer if answer_looks_abstained else INSUFFICIENT_EVIDENCE_MESSAGE,
                "structured_payload": None,
                "citations": [],
                "conflicts": [],
                "authoritative_source": None,
                "verification_passed": False,
                "abstained": True,
            }

        if conflicts:
            authoritative_source = conflicts[0].authoritative_doc
        elif authoritative_source is None:
            authoritative_source = select_authoritative_source(chunks)

        output_format: OutputFormat = state.get("output_format", "narrative")
        structured_payload = self.structured_extractor.extract(
            output_format=output_format,
            question=state["question"],
            answer=draft_answer,
            chunks=chunks,
            conflicts=conflicts,
            authoritative_source=authoritative_source,
        )

        return {
            "answer": draft_answer,
            "structured_payload": structured_payload,
            "citations": citations,
            "conflicts": conflicts,
            "authoritative_source": authoritative_source,
            "verification_passed": True,
            "abstained": False,
        }

    def _node_abstain(self, state: AgentGraphState) -> dict[str, Any]:
        reason = state.get("abstain_reason")
        message = (
            f"{INSUFFICIENT_EVIDENCE_MESSAGE} ({reason})"
            if reason
            else INSUFFICIENT_EVIDENCE_MESSAGE
        )
        return {
            "answer": message,
            "structured_payload": None,
            "citations": [],
            "conflicts": [],
            "authoritative_source": None,
            "verification_passed": False,
            "abstained": True,
            "retrieved_chunks": state.get("retrieved_chunks", []),
            "retrieval_mode": state.get("retrieval_mode", "hybrid"),
        }

    def run(
        self,
        question: str,
        *,
        filters: RetrievalFilter | None = None,
        top_k: int | None = None,
        max_retries: int | None = None,
        output_format: OutputFormat = "narrative",
    ) -> AgenticQueryResponse:
        """Execute the LangGraph workflow end-to-end and return a typed AgenticQueryResponse."""
        start = time.perf_counter()
        active_filter = filters or RetrievalFilter()
        resolved_top_k = top_k if top_k is not None else self.default_top_k
        resolved_retries = max_retries if max_retries is not None else self.default_max_retries

        initial_state: AgentGraphState = {
            "question": question,
            "active_query": question,
            "filters": active_filter,
            "top_k": resolved_top_k,
            "max_retries": resolved_retries,
            "output_format": output_format,
            "retry_count": 0,
            "retrieved_chunks": [],
            "retrieval_mode": "hybrid",
            "sub_queries": [],
        }

        final_state: AgentGraphState = self._graph.invoke(initial_state)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        route: QueryRoute = final_state.get("route", "direct_lookup")
        retrieved_chunks = final_state.get("retrieved_chunks", [])
        trace = AgentTrace(
            route=route,
            sub_queries=final_state.get("sub_queries", []),
            retry_count=final_state.get("retry_count", 0),
            retrieval_mode=final_state.get("retrieval_mode", "hybrid"),
            retrieved_chunk_count=len(retrieved_chunks),
            verification_passed=final_state.get("verification_passed", False),
            latency_ms=latency_ms,
        )

        logger.info(
            "Completed agentic query",
            extra={
                "route": route,
                "output_format": output_format,
                "retry_count": trace.retry_count,
                "retrieval_mode": trace.retrieval_mode,
                "retrieved_chunks": trace.retrieved_chunk_count,
                "conflicts": len(final_state.get("conflicts", [])),
                "abstained": final_state.get("abstained", False),
                "verification_passed": trace.verification_passed,
                "latency_ms": latency_ms,
            },
        )
        return AgenticQueryResponse(
            answer=final_state.get("answer", INSUFFICIENT_EVIDENCE_MESSAGE),
            route=route,
            output_format=output_format,
            structured_payload=final_state.get("structured_payload"),
            citations=final_state.get("citations", []),
            conflicts=final_state.get("conflicts", []),
            authoritative_source=final_state.get("authoritative_source"),
            abstained=final_state.get("abstained", False),
            trace=trace,
            retrieved_chunks=retrieved_chunks,
        )
