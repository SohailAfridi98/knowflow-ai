"""Pydantic-validated structured enterprise output extractors for Phase 4."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from knowflow.agents.query_router import extract_json_object
from knowflow.agents.state import ConflictItem, OutputFormat
from knowflow.core.logging import get_logger
from knowflow.llm.gemini_client import LLMClient, LLMConfigurationError
from knowflow.llm.qa_service import format_context
from knowflow.retrieval.vector_store import RetrievedChunk

logger = get_logger(__name__)


class ComparisonMatrixRow(BaseModel):
    """Single row in an enterprise policy comparison matrix."""

    topic: str
    document: str
    rule_value: str
    effective_date: str | None = None
    status: str = "active"
    authoritative: bool = False
    citation: str


class ComparisonMatrixPayload(BaseModel):
    """Typed payload for output_format='comparison_matrix'."""

    format: Literal["comparison_matrix"] = "comparison_matrix"
    rows: list[ComparisonMatrixRow] = Field(default_factory=list)


class VersionChangeEntry(BaseModel):
    """Single added, modified, or removed rule in a policy changelog."""

    change_type: Literal["added", "modified", "removed"]
    topic: str
    previous_rule: str | None = None
    new_rule: str | None = None
    citation: str


class VersionChangelogPayload(BaseModel):
    """Typed payload for output_format='version_changelog'."""

    format: Literal["version_changelog"] = "version_changelog"
    old_version: str
    new_version: str
    changes: list[VersionChangeEntry] = Field(default_factory=list)


class ComplianceChecklistItem(BaseModel):
    """Single actionable compliance obligation extracted from enterprise policies."""

    requirement: str
    owner_role: str
    deadline_or_frequency: str
    source_citation: str


class ComplianceChecklistPayload(BaseModel):
    """Typed payload for output_format='compliance_checklist'."""

    format: Literal["compliance_checklist"] = "compliance_checklist"
    items: list[ComplianceChecklistItem] = Field(default_factory=list)


COMPARISON_MATRIX_SYSTEM_PROMPT = """\
You are a structured policy analyst for KnowFlow AI.
Using ONLY the provided context and verified answer, extract a comparison matrix as valid JSON:
{
  "format": "comparison_matrix",
  "rows": [
    {
      "topic": "...",
      "document": "<filename>",
      "rule_value": "...",
      "effective_date": "<YYYY-MM-DD or null>",
      "status": "active or archived",
      "authoritative": true,
      "citation": "[filename, p. X]"
    }
  ]
}
Return ONLY valid JSON.
"""

VERSION_CHANGELOG_SYSTEM_PROMPT = """\
You are a policy governance auditor for KnowFlow AI.
Using ONLY the provided context and verified answer, extract a version changelog as valid JSON:
{
  "format": "version_changelog",
  "old_version": "<old version or doc label>",
  "new_version": "<new version or doc label>",
  "changes": [
    {
      "change_type": "added | modified | removed",
      "topic": "...",
      "previous_rule": "<previous rule or null>",
      "new_rule": "<new rule or null>",
      "citation": "[filename, p. X]"
    }
  ]
}
Return ONLY valid JSON.
"""

COMPLIANCE_CHECKLIST_SYSTEM_PROMPT = """\
You are an enterprise compliance extractor for KnowFlow AI.
Using ONLY the provided context and verified answer, extract actionable compliance items as JSON:
{
  "format": "compliance_checklist",
  "items": [
    {
      "requirement": "...",
      "owner_role": "<role responsible>",
      "deadline_or_frequency": "<timeline or cadence>",
      "source_citation": "[filename, p. X]"
    }
  ]
}
Return ONLY valid JSON.
"""

STRUCTURED_OUTPUT_PROMPTS: dict[str, str] = {
    "comparison_matrix": COMPARISON_MATRIX_SYSTEM_PROMPT,
    "version_changelog": VERSION_CHANGELOG_SYSTEM_PROMPT,
    "compliance_checklist": COMPLIANCE_CHECKLIST_SYSTEM_PROMPT,
}


def _build_fallback_comparison_matrix(
    *,
    question: str,
    chunks: Sequence[RetrievedChunk],
    conflicts: Sequence[ConflictItem],
    authoritative_source: str | None,
) -> ComparisonMatrixPayload:
    rows: list[ComparisonMatrixRow] = []
    chunks_by_doc: dict[str, RetrievedChunk] = {}
    for chunk in chunks:
        if chunk.filename not in chunks_by_doc:
            chunks_by_doc[chunk.filename] = chunk

    if conflicts:
        for conflict in conflicts:
            chunk_a = chunks_by_doc.get(conflict.doc_a)
            chunk_b = chunks_by_doc.get(conflict.doc_b)
            rows.append(
                ComparisonMatrixRow(
                    topic=conflict.topic,
                    document=conflict.doc_a,
                    rule_value=conflict.value_a,
                    effective_date=chunk_a.effective_date if chunk_a else None,
                    status=chunk_a.status if chunk_a else "archived",
                    authoritative=(conflict.authoritative_doc == conflict.doc_a),
                    citation=f"[{conflict.doc_a}, p. {chunk_a.page_number if chunk_a else 1}]",
                )
            )
            rows.append(
                ComparisonMatrixRow(
                    topic=conflict.topic,
                    document=conflict.doc_b,
                    rule_value=conflict.value_b,
                    effective_date=chunk_b.effective_date if chunk_b else None,
                    status=chunk_b.status if chunk_b else "active",
                    authoritative=(conflict.authoritative_doc == conflict.doc_b),
                    citation=f"[{conflict.doc_b}, p. {chunk_b.page_number if chunk_b else 1}]",
                )
            )
    else:
        for chunk in list(chunks_by_doc.values())[:4]:
            snippet = chunk.text.splitlines()[0][:180]
            rows.append(
                ComparisonMatrixRow(
                    topic=chunk.section_heading or question[:80],
                    document=chunk.filename,
                    rule_value=snippet,
                    effective_date=chunk.effective_date,
                    status=chunk.status,
                    authoritative=(chunk.filename == authoritative_source),
                    citation=f"[{chunk.filename}, p. {chunk.page_number}]",
                )
            )
    return ComparisonMatrixPayload(rows=rows)


def _build_fallback_version_changelog(
    *,
    question: str,
    chunks: Sequence[RetrievedChunk],
    conflicts: Sequence[ConflictItem],
) -> VersionChangelogPayload:
    ordered = sorted(
        chunks,
        key=lambda c: (c.effective_date or "", c.version or "", c.filename),
    )
    old_ver = f"{ordered[0].filename} (v{ordered[0].version})" if ordered else "previous"
    new_ver = f"{ordered[-1].filename} (v{ordered[-1].version})" if ordered else "current"
    changes: list[VersionChangeEntry] = []

    if conflicts:
        for conflict in conflicts:
            changes.append(
                VersionChangeEntry(
                    change_type="modified",
                    topic=conflict.topic,
                    previous_rule=conflict.value_a,
                    new_rule=conflict.value_b,
                    citation=f"[{conflict.authoritative_doc}, p. 1]",
                )
            )
    elif ordered:
        newest = ordered[-1]
        changes.append(
            VersionChangeEntry(
                change_type="modified",
                topic=newest.section_heading or question[:80],
                previous_rule=ordered[0].text[:140] if len(ordered) > 1 else None,
                new_rule=newest.text[:140],
                citation=f"[{newest.filename}, p. {newest.page_number}]",
            )
        )
    return VersionChangelogPayload(old_version=old_ver, new_version=new_ver, changes=changes)


def _build_fallback_compliance_checklist(
    *,
    chunks: Sequence[RetrievedChunk],
) -> ComplianceChecklistPayload:
    items: list[ComplianceChecklistItem] = []
    seen_docs: set[tuple[str, int]] = set()
    for chunk in chunks[:4]:
        key = (chunk.filename, chunk.page_number)
        if key in seen_docs:
            continue
        seen_docs.add(key)
        owner = ", ".join(chunk.allowed_roles) if chunk.allowed_roles else "All"
        items.append(
            ComplianceChecklistItem(
                requirement=chunk.text.splitlines()[0][:180],
                owner_role=owner,
                deadline_or_frequency="As specified in policy",
                source_citation=f"[{chunk.filename}, p. {chunk.page_number}]",
            )
        )
    return ComplianceChecklistPayload(items=items)


class StructuredOutputExtractor:
    """Extracts and Pydantic-validates structured enterprise payloads from verified context."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def extract(
        self,
        *,
        output_format: OutputFormat,
        question: str,
        answer: str,
        chunks: Sequence[RetrievedChunk],
        conflicts: Sequence[ConflictItem],
        authoritative_source: str | None,
    ) -> dict[str, Any] | None:
        """Return a validated structured payload dict, or None for 'narrative'."""
        if output_format == "narrative":
            return None

        system_prompt = STRUCTURED_OUTPUT_PROMPTS[output_format]
        user_prompt = (
            f"Context:\n{format_context(chunks)}\n\n"
            f"Question: {question}\n\n"
            f"Verified Narrative Answer:\n{answer}\n\n"
            f"Authoritative Source: {authoritative_source or 'N/A'}\n"
            f"Detected Conflicts: {len(conflicts)}"
        )

        raw = ""
        try:
            raw = self.llm_client.generate(system_prompt=system_prompt, user_prompt=user_prompt)
        except LLMConfigurationError:
            raise
        except Exception as exc:
            logger.warning(
                "Structured extraction LLM call failed; falling back to deterministic payload",
                extra={"output_format": output_format, "error_type": type(exc).__name__},
            )

        parsed = extract_json_object(raw) if raw else None
        if parsed is not None:
            parsed.setdefault("format", output_format)
            try:
                if output_format == "comparison_matrix":
                    return ComparisonMatrixPayload.model_validate(parsed).model_dump()
                if output_format == "version_changelog":
                    return VersionChangelogPayload.model_validate(parsed).model_dump()
                return ComplianceChecklistPayload.model_validate(parsed).model_dump()
            except ValidationError as exc:
                logger.warning(
                    "Structured payload failed Pydantic validation; using deterministic fallback",
                    extra={"output_format": output_format, "error_count": len(exc.errors())},
                )

        if output_format == "comparison_matrix":
            return _build_fallback_comparison_matrix(
                question=question,
                chunks=chunks,
                conflicts=conflicts,
                authoritative_source=authoritative_source,
            ).model_dump()
        if output_format == "version_changelog":
            return _build_fallback_version_changelog(
                question=question,
                chunks=chunks,
                conflicts=conflicts,
            ).model_dump()
        return _build_fallback_compliance_checklist(chunks=chunks).model_dump()
