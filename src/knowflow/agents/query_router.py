"""Conditional query router and sub-query decomposer with Gemini and deterministic fallback."""

from __future__ import annotations

import json
import re

from knowflow.agents.state import VALID_QUERY_ROUTES, QueryRoute, RouteDecision
from knowflow.core.logging import get_logger
from knowflow.llm.gemini_client import LLMClient, LLMConfigurationError

logger = get_logger(__name__)

ROUTER_SYSTEM_PROMPT = """\
You are a query routing and decomposition classifier for KnowFlow AI, an enterprise policy \
intelligence platform.
Classify the user's question into exactly ONE route:
- "direct_lookup": A straightforward factual lookup answerable from a single policy document.
- "multi_doc_compare": Comparing policies across two or more documents, or resolving conflicts \
between older and newer documents (e.g., 2024 handbook vs. 2026 policy).
- "version_diff": Explicitly asking what changed between policy versions, updates, or \
superseded sections (e.g., how a rule changed from 2024 to 2026).
- "abstain": Clearly out-of-scope or unrelated to internal enterprise policies (e.g., general \
trivia, weather, coding homework). Do NOT abstain for plausible HR, leave, remote work, \
expense, benefits, or equity questions — route those to retrieval first so evidence can be checked.

If the route is "multi_doc_compare" or "version_diff", decompose the question into 2-3 focused \
sub-queries that target each document or time period separately.

Return ONLY valid JSON with keys:
{"route": "<route>", "sub_queries": ["..."], "reason": "<short reason>"}
"""

_VERSION_DIFF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:what|how)\s+(?:changed|did\b.+\b(?:change|update))\b", re.IGNORECASE),
    re.compile(
        r"\b(?:supersed(?:e|ed|es)|version\s+diff|policy\s+update|updated\s+in)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bfrom\s+20\d{2}\s+to\s+20\d{2}\b", re.IGNORECASE),
    re.compile(r"\bchange(?:d|s)?\s+(?:between|in)\s+20\d{2}\b", re.IGNORECASE),
)

_MULTI_DOC_COMPARE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:compare|versus|vs\.?|conflict|contradict|differ(?:ence|s)?|both)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b20\d{2}\b.+\b(?:and|with|vs\.?|versus)\b.+\b20\d{2}\b", re.IGNORECASE),
)

_OUT_OF_SCOPE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:weather\s+in|capital\s+of|write\s+a\s+poem|tell\s+me\s+a\s+joke)\b",
        re.IGNORECASE,
    ),
)

_YEAR_RE = re.compile(r"\b(20\d{2})\b")
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json_object(raw_text: str) -> dict[str, object] | None:
    """Extract the first JSON object from an LLM completion, handling markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _build_deterministic_sub_queries(question: str, route: QueryRoute) -> list[str]:
    """Generate 2-3 focused sub-queries for multi_doc_compare or version_diff routes."""
    if route not in ("multi_doc_compare", "version_diff"):
        return [question]

    years = list(dict.fromkeys(_YEAR_RE.findall(question)))
    cleaned = question.strip().rstrip("?")

    if len(years) >= 2:
        sub_queries = [f"{cleaned} ({year} policy details)" for year in years[:2]]
        if route == "version_diff":
            sub_queries.append(f"{cleaned} superseded policy effective date changes")
        return sub_queries[:3]

    if len(years) == 1:
        year = years[0]
        return [
            f"{cleaned} ({year} updated policy)",
            f"{cleaned} (previous handbook policy rules)",
        ]

    if route == "version_diff":
        return [
            f"{cleaned} (current active policy rules)",
            f"{cleaned} (archived legacy handbook rules)",
        ]

    return [
        f"{cleaned} (2024 employee handbook policy)",
        f"{cleaned} (2026 updated policy)",
    ]


def heuristic_route_question(question: str) -> RouteDecision:
    """Deterministic keyword/regex router used as a safe fallback."""
    stripped = question.strip()
    if not stripped or any(pat.search(stripped) for pat in _OUT_OF_SCOPE_PATTERNS):
        return RouteDecision(
            route="abstain",
            sub_queries=[],
            reason="Question is empty or out of scope for enterprise policy documents.",
        )

    if any(pat.search(stripped) for pat in _VERSION_DIFF_PATTERNS):
        route: QueryRoute = "version_diff"
        return RouteDecision(
            route=route,
            sub_queries=_build_deterministic_sub_queries(stripped, route),
            reason="Detected version change or policy supersession intent.",
        )

    if any(pat.search(stripped) for pat in _MULTI_DOC_COMPARE_PATTERNS):
        route = "multi_doc_compare"
        return RouteDecision(
            route=route,
            sub_queries=_build_deterministic_sub_queries(stripped, route),
            reason="Detected multi-document comparison or conflict resolution intent.",
        )

    return RouteDecision(
        route="direct_lookup",
        sub_queries=[stripped],
        reason="Single-policy factual lookup.",
    )


class QueryRouter:
    """Routes incoming queries using Gemini with automatic deterministic fallback."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client

    def route(self, question: str) -> RouteDecision:
        """Classify a question into QueryRoute and produce focused sub-queries."""
        stripped = question.strip()
        if not stripped:
            return RouteDecision(route="abstain", sub_queries=[], reason="Blank question.")

        if self.llm_client is not None:
            try:
                raw = self.llm_client.generate(
                    system_prompt=ROUTER_SYSTEM_PROMPT,
                    user_prompt=f"Question: {stripped}",
                )
                parsed = extract_json_object(raw)
                if parsed is not None:
                    raw_route = str(parsed.get("route", "")).strip().lower()
                    if raw_route in VALID_QUERY_ROUTES:
                        typed_route: QueryRoute = raw_route  # type: ignore[assignment]
                        raw_subs = parsed.get("sub_queries")
                        sub_queries = (
                            [str(q).strip() for q in raw_subs if str(q).strip()][:3]
                            if isinstance(raw_subs, list)
                            else []
                        )
                        is_multi_step = typed_route in ("multi_doc_compare", "version_diff")
                        if is_multi_step and len(sub_queries) < 2:
                            sub_queries = _build_deterministic_sub_queries(stripped, typed_route)
                        elif typed_route == "direct_lookup" and not sub_queries:
                            sub_queries = [stripped]
                        elif typed_route == "abstain":
                            sub_queries = []

                        raw_reason = str(parsed.get("reason", "")).strip()
                        reason = raw_reason or "Classified by LLM router."
                        return RouteDecision(
                            route=typed_route,
                            sub_queries=sub_queries,
                            reason=reason,
                        )
            except LLMConfigurationError:
                raise
            except Exception as exc:
                logger.warning(
                    "LLM routing failed; falling back to deterministic router",
                    extra={"error_type": type(exc).__name__},
                )

        return heuristic_route_question(stripped)
