"""Streamlit interactive dashboard and API client helpers for KnowFlow AI."""

from knowflow.ui.client import (
    AVAILABLE_ROLES,
    DEFAULT_API_BASE_URL,
    OUTPUT_FORMATS,
    SAMPLE_CORPUS_SPECS,
    KnowFlowAPIClient,
    KnowFlowAPIError,
    build_trace_summary,
    extract_structured_rows,
    format_citations_markdown,
    format_conflict_card,
)

__all__ = [
    "AVAILABLE_ROLES",
    "DEFAULT_API_BASE_URL",
    "KnowFlowAPIClient",
    "KnowFlowAPIError",
    "OUTPUT_FORMATS",
    "SAMPLE_CORPUS_SPECS",
    "build_trace_summary",
    "extract_structured_rows",
    "format_citations_markdown",
    "format_conflict_card",
]
