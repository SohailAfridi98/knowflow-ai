"""Testable HTTP client and presentation helpers for the KnowFlow Streamlit dashboard."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

DEFAULT_API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
AVAILABLE_ROLES: tuple[str, ...] = ("Admin", "HR", "Finance", "Engineering", "All")
OUTPUT_FORMATS: tuple[str, ...] = (
    "narrative",
    "comparison_matrix",
    "version_changelog",
    "compliance_checklist",
)


@dataclass(frozen=True)
class SampleDocSpec:
    """Governance metadata assigned when loading the synthetic demo corpus."""

    filename: str
    version: str
    effective_date: str
    status: str
    allowed_roles: tuple[str, ...]


SAMPLE_CORPUS_SPECS: tuple[SampleDocSpec, ...] = (
    SampleDocSpec(
        filename="employee_handbook_2024.txt",
        version="2024.1",
        effective_date="2024-01-01",
        status="archived",
        allowed_roles=("All",),
    ),
    SampleDocSpec(
        filename="hr_leave_policy_2026.txt",
        version="2026.1",
        effective_date="2026-01-01",
        status="active",
        allowed_roles=("All", "HR"),
    ),
    SampleDocSpec(
        filename="remote_work_policy_2026.txt",
        version="2026.1",
        effective_date="2026-02-01",
        status="active",
        allowed_roles=("All", "Engineering"),
    ),
    SampleDocSpec(
        filename="expense_policy_2025.txt",
        version="2025.2",
        effective_date="2025-04-01",
        status="active",
        allowed_roles=("All", "Finance"),
    ),
)


class KnowFlowAPIError(RuntimeError):
    """Raised when the FastAPI backend returns an error or cannot be reached."""

    def __init__(self, detail: str, *, status_code: int | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict) and "detail" in payload:
            return str(payload["detail"])
    except ValueError:
        pass
    return response.text or f"HTTP {response.status_code}"


class KnowFlowAPIClient:
    """Thin synchronous HTTP client wrapping KnowFlow FastAPI endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_BASE_URL,
        *,
        timeout: float = 60.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._external_client = http_client

    def _request(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        cleaned_params = {k: v for k, v in (params or {}).items() if v is not None}
        cleaned_headers = {k: v for k, v in (headers or {}).items() if v}

        try:
            if self._external_client is not None:
                response = self._external_client.request(
                    method,
                    url,
                    headers=cleaned_headers,
                    params=cleaned_params,
                    json=json_body,
                    data=data,
                    files=files,
                    timeout=self.timeout,
                )
            else:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.request(
                        method,
                        url,
                        headers=cleaned_headers,
                        params=cleaned_params,
                        json=json_body,
                        data=data,
                        files=files,
                    )
        except httpx.HTTPError as exc:
            msg = f"Could not reach KnowFlow API at {self.base_url}: {exc}"
            raise KnowFlowAPIError(msg) from exc

        if response.status_code >= 400:
            raise KnowFlowAPIError(
                _extract_error_detail(response),
                status_code=response.status_code,
            )
        return response.json()

    def health(self) -> dict[str, Any]:
        return dict(self._request("GET", "/health"))

    def list_documents(
        self,
        *,
        workspace_id: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        payload = self._request(
            "GET",
            "/api/v1/documents",
            params={"workspace_id": workspace_id, "status": status},
        )
        return list(payload.get("documents", []))

    def upload_document(
        self,
        *,
        filename: str,
        content: bytes,
        workspace_id: str = "default",
        allowed_roles: Sequence[str] | str = ("All",),
        version: str = "1.0",
        effective_date: str | None = None,
        status: str = "active",
    ) -> dict[str, Any]:
        roles_str = (
            allowed_roles
            if isinstance(allowed_roles, str)
            else ", ".join(r.strip() for r in allowed_roles if r.strip()) or "All"
        )
        form_data: dict[str, str] = {
            "workspace_id": workspace_id.strip() or "default",
            "allowed_roles": roles_str,
            "version": version.strip() or "1.0",
            "status": status,
        }
        if effective_date and effective_date.strip():
            form_data["effective_date"] = effective_date.strip()

        return dict(
            self._request(
                "POST",
                "/api/v1/documents/upload",
                headers={"X-Workspace-Id": form_data["workspace_id"]},
                data=form_data,
                files={"file": (filename, content)},
            )
        )

    def load_sample_corpus(
        self,
        *,
        docs_dir: Path = Path("evals/sample_docs"),
        workspace_id: str = "default",
    ) -> list[dict[str, Any]]:
        """Ingest all 4 synthetic enterprise policy files with realistic governance metadata."""
        results: list[dict[str, Any]] = []
        for spec in SAMPLE_CORPUS_SPECS:
            file_path = docs_dir / spec.filename
            if not file_path.exists():
                raise FileNotFoundError(f"Sample corpus document not found: {file_path}")
            results.append(
                self.upload_document(
                    filename=spec.filename,
                    content=file_path.read_bytes(),
                    workspace_id=workspace_id,
                    allowed_roles=spec.allowed_roles,
                    version=spec.version,
                    effective_date=spec.effective_date,
                    status=spec.status,
                )
            )
        return results

    def update_document_status(self, doc_id: str, status: str) -> dict[str, Any]:
        return dict(
            self._request(
                "PATCH",
                f"/api/v1/documents/{doc_id}/status",
                json_body={"status": status},
            )
        )

    def delete_document(self, doc_id: str) -> dict[str, Any]:
        return dict(self._request("DELETE", f"/api/v1/documents/{doc_id}"))

    def query_baseline(
        self,
        *,
        question: str,
        role: str = "All",
        workspace_id: str = "default",
        include_archived: bool = True,
        retrieval_mode: str = "hybrid_rerank",
        top_k: int = 5,
    ) -> dict[str, Any]:
        return dict(
            self._request(
                "POST",
                "/api/v1/query",
                headers={"X-User-Role": role, "X-Workspace-Id": workspace_id},
                json_body={
                    "question": question,
                    "role": role,
                    "workspace_id": workspace_id,
                    "include_archived": include_archived,
                    "retrieval_mode": retrieval_mode,
                    "top_k": top_k,
                },
            )
        )

    def query_agent(
        self,
        *,
        question: str,
        role: str = "All",
        workspace_id: str = "default",
        include_archived: bool = True,
        output_format: str = "narrative",
        top_k: int = 5,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        return dict(
            self._request(
                "POST",
                "/api/v1/agent/query",
                headers={"X-User-Role": role, "X-Workspace-Id": workspace_id},
                json_body={
                    "question": question,
                    "role": role,
                    "workspace_id": workspace_id,
                    "include_archived": include_archived,
                    "output_format": output_format,
                    "top_k": top_k,
                    "max_retries": max_retries,
                },
            )
        )

    def list_audit_logs(
        self,
        *,
        user_role: str | None = None,
        workspace_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        ws_param = workspace_id.strip() if workspace_id and workspace_id.strip() else None
        payload = self._request(
            "GET",
            "/api/v1/audit-logs",
            params={
                "user_role": user_role if user_role and user_role != "All Roles" else None,
                "workspace_id": ws_param,
                "limit": limit,
            },
        )
        return list(payload.get("logs", []))


def format_citations_markdown(citations: Sequence[dict[str, Any]]) -> list[str]:
    """Format page-level citations into readable Markdown bullet lines."""
    formatted: list[str] = []
    for idx, cite in enumerate(citations, start=1):
        filename = cite.get("filename", "unknown")
        page = cite.get("page_number", "?")
        section = cite.get("section_heading")
        section_suffix = f" — *{section}*" if section else ""
        formatted.append(f"{idx}. **`{filename}`**, Page {page}{section_suffix}")
    return formatted


def format_conflict_card(conflict: dict[str, Any]) -> dict[str, str]:
    """Normalize a ConflictItem dictionary into presentation-ready alert card fields."""
    doc_a = str(conflict.get("doc_a", "Document A"))
    val_a = str(conflict.get("value_a", "N/A"))
    doc_b = str(conflict.get("doc_b", "Document B"))
    val_b = str(conflict.get("value_b", "N/A"))
    return {
        "topic": str(conflict.get("topic", "Policy Conflict")),
        "doc_a_label": doc_a,
        "doc_a_value": val_a,
        "doc_b_label": doc_b,
        "doc_b_value": val_b,
        "authoritative_doc": str(conflict.get("authoritative_doc", "N/A")),
        "resolution_reason": str(conflict.get("resolution_reason", "")),
    }


def extract_structured_rows(
    payload: dict[str, Any] | None,
) -> tuple[str, list[dict[str, Any]], dict[str, str]]:
    """Extract normalized table rows and metadata from a structured_payload dict."""
    if not payload or not isinstance(payload, dict):
        return "", [], {}

    fmt = str(payload.get("format", ""))
    if fmt == "comparison_matrix":
        rows = list(payload.get("rows", []))
        return fmt, rows, {}
    if fmt == "version_changelog":
        changes = list(payload.get("changes", []))
        meta = {
            "old_version": str(payload.get("old_version", "N/A")),
            "new_version": str(payload.get("new_version", "N/A")),
        }
        return fmt, changes, meta
    if fmt == "compliance_checklist":
        items = list(payload.get("items", []))
        return fmt, items, {}
    return fmt, [], {}


def build_trace_summary(response: dict[str, Any], *, is_agentic: bool) -> dict[str, Any]:
    """Normalize trace metrics across Agentic and Fast Baseline API responses."""
    if is_agentic:
        trace = response.get("trace") or {}
        return {
            "route": trace.get("route", response.get("route", "unknown")),
            "sub_queries": list(trace.get("sub_queries", [])),
            "retry_count": int(trace.get("retry_count", 0)),
            "retrieval_mode": trace.get("retrieval_mode", "hybrid"),
            "retrieved_chunk_count": int(
                trace.get("retrieved_chunk_count", len(response.get("retrieved_chunks", [])))
            ),
            "verification_passed": bool(trace.get("verification_passed", False)),
            "latency_ms": float(trace.get("latency_ms", 0.0)),
        }

    chunks = response.get("retrieved_chunks") or []
    return {
        "route": f"baseline:{response.get('retrieval_mode', 'hybrid_rerank')}",
        "sub_queries": [],
        "retry_count": 0,
        "retrieval_mode": response.get("retrieval_mode", "hybrid_rerank"),
        "retrieved_chunk_count": len(chunks),
        "verification_passed": None,
        "latency_ms": float(response.get("latency_ms", 0.0)),
    }
