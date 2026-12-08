"""Hugging Face Gradio Space entrypoint for KnowFlow AI."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from knowflow.agents.graph import AgenticOrchestrator  # noqa: E402
from knowflow.agents.state import ConflictItem, OutputFormat  # noqa: E402
from knowflow.core.config import Settings  # noqa: E402
from knowflow.core.logging import configure_logging, get_logger  # noqa: E402
from knowflow.database.models import DocumentMetadata, DocumentStatus  # noqa: E402
from knowflow.database.repository import DocumentRepository  # noqa: E402
from knowflow.ingestion.chunker import TextChunker  # noqa: E402
from knowflow.ingestion.parsers import (  # noqa: E402
    SUPPORTED_EXTENSIONS,
    UnsupportedFileTypeError,
)
from knowflow.ingestion.pipeline import IngestionPipeline  # noqa: E402
from knowflow.llm.gemini_client import (  # noqa: E402
    GeminiClient,
    LLMClient,
    LLMConfigurationError,
)
from knowflow.llm.qa_service import (  # noqa: E402
    INSUFFICIENT_EVIDENCE_MESSAGE,
    Citation,
    QAService,
)
from knowflow.retrieval.bm25_index import BM25Index  # noqa: E402
from knowflow.retrieval.embedder import Embedder, LocalBGEEmbedder  # noqa: E402
from knowflow.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from knowflow.retrieval.reranker import LocalCrossEncoderReranker, Reranker  # noqa: E402
from knowflow.retrieval.vector_store import (  # noqa: E402
    QdrantVectorStore,
    RetrievalFilter,
    VectorStore,
)
from knowflow.ui.client import (  # noqa: E402
    AVAILABLE_ROLES,
    OUTPUT_FORMATS,
    SAMPLE_CORPUS_SPECS,
    format_citations_markdown,
    format_conflict_card,
)

logger = get_logger(__name__)

DEFAULT_HF_QDRANT_PATH = "/tmp/knowflow_storage/qdrant"
DEFAULT_HF_DATABASE_URL = "sqlite:////tmp/knowflow_storage/knowflow.db"
DEFAULT_SAMPLE_DOCS_DIR = Path("evals/sample_docs")

DEMO_QUESTIONS: dict[str, tuple[str, OutputFormat]] = {
    "Leave Conflict (2024 vs 2026)": (
        (
            "How many annual paid vacation days do full-time employees get? "
            "Compare the 2024 handbook with the 2026 HR leave policy."
        ),
        "comparison_matrix",
    ),
    "Carryover Version Diff": (
        (
            "How did the deadline for using carried-over annual vacation days "
            "change in the 2026 HR leave update?"
        ),
        "version_changelog",
    ),
    "Expense Compliance Checklist": (
        (
            "What are the itemized receipt requirements, approval thresholds, "
            "and submission deadlines for corporate expenses?"
        ),
        "compliance_checklist",
    ),
    "Unanswerable (401k Match)": (
        (
            "What percentage does Northstar Systems match for employee "
            "401(k) retirement contributions?"
        ),
        "narrative",
    ),
}

DARK_CSS = """
body, .gradio-container {
    background-color: #020617 !important;
    color: #e2e8f0 !important;
}
.kf-banner {
    border: 1px solid #1e293b;
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 12px;
}
"""


@dataclass
class KnowFlowDemoRuntime:
    """Lazy-initialized in-process KnowFlow services for the Gradio Space."""

    settings: Settings
    repository: DocumentRepository
    vector_store: VectorStore
    pipeline: IngestionPipeline
    qa_service: QAService
    orchestrator: AgenticOrchestrator


_RUNTIME: KnowFlowDemoRuntime | None = None


def build_demo_settings() -> Settings:
    """Create Settings configured for writable /tmp storage on Hugging Face Spaces."""
    qdrant_path = os.getenv("QDRANT_PATH") or DEFAULT_HF_QDRANT_PATH
    database_url = os.getenv("DATABASE_URL") or DEFAULT_HF_DATABASE_URL
    return Settings(
        qdrant_path=qdrant_path,
        database_url=database_url,
    )


def seed_sample_corpus_if_empty(
    *,
    pipeline: IngestionPipeline,
    repository: DocumentRepository,
    docs_dir: Path = DEFAULT_SAMPLE_DOCS_DIR,
) -> int:
    """Auto-seed the 4 synthetic enterprise policies if the SQLite registry is empty."""
    if repository.list_documents():
        return 0
    if not docs_dir.is_dir():
        logger.warning(
            "Sample docs directory not found; skipping Gradio auto-seed",
            extra={"docs_dir": str(docs_dir)},
        )
        return 0

    seeded = 0
    for spec in SAMPLE_CORPUS_SPECS:
        file_path = docs_dir / spec.filename
        if not file_path.is_file():
            continue
        pipeline.ingest_file(
            file_path,
            workspace_id="default",
            allowed_roles=spec.allowed_roles,
            version=spec.version,
            effective_date=spec.effective_date,
            status=cast(DocumentStatus, spec.status),
        )
        seeded += 1
    logger.info("Auto-seeded sample corpus for Gradio demo", extra={"seeded_documents": seeded})
    return seeded


def create_demo_runtime(
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
    repository: DocumentRepository | None = None,
    reranker: Reranker | None = None,
    llm_client: LLMClient | None = None,
    docs_dir: Path = DEFAULT_SAMPLE_DOCS_DIR,
    auto_seed: bool = True,
) -> KnowFlowDemoRuntime:
    """Construct KnowFlow services in-process and optionally auto-seed sample policies."""
    active_settings = settings or build_demo_settings()
    configure_logging(
        level="DEBUG" if active_settings.debug else "INFO",
        secret_values=active_settings.secret_values(),
    )

    active_embedder: Embedder = embedder or LocalBGEEmbedder(
        model_name=active_settings.embedding_model,
    )
    active_vector_store: VectorStore = vector_store or QdrantVectorStore(
        location=active_settings.qdrant_path,
        url=active_settings.qdrant_url,
        vector_size=active_embedder.dimension,
    )
    active_repository: DocumentRepository = repository or DocumentRepository(
        database_url=active_settings.database_url,
    )
    active_reranker: Reranker = reranker or LocalCrossEncoderReranker()
    retriever = HybridRetriever(
        embedder=active_embedder,
        vector_store=active_vector_store,
        bm25_index=BM25Index(),
        reranker=active_reranker,
    )

    api_key = (
        active_settings.gemini_api_key.get_secret_value()
        if active_settings.gemini_api_key is not None
        else None
    )
    active_llm: LLMClient = llm_client or GeminiClient(
        api_key=api_key,
        model=active_settings.gemini_model,
    )
    chunker = TextChunker(
        chunk_size=active_settings.chunk_size,
        chunk_overlap=active_settings.chunk_overlap,
    )
    pipeline = IngestionPipeline(
        embedder=active_embedder,
        vector_store=active_vector_store,
        chunker=chunker,
        repository=active_repository,
    )
    qa_service = QAService(
        embedder=active_embedder,
        vector_store=active_vector_store,
        llm_client=active_llm,
        retriever=retriever,
        default_top_k=active_settings.retrieval_top_k,
        default_retrieval_mode="hybrid_rerank",
    )
    orchestrator = AgenticOrchestrator(
        retriever=retriever,
        llm_client=active_llm,
        default_top_k=active_settings.retrieval_top_k,
    )

    if auto_seed:
        seed_sample_corpus_if_empty(
            pipeline=pipeline,
            repository=active_repository,
            docs_dir=docs_dir,
        )

    return KnowFlowDemoRuntime(
        settings=active_settings,
        repository=active_repository,
        vector_store=active_vector_store,
        pipeline=pipeline,
        qa_service=qa_service,
        orchestrator=orchestrator,
    )


def get_runtime() -> KnowFlowDemoRuntime:
    """Return the process-wide lazy-initialized KnowFlowDemoRuntime."""
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = create_demo_runtime()
    return _RUNTIME


def format_answer_markdown(
    *,
    answer: str,
    authoritative_source: str | None = None,
    abstained: bool = False,
) -> str:
    """Format the grounded answer with an authoritative source badge or abstention alert."""
    if abstained:
        return f"> **Safe Abstention — Insufficient Evidence**\n>\n> {answer}"
    if authoritative_source:
        return f"**Authoritative Source:** `{authoritative_source}`\n\n{answer}"
    return answer


def format_conflicts_markdown(conflicts: Sequence[ConflictItem | dict[str, Any]]) -> str:
    """Render detected multi-document contradictions as Markdown alert blocks."""
    if not conflicts:
        return "_No question-relevant policy conflicts detected._"

    blocks: list[str] = []
    for item in conflicts:
        raw = item.model_dump() if isinstance(item, ConflictItem) else dict(item)
        card = format_conflict_card(raw)
        blocks.append(
            f"### Conflict: {card['topic']}\n"
            f"- **`{card['doc_a_label']}`**: {card['doc_a_value']}\n"
            f"- **`{card['doc_b_label']}`**: {card['doc_b_value']}\n"
            f"- **Authoritative Policy**: `{card['authoritative_doc']}` — "
            f"{card['resolution_reason']}"
        )
    return "\n\n---\n\n".join(blocks)


def format_structured_markdown(payload: dict[str, Any] | None) -> str:
    """Render structured enterprise payloads as clean Markdown tables."""
    if not payload or not isinstance(payload, dict):
        return "_Select a structured output format in Agentic mode to view tabular extraction._"

    fmt = str(payload.get("format", ""))
    if fmt == "comparison_matrix":
        rows = payload.get("rows") or []
        if not rows:
            return "_No comparison rows extracted._"
        lines = [
            "| Topic | Document | Rule Value | Effective | Status | Authority | Citation |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in rows:
            auth = "Authoritative" if row.get("authoritative") else "Superseded"
            lines.append(
                f"| {row.get('topic', '')} | `{row.get('document', '')}` | "
                f"{row.get('rule_value', '')} | {row.get('effective_date') or '—'} | "
                f"{row.get('status', '')} | {auth} | `{row.get('citation', '')}` |"
            )
        return "\n".join(lines)

    if fmt == "version_changelog":
        changes = payload.get("changes") or []
        header = (
            f"**Version Transition:** `{payload.get('old_version', 'N/A')}` -> "
            f"`{payload.get('new_version', 'N/A')}`\n\n"
        )
        if not changes:
            return header + "_No rule changes extracted._"
        lines = [
            "| Change | Topic | Previous Rule | New Rule | Citation |",
            "| --- | --- | --- | --- | --- |",
        ]
        for chg in changes:
            lines.append(
                f"| `{chg.get('change_type', '')}` | {chg.get('topic', '')} | "
                f"{chg.get('previous_rule') or '—'} | {chg.get('new_rule') or '—'} | "
                f"`{chg.get('citation', '')}` |"
            )
        return header + "\n".join(lines)

    if fmt == "compliance_checklist":
        items = payload.get("items") or []
        if not items:
            return "_No compliance checklist items extracted._"
        lines = [
            "| Requirement | Owner Role | Deadline / Frequency | Source Citation |",
            "| --- | --- | --- | --- |",
        ]
        for item in items:
            lines.append(
                f"| {item.get('requirement', '')} | {item.get('owner_role', '')} | "
                f"{item.get('deadline_or_frequency', '')} | `{item.get('source_citation', '')}` |"
            )
        return "\n".join(lines)

    return "_No structured output available._"


def format_citations_md(citations: Sequence[Citation | dict[str, Any]]) -> str:
    """Render page-level citations as a numbered Markdown list."""
    if not citations:
        return "_No page-level citations._"
    raw_list = [c.model_dump() if isinstance(c, Citation) else dict(c) for c in citations]
    return "\n".join(format_citations_markdown(raw_list))


def format_trace_markdown(
    *,
    route: str,
    retrieval_mode: str,
    retry_count: int,
    retrieved_chunk_count: int,
    verification_passed: bool | None,
    latency_ms: float,
    sub_queries: Sequence[str] = (),
) -> str:
    """Format execution trace details for the collapsible trace accordion."""
    verified_label = (
        "N/A (Baseline)"
        if verification_passed is None
        else ("Passed" if verification_passed else "Failed")
    )
    lines = [
        f"- **Route:** `{route}`",
        f"- **Retrieval Mode:** `{retrieval_mode}`",
        f"- **Retries:** `{retry_count}`",
        f"- **Retrieved Chunks:** `{retrieved_chunk_count}`",
        f"- **Verification:** `{verified_label}`",
        f"- **Latency:** `{latency_ms:.1f} ms`",
    ]
    if sub_queries:
        lines.append("- **Sub-Queries:** " + "; ".join(f"`{q}`" for q in sub_queries))
    return "\n".join(lines)


def format_registry_markdown(documents: Sequence[DocumentMetadata]) -> str:
    """Format the SQLite document registry as a Markdown table."""
    if not documents:
        return "_No documents indexed yet._"
    lines = [
        "| Filename | Version | Effective Date | Status | Allowed Roles | Chunks |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]
    for doc in documents:
        roles = ", ".join(doc.allowed_roles)
        lines.append(
            f"| `{doc.filename}` | `v{doc.version}` | {doc.effective_date or '—'} | "
            f"`{doc.status}` | {roles} | {doc.chunk_count} |"
        )
    return "\n".join(lines)


def run_query_handler(
    runtime: KnowFlowDemoRuntime,
    *,
    question: str,
    role: str = "Admin",
    engine_mode: str = "Agentic Verified",
    output_format: OutputFormat = "narrative",
    include_archived: bool = True,
    workspace_id: str = "default",
    top_k: int = 5,
) -> tuple[str, str, str, str, str]:
    """Execute a query against the in-process runtime and return formatted Markdown sections."""
    cleaned = question.strip()
    if not cleaned:
        return (
            "_Enter a policy question to begin._",
            "_No conflicts._",
            "_No structured output._",
            "_No citations._",
            "_No execution trace._",
        )

    filters = RetrievalFilter(
        workspace_id=workspace_id.strip() or "default",
        role=role.strip() or "All",
        include_archived=include_archived,
    )

    try:
        if engine_mode == "Agentic Verified":
            resp = runtime.orchestrator.run(
                cleaned,
                filters=filters,
                top_k=top_k,
                output_format=output_format,
            )
            runtime.repository.record_audit_log(
                user_role=filters.role,
                workspace_id=filters.workspace_id,
                question=cleaned,
                route_taken=resp.route,
                retrieved_doc_ids=[c.doc_id for c in resp.retrieved_chunks],
                abstained=resp.abstained,
                conflict_count=len(resp.conflicts),
                latency_ms=resp.trace.latency_ms,
            )
            return (
                format_answer_markdown(
                    answer=resp.answer,
                    authoritative_source=resp.authoritative_source,
                    abstained=resp.abstained,
                ),
                format_conflicts_markdown(resp.conflicts),
                format_structured_markdown(resp.structured_payload),
                format_citations_md(resp.citations),
                format_trace_markdown(
                    route=resp.trace.route,
                    retrieval_mode=resp.trace.retrieval_mode,
                    retry_count=resp.trace.retry_count,
                    retrieved_chunk_count=resp.trace.retrieved_chunk_count,
                    verification_passed=resp.trace.verification_passed,
                    latency_ms=resp.trace.latency_ms,
                    sub_queries=resp.trace.sub_queries,
                ),
            )

        base_resp = runtime.qa_service.answer(
            cleaned,
            top_k=top_k,
            retrieval_mode="hybrid_rerank",
            filters=filters,
        )
        abstained = (
            not base_resp.retrieved_chunks
            or base_resp.answer.strip() == INSUFFICIENT_EVIDENCE_MESSAGE
        )
        runtime.repository.record_audit_log(
            user_role=filters.role,
            workspace_id=filters.workspace_id,
            question=cleaned,
            route_taken=f"baseline:{base_resp.retrieval_mode}",
            retrieved_doc_ids=[c.doc_id for c in base_resp.retrieved_chunks],
            abstained=abstained,
            conflict_count=0,
            latency_ms=base_resp.latency_ms,
        )
        return (
            format_answer_markdown(answer=base_resp.answer, abstained=abstained),
            "_Conflict detection is enabled in Agentic Verified mode._",
            "_Structured outputs are enabled in Agentic Verified mode._",
            format_citations_md(base_resp.citations),
            format_trace_markdown(
                route=f"baseline:{base_resp.retrieval_mode}",
                retrieval_mode=base_resp.retrieval_mode,
                retry_count=0,
                retrieved_chunk_count=len(base_resp.retrieved_chunks),
                verification_passed=None,
                latency_ms=base_resp.latency_ms,
            ),
        )
    except LLMConfigurationError as exc:
        msg = f"> **Configuration Required:** {exc}"
        return msg, "_Unavailable._", "_Unavailable._", "_Unavailable._", "_Unavailable._"


def upload_document_handler(
    runtime: KnowFlowDemoRuntime,
    *,
    file_path: str | Path | None,
    allowed_roles: Sequence[str] | str = ("All",),
    version: str = "1.0",
    effective_date: str = "",
    status: DocumentStatus = "active",
    workspace_id: str = "default",
) -> tuple[str, str]:
    """Ingest an uploaded policy document and return (status_message, registry_markdown)."""
    docs_md = format_registry_markdown(runtime.repository.list_documents())
    if not file_path:
        return "Select a `.pdf`, `.docx`, or `.txt` file first.", docs_md

    path = Path(file_path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        return f"Unsupported file type `{path.suffix}`. Supported: {supported}.", docs_md

    try:
        result = runtime.pipeline.ingest_file(
            path,
            workspace_id=workspace_id.strip() or "default",
            allowed_roles=allowed_roles,
            version=version.strip() or "1.0",
            effective_date=effective_date.strip() or None,
            status=status,
        )
    except UnsupportedFileTypeError as exc:
        return str(exc), docs_md

    updated_md = format_registry_markdown(runtime.repository.list_documents())
    return (
        f"Indexed `{result.filename}` (`v{result.version}`, `{result.status}`, "
        f"{result.chunk_count} chunks).",
        updated_md,
    )


def build_demo() -> Any:
    """Build the dark-themed Gradio Blocks interface."""
    import gradio as gr

    theme = gr.themes.Soft(
        primary_hue="indigo",
        neutral_hue="slate",
    )

    with gr.Blocks(
        title="KnowFlow AI — Enterprise Document Intelligence",
        theme=theme,
        css=DARK_CSS,
    ) as blocks:
        gr.HTML(
            """
            <div class="kf-banner">
              <h1 style="margin:0;color:#f8fafc;font-size:1.5rem;">
                KnowFlow AI — Enterprise Document Intelligence
              </h1>
              <p style="margin:6px 0 0;color:#94a3b8;font-size:0.9rem;">
                RBAC Pre-Filtered Hybrid RAG · LangGraph Conflict &amp; Version Authority
                Verification · Structured Enterprise Outputs
              </p>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Intelligence Chat"):
                with gr.Row():
                    role_dd = gr.Dropdown(
                        choices=list(AVAILABLE_ROLES),
                        value="Admin",
                        label="Active RBAC Role",
                    )
                    engine_radio = gr.Radio(
                        choices=["Agentic Verified", "Fast Baseline"],
                        value="Agentic Verified",
                        label="Engine Mode",
                    )
                    format_dd = gr.Dropdown(
                        choices=list(OUTPUT_FORMATS),
                        value="narrative",
                        label="Output Format",
                    )
                    include_archived_cb = gr.Checkbox(
                        value=True,
                        label="Include Archived Policies",
                    )

                question_box = gr.Textbox(
                    label="Ask a Policy, Compliance, or Version-Comparison Question",
                    placeholder="Compare annual vacation days in the 2024 handbook vs 2026 policy.",
                    lines=3,
                )

                # Wire quick demo buttons cleanly to populate question_box + format_dd
                with gr.Row():
                    demo_btns: list[tuple[Any, str, OutputFormat]] = []
                    for label, (sample_q, sample_fmt) in DEMO_QUESTIONS.items():
                        demo_btns.append((gr.Button(label, size="sm"), sample_q, sample_fmt))
                for btn, sample_q, sample_fmt in demo_btns:
                    btn.click(
                        fn=lambda q=sample_q, f=sample_fmt: (q, f),
                        inputs=[],
                        outputs=[question_box, format_dd],
                    )

                run_btn = gr.Button("Run Intelligence Query", variant="primary")

                answer_md = gr.Markdown(label="Grounded Answer")
                conflicts_md = gr.Markdown(label="Policy Conflict Alerts")
                structured_md = gr.Markdown(label="Structured Enterprise Output")
                citations_md = gr.Markdown(label="Page-Level Citations")
                with gr.Accordion("Execution Trace", open=False):
                    trace_md = gr.Markdown()

                def _on_query(
                    question: str,
                    role: str,
                    engine_mode: str,
                    output_format: str,
                    include_archived: bool,
                ) -> tuple[str, str, str, str, str]:
                    return run_query_handler(
                        get_runtime(),
                        question=question,
                        role=role,
                        engine_mode=engine_mode,
                        output_format=cast(OutputFormat, output_format),
                        include_archived=include_archived,
                    )

                run_btn.click(
                    fn=_on_query,
                    inputs=[
                        question_box,
                        role_dd,
                        engine_radio,
                        format_dd,
                        include_archived_cb,
                    ],
                    outputs=[answer_md, conflicts_md, structured_md, citations_md, trace_md],
                )

            with gr.Tab("Documents & Upload"):
                with gr.Row():
                    upload_file = gr.File(
                        label="Upload Policy (.pdf, .docx, .txt)",
                        file_types=[".pdf", ".docx", ".txt"],
                        type="filepath",
                    )
                    with gr.Column():
                        upload_roles = gr.CheckboxGroup(
                            choices=list(AVAILABLE_ROLES),
                            value=["All"],
                            label="Allowed Roles",
                        )
                        upload_version = gr.Textbox(value="1.0", label="Version")
                        upload_date = gr.Textbox(
                            value="",
                            placeholder="YYYY-MM-DD",
                            label="Effective Date",
                        )
                        upload_status = gr.Dropdown(
                            choices=["active", "archived"],
                            value="active",
                            label="Status",
                        )
                        upload_btn = gr.Button("Upload & Index", variant="primary")

                upload_feedback = gr.Markdown()
                registry_md = gr.Markdown(
                    value="_Click Refresh Registry or run a query to view indexed policies._"
                )
                refresh_btn = gr.Button("Refresh Registry", size="sm")

                def _on_upload(
                    file_path: str | None,
                    roles: list[str],
                    version: str,
                    eff_date: str,
                    status: str,
                ) -> tuple[str, str]:
                    return upload_document_handler(
                        get_runtime(),
                        file_path=file_path,
                        allowed_roles=roles or ["All"],
                        version=version,
                        effective_date=eff_date,
                        status=cast(DocumentStatus, status),
                    )

                upload_btn.click(
                    fn=_on_upload,
                    inputs=[
                        upload_file,
                        upload_roles,
                        upload_version,
                        upload_date,
                        upload_status,
                    ],
                    outputs=[upload_feedback, registry_md],
                )
                refresh_btn.click(
                    fn=lambda: format_registry_markdown(get_runtime().repository.list_documents()),
                    inputs=[],
                    outputs=[registry_md],
                )

        blocks.load(
            fn=lambda: format_registry_markdown(get_runtime().repository.list_documents()),
            inputs=[],
            outputs=[registry_md],
        )

    return blocks


try:
    demo: Any = build_demo()
except ImportError:
    demo = None


def launch_demo() -> None:
    """Launch the Gradio Space server."""
    app_demo = demo if demo is not None else build_demo()
    app_demo.launch(ssr_mode=False)


if __name__ == "__main__":
    if demo is None:
        demo = build_demo()
    demo.launch(ssr_mode=False)
