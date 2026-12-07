"""Interactive Streamlit dashboard for KnowFlow AI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import streamlit as st

from knowflow.ui.client import (
    AVAILABLE_ROLES,
    DEFAULT_API_BASE_URL,
    OUTPUT_FORMATS,
    KnowFlowAPIClient,
    KnowFlowAPIError,
    build_trace_summary,
    extract_structured_rows,
    format_citations_markdown,
    format_conflict_card,
)

SAMPLE_QUESTIONS: tuple[str, ...] = (
    (
        "How many annual vacation days do full-time employees get? "
        "Compare the 2024 handbook with the 2026 HR leave policy."
    ),
    (
        "How did the deadline for using carried-over annual vacation days "
        "change in the 2026 HR leave update?"
    ),
    (
        "What are the itemized receipt requirements, approval thresholds, "
        "and submission deadlines for expenses?"
    ),
    "What percentage does Northstar Systems match for employee 401(k) retirement contributions?",
)


def _render_sidebar(client: KnowFlowAPIClient) -> tuple[str, str]:
    st.sidebar.title("KnowFlow AI")
    st.sidebar.caption("Enterprise Document Intelligence")

    api_url = st.sidebar.text_input(
        "API Base URL",
        value=st.session_state.get("api_base_url", DEFAULT_API_BASE_URL),
        key="api_base_url_input",
    ).strip()
    if api_url:
        st.session_state["api_base_url"] = api_url
        client.base_url = api_url.rstrip("/")

    try:
        health = client.health()
        status_label = health.get("status", "ok")
        env_label = health.get("environment", "")
        st.sidebar.success(f"Backend: {status_label} ({env_label})")
    except KnowFlowAPIError as exc:
        st.sidebar.error(f"Backend unreachable: {exc.detail}")

    st.sidebar.divider()
    st.sidebar.subheader("Access Context (RBAC)")
    role = st.sidebar.selectbox("Active Role", options=AVAILABLE_ROLES, index=0)
    workspace_id = st.sidebar.text_input("Workspace ID", value="default").strip() or "default"

    st.sidebar.divider()
    st.sidebar.subheader("Demo Corpus")
    if st.sidebar.button("Load Sample Enterprise Corpus", use_container_width=True):
        try:
            with st.spinner("Indexing 4 sample enterprise policies..."):
                ingested = client.load_sample_corpus(
                    docs_dir=Path("evals/sample_docs"),
                    workspace_id=workspace_id,
                )
            st.sidebar.success(f"Indexed {len(ingested)} sample policies into '{workspace_id}'.")
            st.rerun()
        except (KnowFlowAPIError, FileNotFoundError) as exc:
            st.sidebar.error(str(exc))

    st.sidebar.divider()
    st.sidebar.subheader("Upload Policy Document")
    with st.sidebar.form("upload_doc_form", clear_on_submit=True):
        uploaded_file = st.file_uploader(
            "Document (.pdf, .docx, .txt)",
            type=["pdf", "docx", "txt"],
        )
        version = st.text_input("Version", value="1.0")
        effective_date = st.text_input("Effective Date (YYYY-MM-DD)", value="")
        doc_status = st.selectbox("Status", options=["active", "archived"], index=0)
        allowed_roles = st.multiselect(
            "Allowed Roles",
            options=list(AVAILABLE_ROLES),
            default=["All"],
        )
        submitted = st.form_submit_button("Upload & Index", use_container_width=True)
        if submitted:
            if uploaded_file is None:
                st.warning("Select a PDF, DOCX, or TXT file first.")
            else:
                try:
                    with st.spinner(f"Ingesting {uploaded_file.name}..."):
                        res = client.upload_document(
                            filename=uploaded_file.name,
                            content=uploaded_file.getvalue(),
                            workspace_id=workspace_id,
                            allowed_roles=allowed_roles or ["All"],
                            version=version,
                            effective_date=effective_date or None,
                            status=doc_status,
                        )
                    st.success(f"Indexed {res['filename']} ({res['chunk_count']} chunks).")
                    st.rerun()
                except KnowFlowAPIError as exc:
                    st.error(f"Upload failed: {exc.detail}")

    st.sidebar.divider()
    st.sidebar.subheader(f"Document Registry ({workspace_id})")
    try:
        docs = client.list_documents(workspace_id=workspace_id)
    except KnowFlowAPIError as exc:
        st.sidebar.error(f"Failed to load documents: {exc.detail}")
        docs = []

    if not docs:
        st.sidebar.info("No documents indexed in this workspace yet.")
    else:
        for doc in docs:
            doc_id = doc["doc_id"]
            status_val = doc.get("status", "active")
            next_status = "archived" if status_val == "active" else "active"
            roles_badge = ", ".join(doc.get("allowed_roles", ["All"]))
            with st.sidebar.container(border=True):
                st.markdown(f"**{doc['filename']}** `v{doc.get('version', '1.0')}`")
                st.caption(
                    f"Status: **{status_val}** | Roles: {roles_badge} | "
                    f"Chunks: {doc.get('chunk_count', 0)}"
                )
                col_toggle, col_del = st.columns(2)
                if col_toggle.button(
                    f"Set {next_status}",
                    key=f"toggle_{doc_id}",
                    use_container_width=True,
                ):
                    try:
                        client.update_document_status(doc_id, next_status)
                        st.rerun()
                    except KnowFlowAPIError as exc:
                        st.error(exc.detail)
                if col_del.button("Delete", key=f"delete_{doc_id}", use_container_width=True):
                    try:
                        client.delete_document(doc_id)
                        st.rerun()
                    except KnowFlowAPIError as exc:
                        st.error(exc.detail)

    return role, workspace_id


def _render_response(response: dict[str, Any], *, is_agentic: bool) -> None:
    abstained = bool(response.get("abstained", False))
    authoritative_source = response.get("authoritative_source")

    if abstained:
        st.warning(response.get("answer", "Insufficient evidence."))
    else:
        st.markdown("### Grounded Answer")
        if authoritative_source:
            st.caption(f"Authoritative Source: **`{authoritative_source}`**")
        st.markdown(response.get("answer", ""))

    conflicts = response.get("conflicts") or []
    if conflicts:
        st.markdown("### Policy Conflict Alerts")
        for conflict in conflicts:
            card = format_conflict_card(conflict)
            with st.container(border=True):
                st.warning(f"Conflict Detected: **{card['topic']}**")
                col_a, col_b = st.columns(2)
                col_a.markdown(f"**{card['doc_a_label']}**\n\n{card['doc_a_value']}")
                col_b.markdown(f"**{card['doc_b_label']}**\n\n{card['doc_b_value']}")
                st.success(
                    f"Authoritative Policy: **`{card['authoritative_doc']}`** — "
                    f"{card['resolution_reason']}"
                )

    structured_payload = response.get("structured_payload")
    fmt, rows, meta = extract_structured_rows(structured_payload)
    if fmt and rows:
        st.markdown(f"### Structured Output (`{fmt}`)")
        if fmt == "version_changelog" and meta:
            st.caption(f"Comparing `{meta['old_version']}` → `{meta['new_version']}`")
        st.dataframe(rows, use_container_width=True, hide_index=True)

    citations = response.get("citations") or []
    if citations:
        st.markdown("### Page-Level Citations")
        for line in format_citations_markdown(citations):
            st.markdown(line)

    trace = build_trace_summary(response, is_agentic=is_agentic)
    with st.expander("Execution Trace & Retrieved Chunks", expanded=False):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Route", str(trace["route"]))
        m2.metric("Retries", int(trace["retry_count"]))
        m3.metric("Retrieved Chunks", int(trace["retrieved_chunk_count"]))
        m4.metric("Latency (ms)", f"{trace['latency_ms']:.1f}")

        st.caption(
            f"Retrieval Mode: `{trace['retrieval_mode']}` | "
            f"Verification Passed: `{trace['verification_passed']}`"
        )
        if trace["sub_queries"]:
            st.markdown("**Sub-Queries:**")
            for sub_q in trace["sub_queries"]:
                st.markdown(f"- {sub_q}")

        retrieved_chunks = response.get("retrieved_chunks") or []
        if retrieved_chunks:
            st.markdown("**Retrieved Evidence Excerpts:**")
            for chunk in retrieved_chunks:
                header = (
                    f"`{chunk.get('filename')}` (p. {chunk.get('page_number')}, "
                    f"status={chunk.get('status', 'active')}, "
                    f"score={chunk.get('score', 0.0):.4f})"
                )
                st.markdown(f"- {header}: {chunk.get('text', '')[:260]}")


def _render_chat_tab(client: KnowFlowAPIClient, *, role: str, workspace_id: str) -> None:
    st.subheader("Enterprise Policy Intelligence Chat")
    st.caption(
        f"Executing as Role **`{role}`** in Workspace **`{workspace_id}`** (RBAC pre-filtered)"
    )

    c1, c2, c3, c4 = st.columns([1.2, 1.4, 1.0, 1.0])
    mode_choice = c1.radio("Engine Mode", options=["Agentic", "Fast Baseline"], horizontal=True)
    is_agentic = mode_choice == "Agentic"

    if is_agentic:
        output_format = c2.selectbox("Output Format", options=OUTPUT_FORMATS, index=0)
        retrieval_mode = "hybrid_rerank"
    else:
        output_format = "narrative"
        retrieval_mode = c2.selectbox(
            "Retrieval Mode",
            options=["hybrid_rerank", "hybrid", "dense", "bm25"],
            index=0,
        )

    include_archived = c3.toggle("Include Archived", value=True)
    top_k = int(c4.number_input("Top-K", min_value=1, max_value=20, value=5, step=1))

    selected_sample = st.selectbox(
        "Quick Demo Questions (optional)",
        options=["", *SAMPLE_QUESTIONS],
        format_func=lambda q: q if q else "Select a sample question...",
    )
    default_question = selected_sample or st.session_state.get("last_question", "")

    with st.form("query_form"):
        question = st.text_area(
            "Ask a policy, compliance, or version-comparison question:",
            value=default_question,
            height=90,
            placeholder="e.g. Compare annual vacation leave in the 2024 handbook vs 2026 policy.",
        )
        run_query = st.form_submit_button("Run Query", type="primary")

    if run_query:
        cleaned_question = question.strip()
        if not cleaned_question:
            st.warning("Enter a question before running.")
        else:
            st.session_state["last_question"] = cleaned_question
            try:
                with st.spinner("Retrieving evidence and verifying answer..."):
                    if is_agentic:
                        response = client.query_agent(
                            question=cleaned_question,
                            role=role,
                            workspace_id=workspace_id,
                            include_archived=include_archived,
                            output_format=output_format,
                            top_k=top_k,
                        )
                    else:
                        response = client.query_baseline(
                            question=cleaned_question,
                            role=role,
                            workspace_id=workspace_id,
                            include_archived=include_archived,
                            retrieval_mode=retrieval_mode,
                            top_k=top_k,
                        )
                st.session_state["last_response"] = response
                st.session_state["last_response_is_agentic"] = is_agentic
            except KnowFlowAPIError as exc:
                st.error(f"Query failed ({exc.status_code or 'network'}): {exc.detail}")

    if "last_response" in st.session_state:
        _render_response(
            st.session_state["last_response"],
            is_agentic=bool(st.session_state.get("last_response_is_agentic", True)),
        )


def _render_audit_logs_tab(client: KnowFlowAPIClient, *, workspace_id: str) -> None:
    st.subheader("Query Audit Logs")

    f1, f2, f3, f4 = st.columns([1.2, 1.2, 0.8, 0.8])
    role_filter = f1.selectbox("Filter by Role", options=["All Roles", *AVAILABLE_ROLES], index=0)
    ws_filter = f2.text_input("Filter by Workspace", value=workspace_id)
    limit = int(f3.number_input("Limit", min_value=5, max_value=200, value=50, step=5))
    f4.write("")
    if f4.button("Refresh", use_container_width=True):
        st.rerun()

    try:
        logs = client.list_audit_logs(
            user_role=None if role_filter == "All Roles" else role_filter,
            workspace_id=ws_filter or None,
            limit=limit,
        )
    except KnowFlowAPIError as exc:
        st.error(f"Could not fetch audit logs: {exc.detail}")
        return

    if not logs:
        st.info("No audit log entries match the selected filters.")
        return

    display_rows: list[dict[str, Any]] = [
        {
            "ID": entry["id"],
            "Timestamp": entry["timestamp"],
            "Role": entry["user_role"],
            "Workspace": entry["workspace_id"],
            "Route": entry["route_taken"],
            "Question": entry["question"],
            "Docs": len(entry.get("retrieved_doc_ids", [])),
            "Conflicts": entry.get("conflict_count", 0),
            "Abstained": entry.get("abstained", False),
            "Latency (ms)": entry.get("latency_ms", 0.0),
        }
        for entry in logs
    ]
    st.dataframe(display_rows, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="KnowFlow AI — Enterprise Document Intelligence",
        layout="wide",
    )
    base_url = st.session_state.get(
        "api_base_url",
        os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL),
    )
    client = KnowFlowAPIClient(base_url=base_url)

    role, workspace_id = _render_sidebar(client)

    tab_chat, tab_audit = st.tabs(["Intelligence Chat", "Audit Logs"])
    with tab_chat:
        _render_chat_tab(client, role=role, workspace_id=workspace_id)
    with tab_audit:
        _render_audit_logs_tab(client, workspace_id=workspace_id)


if __name__ == "__main__":
    main()
