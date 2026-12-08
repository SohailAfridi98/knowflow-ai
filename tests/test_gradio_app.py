"""Offline tests for the Hugging Face Gradio Space entrypoint (app.py)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import app as gradio_app

from knowflow.agents.graph import REWRITE_SYSTEM_PROMPT, VERIFICATION_SYSTEM_PROMPT
from knowflow.agents.query_router import ROUTER_SYSTEM_PROMPT
from knowflow.agents.structured_outputs import (
    COMPARISON_MATRIX_SYSTEM_PROMPT,
    COMPLIANCE_CHECKLIST_SYSTEM_PROMPT,
    VERSION_CHANGELOG_SYSTEM_PROMPT,
)
from knowflow.core.config import Settings
from knowflow.database.repository import DocumentRepository
from knowflow.llm.gemini_client import GeminiClient
from knowflow.retrieval.vector_store import QdrantVectorStore
from tests.conftest import DeterministicFakeEmbedder, DeterministicFakeReranker


class MockSpaceLLM:
    """Deterministic offline LLM mock for testing app.py handlers."""

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        if system_prompt == ROUTER_SYSTEM_PROMPT:
            return json.dumps(
                {
                    "route": "multi_doc_compare",
                    "sub_queries": [
                        "annual vacation days 2024 handbook",
                        "annual vacation days 2026 HR leave policy",
                    ],
                    "reason": "Multi-doc comparison.",
                }
            )
        if system_prompt == REWRITE_SYSTEM_PROMPT:
            return "annual vacation leave 2024 2026"
        if system_prompt == VERIFICATION_SYSTEM_PROMPT:
            return json.dumps(
                {
                    "supported": True,
                    "abstain": False,
                    "authoritative_source": "hr_leave_policy_2026.txt",
                    "conflicts": [
                        {
                            "topic": "Annual vacation allowance",
                            "doc_a": "employee_handbook_2024.txt",
                            "value_a": "20 days",
                            "doc_b": "hr_leave_policy_2026.txt",
                            "value_b": "24 days",
                            "authoritative_doc": "hr_leave_policy_2026.txt",
                            "resolution_reason": "Active 2026 policy supersedes 2024 handbook.",
                        }
                    ],
                }
            )
        if system_prompt == COMPARISON_MATRIX_SYSTEM_PROMPT:
            return json.dumps(
                {
                    "format": "comparison_matrix",
                    "rows": [
                        {
                            "topic": "Annual vacation",
                            "document": "employee_handbook_2024.txt",
                            "rule_value": "20 days",
                            "effective_date": "2024-01-01",
                            "status": "archived",
                            "authoritative": False,
                            "citation": "[employee_handbook_2024.txt, p. 1]",
                        },
                        {
                            "topic": "Annual vacation",
                            "document": "hr_leave_policy_2026.txt",
                            "rule_value": "24 days",
                            "effective_date": "2026-01-01",
                            "status": "active",
                            "authoritative": True,
                            "citation": "[hr_leave_policy_2026.txt, p. 1]",
                        },
                    ],
                }
            )
        if system_prompt == VERSION_CHANGELOG_SYSTEM_PROMPT:
            return json.dumps(
                {
                    "format": "version_changelog",
                    "old_version": "2024.1",
                    "new_version": "2026.1",
                    "changes": [
                        {
                            "change_type": "modified",
                            "topic": "Carryover deadline",
                            "previous_rule": "March 31",
                            "new_rule": "June 30",
                            "citation": "[hr_leave_policy_2026.txt, p. 1]",
                        }
                    ],
                }
            )
        if system_prompt == COMPLIANCE_CHECKLIST_SYSTEM_PROMPT:
            return json.dumps(
                {
                    "format": "compliance_checklist",
                    "items": [
                        {
                            "requirement": "Submit itemized receipts over $25",
                            "owner_role": "Employee",
                            "deadline_or_frequency": "30 calendar days",
                            "source_citation": "[expense_policy_2025.txt, p. 2]",
                        }
                    ],
                }
            )
        return (
            "The 2026 policy grants 24 days [hr_leave_policy_2026.txt, p. 1], "
            "updating the 2024 handbook's 20 days [employee_handbook_2024.txt, p. 1]."
        )


def test_requirements_txt_includes_explicit_runtime_packages_and_gradio() -> None:
    reqs = Path("requirements.txt").read_text(encoding="utf-8")
    assert "-e ." not in reqs
    for pkg in (
        "fastapi",
        "uvicorn",
        "pydantic-settings",
        "pymupdf",
        "python-docx",
        "sentence-transformers",
        "qdrant-client",
        "google-genai",
        "python-multipart",
        "rank-bm25",
        "sqlalchemy",
        "langgraph",
        "gradio>=5.0.0,<6.0.0",
    ):
        assert pkg in reqs


def test_gradio_module_level_demo_and_lazy_init(monkeypatch: Any) -> None:
    # Importing app.py must expose module-level `demo` without eager runtime/model init.
    assert hasattr(gradio_app, "demo")
    assert gradio_app._RUNTIME is None

    # Verify build_demo() passes Gradio 5 `theme` and `css` to gr.Blocks and returns the Blocks obj
    captured_blocks_kwargs: dict[str, Any] = {}

    class _DummyComponent:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.args = args
            self.kwargs = kwargs

        def __enter__(self) -> _DummyComponent:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def click(self, *args: Any, **kwargs: Any) -> None:
            return None

        def load(self, *args: Any, **kwargs: Any) -> None:
            return None

    class _DummyBlocks(_DummyComponent):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            captured_blocks_kwargs.update(kwargs)
            self.launch_kwargs: dict[str, Any] = {}

        def launch(self, *args: Any, **kwargs: Any) -> None:
            self.launch_kwargs.update(kwargs)

    fake_gr = types.ModuleType("gradio")
    fake_gr.themes = types.SimpleNamespace(Soft=lambda **kw: ("SoftTheme", kw))
    fake_gr.Blocks = _DummyBlocks
    for name in (
        "HTML",
        "Tabs",
        "Tab",
        "Row",
        "Column",
        "Dropdown",
        "Radio",
        "Checkbox",
        "CheckboxGroup",
        "Textbox",
        "Button",
        "Markdown",
        "Accordion",
        "File",
    ):
        setattr(fake_gr, name, _DummyComponent)

    monkeypatch.setitem(sys.modules, "gradio", fake_gr)
    built_demo = gradio_app.build_demo()
    assert isinstance(built_demo, _DummyBlocks)
    assert captured_blocks_kwargs["theme"][0] == "SoftTheme"
    assert captured_blocks_kwargs["css"] == gradio_app.DARK_CSS
    assert gradio_app._RUNTIME is None

    monkeypatch.setattr(gradio_app, "demo", built_demo)
    gradio_app.launch_demo()
    assert built_demo.launch_kwargs == {"ssr_mode": False}


def test_maybe_gpu_decorator_passthrough_and_spaces_wrapping(monkeypatch: Any) -> None:
    def sample_fn(x: int) -> int:
        return x + 1

    # Without `spaces`, decorator returns function unchanged
    monkeypatch.setattr(gradio_app, "spaces", None)
    assert gradio_app._maybe_gpu(sample_fn) is sample_fn

    # With a mock `spaces.GPU`, decorator wraps via spaces.GPU(fn)
    wrapped_calls: list[Any] = []

    def fake_gpu(fn: Any) -> Any:
        wrapped_calls.append(fn)

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            return fn(*args, **kwargs) * 10

        return _wrapped

    monkeypatch.setattr(gradio_app, "spaces", types.SimpleNamespace(GPU=fake_gpu))
    decorated = gradio_app._maybe_gpu(sample_fn)
    assert wrapped_calls == [sample_fn]
    assert decorated(2) == 30


def test_gradio_runtime_auto_seeds_and_runs_agentic_and_baseline_queries(
    tmp_path: Path,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
) -> None:
    db_url = f"sqlite:///{(tmp_path / 'gradio_demo.db').as_posix()}"
    settings = Settings(_env_file=None, qdrant_path=":memory:", database_url=db_url)
    runtime = gradio_app.create_demo_runtime(
        settings=settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=DocumentRepository(database_url=db_url),
        reranker=fake_reranker,
        llm_client=MockSpaceLLM(),
        docs_dir=Path("evals/sample_docs"),
        auto_seed=True,
    )

    docs = runtime.repository.list_documents()
    assert len(docs) == 4
    registry_md = gradio_app.format_registry_markdown(docs)
    assert "hr_leave_policy_2026.txt" in registry_md

    # Agentic Verified mode with comparison_matrix
    answer_md, conflicts_md, structured_md, citations_md, trace_md = gradio_app.run_query_handler(
        runtime,
        question="Compare annual vacation days in the 2024 handbook vs 2026 HR leave policy.",
        role="HR",
        engine_mode="Agentic Verified",
        output_format="comparison_matrix",
        include_archived=True,
    )
    assert "Authoritative Source:** `hr_leave_policy_2026.txt`" in answer_md
    assert "Conflict: Annual vacation allowance" in conflicts_md
    assert "| Topic | Document | Rule Value |" in structured_md
    assert "hr_leave_policy_2026.txt" in citations_md
    assert "`multi_doc_compare`" in trace_md

    # Fast Baseline mode
    b_answer, b_conflicts, b_struct, _b_cites, b_trace = gradio_app.run_query_handler(
        runtime,
        question="How many annual vacation days do employees get?",
        role="All",
        engine_mode="Fast Baseline",
    )
    assert "24 days" in b_answer
    assert "Agentic Verified mode" in b_conflicts
    assert "Agentic Verified mode" in b_struct
    assert "baseline:hybrid_rerank" in b_trace

    # Audit logs captured both queries
    assert len(runtime.repository.list_audit_logs()) == 2
    runtime.repository.close()


def test_gradio_upload_handler_and_missing_api_key_handling(
    tmp_path: Path,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
    memory_vector_store: QdrantVectorStore,
) -> None:
    db_url = f"sqlite:///{(tmp_path / 'gradio_upload.db').as_posix()}"
    settings = Settings(_env_file=None, qdrant_path=":memory:", database_url=db_url)
    runtime = gradio_app.create_demo_runtime(
        settings=settings,
        embedder=fake_embedder,
        vector_store=memory_vector_store,
        repository=DocumentRepository(database_url=db_url),
        reranker=fake_reranker,
        llm_client=GeminiClient(api_key=None),
        auto_seed=False,
    )

    sample_file = tmp_path / "security_policy_2026.txt"
    sample_file.write_text("## Security\nEnable MFA on all accounts.", encoding="utf-8")

    msg, reg_md = gradio_app.upload_document_handler(
        runtime,
        file_path=sample_file,
        allowed_roles=["Engineering", "Admin"],
        version="2026.1",
        effective_date="2026-03-01",
        status="active",
    )
    assert "Indexed `security_policy_2026.txt`" in msg
    assert "security_policy_2026.txt" in reg_md

    bad_file = tmp_path / "sheet.csv"
    bad_file.write_text("a,b\n1,2", encoding="utf-8")
    err_msg, _ = gradio_app.upload_document_handler(runtime, file_path=bad_file)
    assert "Unsupported file type" in err_msg

    # Missing GEMINI_API_KEY returns clean banner rather than crashing UI
    ans_md, *_ = gradio_app.run_query_handler(
        runtime,
        question="What is the MFA security policy?",
        role="Admin",
        engine_mode="Agentic Verified",
    )
    assert "GEMINI_API_KEY" in ans_md
    runtime.repository.close()


def test_gradio_structured_markdown_helpers() -> None:
    vc_md = gradio_app.format_structured_markdown(
        {
            "format": "version_changelog",
            "old_version": "2024.1",
            "new_version": "2026.1",
            "changes": [
                {
                    "change_type": "modified",
                    "topic": "Carryover",
                    "previous_rule": "5 days",
                    "new_rule": "8 days",
                    "citation": "[hr_leave_policy_2026.txt, p. 1]",
                }
            ],
        }
    )
    assert "`2024.1` -> `2026.1`" in vc_md
    assert "| `modified` | Carryover |" in vc_md

    cc_md = gradio_app.format_structured_markdown(
        {
            "format": "compliance_checklist",
            "items": [
                {
                    "requirement": "Report lost laptops",
                    "owner_role": "Employee",
                    "deadline_or_frequency": "Within 4 hours",
                    "source_citation": "[employee_handbook_2024.txt, p. 2]",
                }
            ],
        }
    )
    assert "Report lost laptops" in cc_md
    assert "Within 4 hours" in cc_md
