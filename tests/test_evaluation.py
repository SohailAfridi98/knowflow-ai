"""Offline tests for evaluation metric calculations, golden dataset integrity, and ablation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from knowflow.core.config import Settings
from knowflow.evaluation.runner import (
    DEFAULT_DATASET_PATH,
    DEFAULT_DOCS_DIR,
    compute_keyword_hit_rate,
    compute_percentile,
    compute_recall_at_k,
    compute_reciprocal_rank,
    format_ablation_markdown,
    load_golden_dataset,
    run_ablation,
    run_agent_evaluation,
    run_evaluation,
)
from tests.conftest import DeterministicFakeEmbedder, DeterministicFakeReranker


def test_compute_recall_at_k() -> None:
    assert compute_recall_at_k(["a.txt", "b.txt", "c.txt"], ["a.txt", "b.txt"], k=5) == 1.0
    assert compute_recall_at_k(["a.txt", "x.txt", "y.txt"], ["a.txt", "b.txt"], k=2) == 0.5
    assert compute_recall_at_k(["x.txt", "y.txt"], ["a.txt"], k=5) == 0.0
    assert compute_recall_at_k(["a.txt"], [], k=5) is None


def test_compute_reciprocal_rank() -> None:
    assert compute_reciprocal_rank(["a.txt", "b.txt"], ["a.txt"]) == 1.0
    assert compute_reciprocal_rank(["x.txt", "y.txt", "b.txt"], ["b.txt"]) == pytest.approx(1 / 3)
    assert compute_reciprocal_rank(["x.txt", "y.txt"], ["a.txt"]) == 0.0
    assert compute_reciprocal_rank(["a.txt"], []) is None


def test_compute_keyword_hit_rate() -> None:
    assert compute_keyword_hit_rate("Cap is $75 for domestic meals.", ["$75", "domestic"]) == 1.0
    assert compute_keyword_hit_rate("Cap is $75.", ["$75", "international"]) == 0.5
    assert compute_keyword_hit_rate("Anything", []) is None


def test_compute_percentile() -> None:
    assert compute_percentile([], 50) == 0.0
    assert compute_percentile([12.5], 95) == 12.5
    assert compute_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95) == 48.0


def test_golden_dataset_and_sample_docs_integrity() -> None:
    questions = load_golden_dataset(DEFAULT_DATASET_PATH)
    assert len(questions) == 20

    categories = {q.category for q in questions}
    assert categories == {
        "single_doc_lookup",
        "multi_doc_conflict",
        "version_change",
        "unanswerable",
    }

    existing_docs = {p.name for p in DEFAULT_DOCS_DIR.iterdir() if p.is_file()}
    assert len(existing_docs) == 4
    for question in questions:
        for expected in question.expected_sources:
            assert expected in existing_docs, f"Missing sample doc {expected} for {question.id}"
        if question.category == "unanswerable":
            assert question.expected_sources == []


def test_run_evaluation_offline_retrieval_only_writes_report(
    tmp_path: Path,
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
) -> None:
    output_file = tmp_path / "phase1_baseline.json"
    report = run_evaluation(
        docs_dir=DEFAULT_DOCS_DIR,
        dataset_path=DEFAULT_DATASET_PATH,
        output_path=output_file,
        top_k=5,
        retrieval_only=True,
        settings=test_settings,
        embedder=fake_embedder,
        reranker=fake_reranker,
    )

    assert output_file.exists()
    persisted = json.loads(output_file.read_text(encoding="utf-8"))
    assert persisted["mode"] == "retrieval_only"
    assert persisted["indexed_documents"] == 4
    assert persisted["indexed_chunks"] >= 4
    assert persisted["summary"]["total_questions"] == 20
    assert persisted["summary"]["answerable_questions"] == 16
    assert persisted["summary"]["unanswerable_questions"] == 4
    assert 0.0 <= report.summary.recall_at_k <= 1.0
    assert 0.0 <= report.summary.mrr <= 1.0
    assert report.summary.p50_latency_ms >= 0.0
    assert report.summary.p95_latency_ms >= report.summary.p50_latency_ms


def test_run_ablation_offline_compares_all_four_modes(
    tmp_path: Path,
    test_settings: Settings,
    fake_embedder: DeterministicFakeEmbedder,
    fake_reranker: DeterministicFakeReranker,
) -> None:
    output_file = tmp_path / "phase2_ablation.json"
    ablation = run_ablation(
        docs_dir=DEFAULT_DOCS_DIR,
        dataset_path=DEFAULT_DATASET_PATH,
        output_path=output_file,
        top_k=5,
        settings=test_settings,
        embedder=fake_embedder,
        reranker=fake_reranker,
    )

    assert output_file.exists()
    persisted = json.loads(output_file.read_text(encoding="utf-8"))
    assert set(persisted["modes"].keys()) == {"dense", "bm25", "hybrid", "hybrid_rerank"}
    assert fake_reranker.calls == 20

    markdown = format_ablation_markdown(ablation)
    assert "| Mode | Recall@5 | MRR | Keyword Hit Rate | p50 Latency (ms) | p95 Latency (ms) |" in (
        markdown
    )
    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        assert f"| `{mode}` |" in markdown


def test_run_agent_evaluation_offline_smoke_writes_report(
    tmp_path: Path,
    test_settings: Settings,
) -> None:
    output_file = tmp_path / "phase3_agentic.json"
    report = run_agent_evaluation(
        docs_dir=DEFAULT_DOCS_DIR,
        dataset_path=DEFAULT_DATASET_PATH,
        output_path=output_file,
        top_k=5,
        max_retries=2,
        offline_smoke=True,
        settings=test_settings,
    )

    assert output_file.exists()
    persisted = json.loads(output_file.read_text(encoding="utf-8"))
    assert persisted["mode"] == "offline_smoke"
    assert persisted["summary"]["total_questions"] == 20
    assert report.summary.route_accuracy >= 0.85
    assert report.summary.abstention_accuracy == 1.0
    assert report.summary.conflict_detection_rate >= 0.8
    assert report.summary.p95_latency_ms >= report.summary.p50_latency_ms


def test_runner_cli_module_has_no_runpy_runtime_warning() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning",
            "-m",
            "knowflow.evaluation.runner",
            "--help",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--compare-modes" in proc.stdout
    assert "--eval-agent" in proc.stdout
    assert "--offline-smoke" in proc.stdout
