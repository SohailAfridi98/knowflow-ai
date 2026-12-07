"""Baseline retrieval and Q&A evaluation harness."""

from knowflow.evaluation.runner import (
    CategoryMetrics,
    EvalQuestion,
    EvalReport,
    EvalSummary,
    QuestionEvalResult,
    compute_keyword_hit_rate,
    compute_percentile,
    compute_recall_at_k,
    compute_reciprocal_rank,
    load_golden_dataset,
    run_evaluation,
)

__all__ = [
    "CategoryMetrics",
    "EvalQuestion",
    "EvalReport",
    "EvalSummary",
    "QuestionEvalResult",
    "compute_keyword_hit_rate",
    "compute_percentile",
    "compute_recall_at_k",
    "compute_reciprocal_rank",
    "load_golden_dataset",
    "run_evaluation",
]
