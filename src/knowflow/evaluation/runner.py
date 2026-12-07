"""Evaluation harness and retrieval ablation runner for KnowFlow AI."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from knowflow.core.config import Settings, get_settings
from knowflow.core.logging import configure_logging, get_logger
from knowflow.ingestion.chunker import TextChunker
from knowflow.ingestion.parsers import SUPPORTED_EXTENSIONS
from knowflow.ingestion.pipeline import IngestionPipeline
from knowflow.llm.gemini_client import GeminiClient, LLMClient
from knowflow.llm.qa_service import QAService
from knowflow.retrieval.bm25_index import BM25Index
from knowflow.retrieval.embedder import Embedder, LocalBGEEmbedder
from knowflow.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode
from knowflow.retrieval.reranker import LocalCrossEncoderReranker, Reranker
from knowflow.retrieval.vector_store import QdrantVectorStore, RetrievalFilter, VectorStore

logger = get_logger(__name__)

DEFAULT_DOCS_DIR = Path("evals/sample_docs")
DEFAULT_DATASET_PATH = Path("evals/golden_dataset.json")
DEFAULT_REPORT_PATH = Path("evals/reports/phase1_baseline.json")
DEFAULT_ABLATION_REPORT_PATH = Path("evals/reports/phase2_ablation.json")
ABLATION_MODES: tuple[RetrievalMode, ...] = ("dense", "bm25", "hybrid", "hybrid_rerank")


class EvalQuestion(BaseModel):
    """Single item in the golden evaluation dataset."""

    id: str
    question: str
    category: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)


class QuestionEvalResult(BaseModel):
    """Evaluation output for an individual golden question."""

    id: str
    category: str
    question: str
    expected_sources: list[str]
    retrieved_sources: list[str]
    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    keyword_hit_rate: float | None = None
    retrieval_latency_ms: float
    answer: str | None = None


class CategoryMetrics(BaseModel):
    """Aggregated evaluation metrics for one question category."""

    count: int
    recall_at_k: float | None = None
    mrr: float | None = None
    keyword_hit_rate: float | None = None
    p50_latency_ms: float
    p95_latency_ms: float


class EvalSummary(BaseModel):
    """Top-level aggregated metrics across the evaluation dataset."""

    total_questions: int
    answerable_questions: int
    unanswerable_questions: int
    top_k: int
    recall_at_k: float
    mrr: float
    keyword_hit_rate: float
    p50_latency_ms: float
    p95_latency_ms: float


class EvalReport(BaseModel):
    """Full serialized evaluation report for a single retrieval mode."""

    generated_at: str
    mode: str
    retrieval_mode: RetrievalMode = "dense"
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    indexed_documents: int
    indexed_chunks: int
    summary: EvalSummary
    by_category: dict[str, CategoryMetrics]
    results: list[QuestionEvalResult]


class AblationReport(BaseModel):
    """Multi-mode retrieval ablation report comparing dense, BM25, hybrid, and reranked modes."""

    generated_at: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    indexed_documents: int
    indexed_chunks: int
    top_k: int
    modes: dict[str, EvalSummary]
    reports: dict[str, EvalReport]


def compute_recall_at_k(
    retrieved_sources: Sequence[str],
    expected_sources: Sequence[str],
    k: int = 5,
) -> float | None:
    """Compute Recall@K over unique expected document filenames.

    Returns None for unanswerable questions (empty expected_sources).
    """
    expected = {src.strip().lower() for src in expected_sources if src.strip()}
    if not expected:
        return None
    top_k_retrieved = {src.strip().lower() for src in retrieved_sources[:k] if src.strip()}
    hits = len(expected & top_k_retrieved)
    return hits / len(expected)


def compute_reciprocal_rank(
    retrieved_sources: Sequence[str],
    expected_sources: Sequence[str],
) -> float | None:
    """Compute Reciprocal Rank (1/rank of first matching expected source).

    Returns None for unanswerable questions (empty expected_sources).
    """
    expected = {src.strip().lower() for src in expected_sources if src.strip()}
    if not expected:
        return None
    for rank, source in enumerate(retrieved_sources, start=1):
        if source.strip().lower() in expected:
            return 1.0 / rank
    return 0.0


def compute_keyword_hit_rate(
    text: str,
    expected_keywords: Sequence[str],
) -> float | None:
    """Compute the fraction of expected keywords appearing in retrieved text or answer."""
    keywords = [kw.strip().lower() for kw in expected_keywords if kw.strip()]
    if not keywords:
        return None
    haystack = text.lower()
    hits = sum(1 for kw in keywords if kw in haystack)
    return hits / len(keywords)


def compute_percentile(values: Sequence[float], percentile: float) -> float:
    """Compute a linear-interpolated percentile (0-100) for a sequence of numeric values."""
    if not values:
        return 0.0
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be between 0 and 100")

    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)

    index = (percentile / 100.0) * (len(ordered) - 1)
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return round(ordered[lower], 3)
    weight = index - lower
    interpolated = ordered[lower] * (1.0 - weight) + ordered[upper] * weight
    return round(interpolated, 3)


def load_golden_dataset(dataset_path: Path) -> list[EvalQuestion]:
    """Load and validate golden evaluation questions from JSON."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return [EvalQuestion.model_validate(item) for item in raw]


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return round(sum(present) / len(present), 4)


def _index_sample_docs(
    docs_dir: Path,
    *,
    embedder: Embedder,
    vector_store: VectorStore,
    settings: Settings,
) -> tuple[int, int]:
    chunker = TextChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    pipeline = IngestionPipeline(
        embedder=embedder,
        vector_store=vector_store,
        chunker=chunker,
    )
    doc_files = sorted(
        path
        for path in docs_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    indexed_chunks = 0
    for doc_file in doc_files:
        ingest_res = pipeline.ingest_file(doc_file)
        indexed_chunks += ingest_res.chunk_count
    return len(doc_files), indexed_chunks


def _evaluate_indexed_store(
    *,
    questions: Sequence[EvalQuestion],
    retriever: HybridRetriever,
    retrieval_mode: RetrievalMode,
    top_k: int,
    retrieval_only: bool,
    settings: Settings,
    indexed_documents: int,
    indexed_chunks: int,
    qa_service: QAService | None = None,
) -> EvalReport:
    results: list[QuestionEvalResult] = []
    by_category_raw: dict[str, list[QuestionEvalResult]] = defaultdict(list)
    eval_filter = RetrievalFilter(workspace_id="default", role="Admin", include_archived=True)

    for item in questions:
        start = time.perf_counter()
        retrieved_chunks = retriever.retrieve(
            item.question,
            top_k=top_k,
            mode=retrieval_mode,
            filters=eval_filter,
        )
        retrieval_latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        retrieved_sources = [chunk.filename for chunk in retrieved_chunks]
        recall = compute_recall_at_k(retrieved_sources, item.expected_sources, k=top_k)
        rr = compute_reciprocal_rank(retrieved_sources, item.expected_sources)

        answer_text: str | None = None
        if not retrieval_only and qa_service is not None:
            qa_resp = qa_service.answer(
                item.question,
                top_k=top_k,
                retrieval_mode=retrieval_mode,
                filters=eval_filter,
            )
            answer_text = qa_resp.answer
            keyword_target = answer_text
        else:
            keyword_target = "\n".join(chunk.text for chunk in retrieved_chunks)

        keyword_hit = compute_keyword_hit_rate(keyword_target, item.expected_keywords)
        result = QuestionEvalResult(
            id=item.id,
            category=item.category,
            question=item.question,
            expected_sources=item.expected_sources,
            retrieved_sources=retrieved_sources,
            recall_at_k=round(recall, 4) if recall is not None else None,
            reciprocal_rank=round(rr, 4) if rr is not None else None,
            keyword_hit_rate=round(keyword_hit, 4) if keyword_hit is not None else None,
            retrieval_latency_ms=retrieval_latency_ms,
            answer=answer_text,
        )
        results.append(result)
        by_category_raw[item.category].append(result)

    all_latencies = [r.retrieval_latency_ms for r in results]
    answerable_results = [r for r in results if r.expected_sources]
    unanswerable_count = len(results) - len(answerable_results)

    by_category: dict[str, CategoryMetrics] = {}
    for category, items in sorted(by_category_raw.items()):
        cat_latencies = [i.retrieval_latency_ms for i in items]
        by_category[category] = CategoryMetrics(
            count=len(items),
            recall_at_k=_mean_or_none([i.recall_at_k for i in items]),
            mrr=_mean_or_none([i.reciprocal_rank for i in items]),
            keyword_hit_rate=_mean_or_none([i.keyword_hit_rate for i in items]),
            p50_latency_ms=compute_percentile(cat_latencies, 50),
            p95_latency_ms=compute_percentile(cat_latencies, 95),
        )

    summary = EvalSummary(
        total_questions=len(results),
        answerable_questions=len(answerable_results),
        unanswerable_questions=unanswerable_count,
        top_k=top_k,
        recall_at_k=_mean_or_none([r.recall_at_k for r in answerable_results]) or 0.0,
        mrr=_mean_or_none([r.reciprocal_rank for r in answerable_results]) or 0.0,
        keyword_hit_rate=_mean_or_none([r.keyword_hit_rate for r in answerable_results]) or 0.0,
        p50_latency_ms=compute_percentile(all_latencies, 50),
        p95_latency_ms=compute_percentile(all_latencies, 95),
    )

    return EvalReport(
        generated_at=datetime.now(tz=UTC).isoformat(),
        mode="retrieval_only" if retrieval_only else "full_rag",
        retrieval_mode=retrieval_mode,
        embedding_model=settings.embedding_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        indexed_documents=indexed_documents,
        indexed_chunks=indexed_chunks,
        summary=summary,
        by_category=by_category,
        results=results,
    )


def run_evaluation(
    *,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path | None = DEFAULT_REPORT_PATH,
    top_k: int = 5,
    retrieval_only: bool = True,
    retrieval_mode: RetrievalMode = "dense",
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
    reranker: Reranker | None = None,
    llm_client: LLMClient | None = None,
) -> EvalReport:
    """Index sample documents, run golden dataset evaluation, and write the report."""
    active_settings = settings or get_settings()
    active_embedder: Embedder = embedder or LocalBGEEmbedder(
        model_name=active_settings.embedding_model,
    )
    active_vector_store: VectorStore = vector_store or QdrantVectorStore(
        location=":memory:",
        vector_size=active_embedder.dimension,
    )
    active_reranker: Reranker = reranker or LocalCrossEncoderReranker()
    retriever = HybridRetriever(
        embedder=active_embedder,
        vector_store=active_vector_store,
        bm25_index=BM25Index(),
        reranker=active_reranker,
    )

    indexed_docs, indexed_chunks = _index_sample_docs(
        docs_dir,
        embedder=active_embedder,
        vector_store=active_vector_store,
        settings=active_settings,
    )

    qa_service: QAService | None = None
    if not retrieval_only:
        api_key = (
            active_settings.gemini_api_key.get_secret_value()
            if active_settings.gemini_api_key is not None
            else None
        )
        active_llm: LLMClient = llm_client or GeminiClient(
            api_key=api_key,
            model=active_settings.gemini_model,
        )
        qa_service = QAService(
            embedder=active_embedder,
            vector_store=active_vector_store,
            llm_client=active_llm,
            retriever=retriever,
            default_top_k=top_k,
            default_retrieval_mode=retrieval_mode,
        )

    questions = load_golden_dataset(dataset_path)
    report = _evaluate_indexed_store(
        questions=questions,
        retriever=retriever,
        retrieval_mode=retrieval_mode,
        top_k=top_k,
        retrieval_only=retrieval_only,
        settings=active_settings,
        indexed_documents=indexed_docs,
        indexed_chunks=indexed_chunks,
        qa_service=qa_service,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Wrote evaluation report", extra={"output_path": str(output_path)})

    return report


def run_ablation(
    *,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path | None = DEFAULT_ABLATION_REPORT_PATH,
    top_k: int = 5,
    modes: Sequence[RetrievalMode] = ABLATION_MODES,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
    reranker: Reranker | None = None,
) -> AblationReport:
    """Compare dense, BM25, hybrid (RRF), and hybrid_rerank over the golden dataset."""
    active_settings = settings or get_settings()
    active_embedder: Embedder = embedder or LocalBGEEmbedder(
        model_name=active_settings.embedding_model,
    )
    active_vector_store: VectorStore = vector_store or QdrantVectorStore(
        location=":memory:",
        vector_size=active_embedder.dimension,
    )
    active_reranker: Reranker = reranker or LocalCrossEncoderReranker()
    retriever = HybridRetriever(
        embedder=active_embedder,
        vector_store=active_vector_store,
        bm25_index=BM25Index(),
        reranker=active_reranker,
    )

    indexed_docs, indexed_chunks = _index_sample_docs(
        docs_dir,
        embedder=active_embedder,
        vector_store=active_vector_store,
        settings=active_settings,
    )
    questions = load_golden_dataset(dataset_path)

    mode_summaries: dict[str, EvalSummary] = {}
    mode_reports: dict[str, EvalReport] = {}
    for mode in modes:
        report = _evaluate_indexed_store(
            questions=questions,
            retriever=retriever,
            retrieval_mode=mode,
            top_k=top_k,
            retrieval_only=True,
            settings=active_settings,
            indexed_documents=indexed_docs,
            indexed_chunks=indexed_chunks,
        )
        mode_summaries[mode] = report.summary
        mode_reports[mode] = report

    ablation = AblationReport(
        generated_at=datetime.now(tz=UTC).isoformat(),
        embedding_model=active_settings.embedding_model,
        chunk_size=active_settings.chunk_size,
        chunk_overlap=active_settings.chunk_overlap,
        indexed_documents=indexed_docs,
        indexed_chunks=indexed_chunks,
        top_k=top_k,
        modes=mode_summaries,
        reports=mode_reports,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(ablation.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Wrote ablation report", extra={"output_path": str(output_path)})

    return ablation


def format_ablation_markdown(report: AblationReport) -> str:
    """Format an AblationReport as a clean Markdown comparison table."""
    k = report.top_k
    lines = [
        f"| Mode | Recall@{k} | MRR | Keyword Hit Rate | p50 Latency (ms) | p95 Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, summary in report.modes.items():
        lines.append(
            f"| `{mode}` | {summary.recall_at_k:.4f} | {summary.mrr:.4f} | "
            f"{summary.keyword_hit_rate:.4f} | {summary.p50_latency_ms:.2f} | "
            f"{summary.p95_latency_ms:.2f} |"
        )
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run KnowFlow AI evaluation harness.")
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DEFAULT_DOCS_DIR,
        help="Directory containing sample policy documents to index.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to golden evaluation dataset JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to write the JSON evaluation report.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve per query (default: 5).",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=list(ABLATION_MODES),
        default="dense",
        help="Retrieval mode for single-mode evaluation (default: dense).",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate retrieval metrics only without calling Gemini.",
    )
    parser.add_argument(
        "--compare-modes",
        action="store_true",
        help="Compare dense, bm25, hybrid, and hybrid_rerank modes and write phase2_ablation.json.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    settings = get_settings()
    configure_logging(
        level="DEBUG" if settings.debug else "INFO",
        secret_values=settings.secret_values(),
    )

    if args.compare_modes:
        output_path = args.output or DEFAULT_ABLATION_REPORT_PATH
        ablation = run_ablation(
            docs_dir=args.docs_dir,
            dataset_path=args.dataset,
            output_path=output_path,
            top_k=args.top_k,
            settings=settings,
        )
        print(
            f"KnowFlow Phase 2 Retrieval Ablation | Docs: {ablation.indexed_documents} | "
            f"Chunks: {ablation.indexed_chunks}\n"
        )
        print(format_ablation_markdown(ablation))
        print(f"\nReport saved to: {output_path}")
        return 0

    output_path = args.output or DEFAULT_REPORT_PATH
    report = run_evaluation(
        docs_dir=args.docs_dir,
        dataset_path=args.dataset,
        output_path=output_path,
        top_k=args.top_k,
        retrieval_only=args.retrieval_only,
        retrieval_mode=args.retrieval_mode,
        settings=settings,
    )
    s = report.summary
    print(
        f"KnowFlow Eval ({report.mode}, retrieval={report.retrieval_mode}) | "
        f"Docs: {report.indexed_documents} | Chunks: {report.indexed_chunks}\n"
        f"Recall@{s.top_k}: {s.recall_at_k:.4f} | MRR: {s.mrr:.4f} | "
        f"Keyword Hit Rate: {s.keyword_hit_rate:.4f}\n"
        f"Retrieval Latency p50: {s.p50_latency_ms:.2f}ms | p95: {s.p95_latency_ms:.2f}ms\n"
        f"Report saved to: {output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
