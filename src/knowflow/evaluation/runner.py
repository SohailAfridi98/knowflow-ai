"""Evaluation harness, retrieval ablation, and Phase 3 agentic runner for KnowFlow AI."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from knowflow.agents.graph import (
    REWRITE_SYSTEM_PROMPT,
    VERIFICATION_SYSTEM_PROMPT,
    AgenticOrchestrator,
    extract_content_terms,
)
from knowflow.agents.query_router import ROUTER_SYSTEM_PROMPT, heuristic_route_question
from knowflow.agents.state import QueryRoute
from knowflow.core.config import Settings, get_settings
from knowflow.core.logging import configure_logging, get_logger
from knowflow.database.models import DocumentStatus
from knowflow.ingestion.chunker import TextChunker
from knowflow.ingestion.parsers import SUPPORTED_EXTENSIONS
from knowflow.ingestion.pipeline import IngestionPipeline
from knowflow.llm.gemini_client import GeminiClient, LLMClient
from knowflow.llm.qa_service import INSUFFICIENT_EVIDENCE_MESSAGE, QAService
from knowflow.retrieval.bm25_index import BM25Index
from knowflow.retrieval.embedder import Embedder, LocalBGEEmbedder
from knowflow.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode
from knowflow.retrieval.reranker import LocalCrossEncoderReranker, Reranker
from knowflow.retrieval.vector_store import (
    QdrantVectorStore,
    RetrievalFilter,
    RetrievedChunk,
    VectorStore,
)

logger = get_logger(__name__)

DEFAULT_DOCS_DIR = Path("evals/sample_docs")
DEFAULT_DATASET_PATH = Path("evals/golden_dataset.json")
DEFAULT_REPORT_PATH = Path("evals/reports/phase1_baseline.json")
DEFAULT_ABLATION_REPORT_PATH = Path("evals/reports/phase2_ablation.json")
DEFAULT_AGENT_REPORT_PATH = Path("evals/reports/phase3_agentic.json")
DEFAULT_BENCHMARK_REPORT_PATH = Path("evals/reports/phase4_benchmark_all.json")
ABLATION_MODES: tuple[RetrievalMode, ...] = ("dense", "bm25", "hybrid", "hybrid_rerank")

_CATEGORY_TO_EXPECTED_ROUTE: dict[str, QueryRoute] = {
    "single_doc_lookup": "direct_lookup",
    "multi_doc_conflict": "multi_doc_compare",
    "version_change": "version_diff",
    "unanswerable": "abstain",
}

_SAMPLE_DOC_GOVERNANCE: dict[str, tuple[str, str, DocumentStatus]] = {
    "employee_handbook_2024.txt": ("2024.1", "2024-01-01", "archived"),
    "expense_policy_2025.txt": ("2025.2", "2025-04-01", "active"),
    "hr_leave_policy_2026.txt": ("2026.1", "2026-01-01", "active"),
    "remote_work_policy_2026.txt": ("2026.1", "2026-02-01", "active"),
}

_SMOKE_WORD_RE = re.compile(r"[a-z0-9$]+")
_SOURCE_HEADER_RE = re.compile(r"\[Source \d+:\s*([^,\]]+),\s*p\.\s*(\d+)")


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


class AgentQuestionEvalResult(BaseModel):
    """Per-question evaluation metrics for the Phase 3 LangGraph agent."""

    id: str
    category: str
    question: str
    expected_route: QueryRoute
    actual_route: QueryRoute
    route_correct: bool
    expected_abstain: bool
    abstained: bool
    conflict_count: int
    authoritative_source: str | None = None
    retry_count: int
    verification_passed: bool
    retrieved_sources: list[str] = Field(default_factory=list)
    recall_at_k: float | None = None
    reciprocal_rank: float | None = None
    latency_ms: float


class AgentEvalSummary(BaseModel):
    """Aggregated Phase 3 agentic evaluation metrics."""

    total_questions: int
    route_accuracy: float
    abstention_accuracy: float
    false_abstention_rate: float
    conflict_detection_rate: float
    recall_at_k: float = 0.0
    mrr: float = 0.0
    p50_latency_ms: float
    p95_latency_ms: float


class AgentEvalReport(BaseModel):
    """Full serialized Phase 3 agentic evaluation report."""

    generated_at: str
    mode: str
    indexed_documents: int
    indexed_chunks: int
    summary: AgentEvalSummary
    results: list[AgentQuestionEvalResult]


class BenchmarkRow(BaseModel):
    """Single row in the Phase 4 4-way pipeline benchmark comparison."""

    pipeline: str
    label: str
    recall_at_k: float
    mrr: float
    conflict_detection_rate: float
    abstention_accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float


class BenchmarkAllReport(BaseModel):
    """Full serialized Phase 4 4-way benchmark report."""

    generated_at: str
    mode: str
    indexed_documents: int
    indexed_chunks: int
    top_k: int
    pipelines: list[BenchmarkRow]
    markdown_table: str


class _OfflineSmokeEmbedder:
    """Deterministic offline embedder for --offline-smoke agent runs."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = _SMOKE_WORD_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else [1.0] + [0.0] * (self._dim - 1)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


class _OfflineSmokeReranker:
    """Deterministic lexical overlap reranker for --offline-smoke runs."""

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        q_terms = set(_SMOKE_WORD_RE.findall(query.lower()))
        scored = []
        for chunk in chunks:
            chunk_text = f"{chunk.section_heading or ''} {chunk.text}".lower()
            c_terms = set(_SMOKE_WORD_RE.findall(chunk_text))
            overlap = len(q_terms & c_terms) / max(len(q_terms), 1)
            new_score = round(overlap + 0.01 * chunk.score, 6)
            scored.append(chunk.model_copy(update={"score": new_score}))
        scored.sort(key=lambda c: (c.score, c.chunk_id), reverse=True)
        return scored[:top_k]


class _OfflineSmokeLLMClient:
    """Deterministic offline LLM double exercising every LangGraph agent prompt."""

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        if system_prompt == ROUTER_SYSTEM_PROMPT:
            question = user_prompt.replace("Question:", "").strip()
            decision = heuristic_route_question(question)
            return decision.model_dump_json()

        if system_prompt == REWRITE_SYSTEM_PROMPT:
            terms = " ".join(sorted(extract_content_terms(user_prompt)))
            return f"{terms} policy guideline" if terms else "enterprise policy"

        if system_prompt == VERIFICATION_SYSTEM_PROMPT:
            matched_headers = _SOURCE_HEADER_RE.findall(user_prompt)
            sources = list(dict.fromkeys(m[0].strip() for m in matched_headers))
            if INSUFFICIENT_EVIDENCE_MESSAGE.lower() in user_prompt.lower():
                return json.dumps(
                    {
                        "supported": False,
                        "abstain": True,
                        "authoritative_source": None,
                        "conflicts": [],
                    }
                )
            conflicts: list[dict[str, str]] = []
            has_2024 = "employee_handbook_2024.txt" in sources
            newer_docs = [s for s in sources if "2026" in s]
            if has_2024 and newer_docs:
                newer = newer_docs[0]
                conflicts.append(
                    {
                        "topic": "Policy update between 2024 handbook and 2026 policy",
                        "doc_a": "employee_handbook_2024.txt",
                        "value_a": "2024 legacy policy terms",
                        "doc_b": newer,
                        "value_b": "2026 updated policy terms",
                        "authoritative_doc": newer,
                        "resolution_reason": f"{newer} supersedes employee_handbook_2024.txt.",
                    }
                )
            auth = newer_docs[0] if newer_docs else (sources[0] if sources else None)
            return json.dumps(
                {
                    "supported": True,
                    "abstain": False,
                    "authoritative_source": auth,
                    "conflicts": conflicts,
                }
            )

        # Grounded synthesis prompt
        matches = _SOURCE_HEADER_RE.findall(user_prompt)
        if not matches:
            return INSUFFICIENT_EVIDENCE_MESSAGE
        unique_cites = list(dict.fromkeys(f"[{fn.strip()}, p. {pg.strip()}]" for fn, pg in matches))
        cite_str = " and ".join(unique_cites[:2])
        return f"Grounded answer synthesized from policy documents {cite_str}."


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
        version, effective_date, status = _SAMPLE_DOC_GOVERNANCE.get(
            doc_file.name,
            ("1.0", None, "active"),
        )
        ingest_res = pipeline.ingest_file(
            doc_file,
            version=version,
            effective_date=effective_date,
            status=status,
        )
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


def run_agent_evaluation(
    *,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path | None = DEFAULT_AGENT_REPORT_PATH,
    top_k: int = 5,
    max_retries: int = 2,
    delay_seconds: float = 0.0,
    offline_smoke: bool = False,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
    reranker: Reranker | None = None,
    llm_client: LLMClient | None = None,
) -> AgentEvalReport:
    """Evaluate Phase 3 agent routing, abstention, conflict detection, and latency."""
    active_settings = settings or get_settings()

    if offline_smoke:
        active_embedder: Embedder = embedder or _OfflineSmokeEmbedder()
        active_reranker: Reranker = reranker or _OfflineSmokeReranker()
        active_llm: LLMClient = llm_client or _OfflineSmokeLLMClient()
        mode_label = "offline_smoke"
    else:
        active_embedder = embedder or LocalBGEEmbedder(model_name=active_settings.embedding_model)
        active_reranker = reranker or LocalCrossEncoderReranker()
        api_key = (
            active_settings.gemini_api_key.get_secret_value()
            if active_settings.gemini_api_key is not None
            else None
        )
        active_llm = llm_client or GeminiClient(
            api_key=api_key,
            model=active_settings.gemini_model,
        )
        mode_label = "live_gemini"

    active_vector_store: VectorStore = vector_store or QdrantVectorStore(
        location=":memory:",
        vector_size=active_embedder.dimension,
    )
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

    orchestrator = AgenticOrchestrator(
        retriever=retriever,
        llm_client=active_llm,
        default_top_k=top_k,
        default_max_retries=max_retries,
    )
    questions = load_golden_dataset(dataset_path)
    eval_filter = RetrievalFilter(workspace_id="default", role="Admin", include_archived=True)

    results: list[AgentQuestionEvalResult] = []
    for idx, item in enumerate(questions):
        expected_route = _CATEGORY_TO_EXPECTED_ROUTE.get(item.category, "direct_lookup")
        expected_abstain = item.category == "unanswerable"
        response = orchestrator.run(
            item.question,
            filters=eval_filter,
            top_k=top_k,
            max_retries=max_retries,
        )
        route_correct = (
            response.abstained if expected_abstain else (response.route == expected_route)
        )
        retrieved_sources = [chunk.filename for chunk in response.retrieved_chunks]
        recall = compute_recall_at_k(retrieved_sources, item.expected_sources, k=top_k)
        rr = compute_reciprocal_rank(retrieved_sources, item.expected_sources)
        results.append(
            AgentQuestionEvalResult(
                id=item.id,
                category=item.category,
                question=item.question,
                expected_route=expected_route,
                actual_route=response.route,
                route_correct=route_correct,
                expected_abstain=expected_abstain,
                abstained=response.abstained,
                conflict_count=len(response.conflicts),
                authoritative_source=response.authoritative_source,
                retry_count=response.trace.retry_count,
                verification_passed=response.trace.verification_passed,
                retrieved_sources=retrieved_sources,
                recall_at_k=round(recall, 4) if recall is not None else None,
                reciprocal_rank=round(rr, 4) if rr is not None else None,
                latency_ms=response.trace.latency_ms,
            )
        )
        if delay_seconds > 0.0 and idx < len(questions) - 1:
            time.sleep(delay_seconds)

    answerable = [r for r in results if not r.expected_abstain]
    unanswerable = [r for r in results if r.expected_abstain]
    conflict_questions = [r for r in results if r.category == "multi_doc_conflict"]
    latencies = [r.latency_ms for r in results]

    route_accuracy = (
        round(sum(1 for r in answerable if r.route_correct) / len(answerable), 4)
        if answerable
        else 0.0
    )
    abstention_accuracy = (
        round(sum(1 for r in unanswerable if r.abstained) / len(unanswerable), 4)
        if unanswerable
        else 0.0
    )
    false_abstention_rate = (
        round(sum(1 for r in answerable if r.abstained) / len(answerable), 4)
        if answerable
        else 0.0
    )
    conflict_hits = sum(1 for r in conflict_questions if r.conflict_count > 0)
    conflict_detection_rate = (
        round(conflict_hits / len(conflict_questions), 4) if conflict_questions else 0.0
    )
    agent_recall = _mean_or_none([r.recall_at_k for r in answerable]) or 0.0
    agent_mrr = _mean_or_none([r.reciprocal_rank for r in answerable]) or 0.0

    report = AgentEvalReport(
        generated_at=datetime.now(tz=UTC).isoformat(),
        mode=mode_label,
        indexed_documents=indexed_docs,
        indexed_chunks=indexed_chunks,
        summary=AgentEvalSummary(
            total_questions=len(results),
            route_accuracy=route_accuracy,
            abstention_accuracy=abstention_accuracy,
            false_abstention_rate=false_abstention_rate,
            conflict_detection_rate=conflict_detection_rate,
            recall_at_k=agent_recall,
            mrr=agent_mrr,
            p50_latency_ms=compute_percentile(latencies, 50),
            p95_latency_ms=compute_percentile(latencies, 95),
        ),
        results=results,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Wrote Phase 3 agentic report", extra={"output_path": str(output_path)})

    return report


def format_benchmark_markdown(rows: Sequence[BenchmarkRow], *, top_k: int = 5) -> str:
    """Format the 4-way pipeline benchmark as a clean Markdown comparison table."""
    lines = [
        (
            f"| Pipeline | Recall@{top_k} | MRR | Conflict Detection | "
            "Abstention Accuracy | p50 Latency (ms) | p95 Latency (ms) |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.label} | {row.recall_at_k:.4f} | {row.mrr:.4f} | "
            f"{row.conflict_detection_rate:.4f} | {row.abstention_accuracy:.4f} | "
            f"{row.p50_latency_ms:.2f} | {row.p95_latency_ms:.2f} |"
        )
    return "\n".join(lines)


def run_benchmark_all(
    *,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path | None = DEFAULT_BENCHMARK_REPORT_PATH,
    top_k: int = 5,
    max_retries: int = 2,
    delay_seconds: float = 0.0,
    offline_smoke: bool = False,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
    reranker: Reranker | None = None,
    llm_client: LLMClient | None = None,
) -> BenchmarkAllReport:
    """Run the reproducible 4-way benchmark: dense, hybrid, hybrid_rerank, and agentic."""
    active_settings = settings or get_settings()

    if offline_smoke:
        active_embedder: Embedder = embedder or _OfflineSmokeEmbedder()
        active_reranker: Reranker = reranker or _OfflineSmokeReranker()
        active_llm: LLMClient = llm_client or _OfflineSmokeLLMClient()
        mode_label = "offline_smoke"
    else:
        active_embedder = embedder or LocalBGEEmbedder(model_name=active_settings.embedding_model)
        active_reranker = reranker or LocalCrossEncoderReranker()
        api_key = (
            active_settings.gemini_api_key.get_secret_value()
            if active_settings.gemini_api_key is not None
            else None
        )
        active_llm = llm_client or GeminiClient(
            api_key=api_key,
            model=active_settings.gemini_model,
        )
        mode_label = "live_gemini"

    active_vector_store: VectorStore = vector_store or QdrantVectorStore(
        location=":memory:",
        vector_size=active_embedder.dimension,
    )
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

    baseline_specs: list[tuple[RetrievalMode, str]] = [
        ("dense", "Basic Vector RAG (`dense`)"),
        ("hybrid", "Hybrid RAG (`hybrid`)"),
        ("hybrid_rerank", "Hybrid + Reranking (`hybrid_rerank`)"),
    ]
    rows: list[BenchmarkRow] = []
    for mode, label in baseline_specs:
        eval_report = _evaluate_indexed_store(
            questions=questions,
            retriever=retriever,
            retrieval_mode=mode,
            top_k=top_k,
            retrieval_only=True,
            settings=active_settings,
            indexed_documents=indexed_docs,
            indexed_chunks=indexed_chunks,
        )
        s = eval_report.summary
        rows.append(
            BenchmarkRow(
                pipeline=mode,
                label=label,
                recall_at_k=s.recall_at_k,
                mrr=s.mrr,
                conflict_detection_rate=0.0,
                abstention_accuracy=0.0,
                p50_latency_ms=s.p50_latency_ms,
                p95_latency_ms=s.p95_latency_ms,
            )
        )

    agent_report = run_agent_evaluation(
        docs_dir=docs_dir,
        dataset_path=dataset_path,
        output_path=None,
        top_k=top_k,
        max_retries=max_retries,
        delay_seconds=delay_seconds,
        offline_smoke=offline_smoke,
        settings=active_settings,
        embedder=active_embedder,
        vector_store=active_vector_store,
        reranker=active_reranker,
        llm_client=active_llm,
    )
    ag = agent_report.summary
    rows.append(
        BenchmarkRow(
            pipeline="agentic",
            label="Agentic Verified RAG (`agentic`)",
            recall_at_k=ag.recall_at_k,
            mrr=ag.mrr,
            conflict_detection_rate=ag.conflict_detection_rate,
            abstention_accuracy=ag.abstention_accuracy,
            p50_latency_ms=ag.p50_latency_ms,
            p95_latency_ms=ag.p95_latency_ms,
        )
    )

    markdown = format_benchmark_markdown(rows, top_k=top_k)
    benchmark = BenchmarkAllReport(
        generated_at=datetime.now(tz=UTC).isoformat(),
        mode=mode_label,
        indexed_documents=indexed_docs,
        indexed_chunks=indexed_chunks,
        top_k=top_k,
        pipelines=rows,
        markdown_table=markdown,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(benchmark.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Wrote Phase 4 benchmark report", extra={"output_path": str(output_path)})

    return benchmark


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
        "--max-retries",
        type=int,
        default=2,
        help="Maximum self-correction retries for --eval-agent (default: 2).",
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
    parser.add_argument(
        "--eval-agent",
        action="store_true",
        help="Evaluate Phase 3 LangGraph agent routing, abstention, and conflict detection.",
    )
    parser.add_argument(
        "--benchmark-all",
        action="store_true",
        help="Run the 4-way benchmark (dense, hybrid, hybrid_rerank, agentic).",
    )
    parser.add_argument(
        "--offline-smoke",
        action="store_true",
        help="Use deterministic offline mocks with --eval-agent or --benchmark-all.",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=None,
        help=(
            "Optional sleep interval between agentic queries "
            "(defaults to 4.0s for live Gemini --eval-agent/--benchmark-all, 0.0s offline)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    settings = get_settings()
    configure_logging(
        level="DEBUG" if settings.debug else "INFO",
        secret_values=settings.secret_values(),
    )

    if args.benchmark_all:
        output_path = args.output or DEFAULT_BENCHMARK_REPORT_PATH
        delay = (
            args.delay_seconds
            if args.delay_seconds is not None
            else (0.0 if args.offline_smoke else 4.0)
        )
        benchmark = run_benchmark_all(
            docs_dir=args.docs_dir,
            dataset_path=args.dataset,
            output_path=output_path,
            top_k=args.top_k,
            max_retries=args.max_retries,
            delay_seconds=delay,
            offline_smoke=args.offline_smoke,
            settings=settings,
        )
        print(
            f"KnowFlow Phase 4 4-Way Benchmark ({benchmark.mode}) | "
            f"Docs: {benchmark.indexed_documents} | Chunks: {benchmark.indexed_chunks}\n"
        )
        print(benchmark.markdown_table)
        print(f"\nReport saved to: {output_path}")
        return 0

    if args.eval_agent:
        output_path = args.output or DEFAULT_AGENT_REPORT_PATH
        delay = (
            args.delay_seconds
            if args.delay_seconds is not None
            else (0.0 if args.offline_smoke else 4.0)
        )
        agent_report = run_agent_evaluation(
            docs_dir=args.docs_dir,
            dataset_path=args.dataset,
            output_path=output_path,
            top_k=args.top_k,
            max_retries=args.max_retries,
            delay_seconds=delay,
            offline_smoke=args.offline_smoke,
            settings=settings,
        )
        s = agent_report.summary
        print(
            f"KnowFlow Phase 3 Agent Eval ({agent_report.mode}) | "
            f"Docs: {agent_report.indexed_documents} | Chunks: {agent_report.indexed_chunks}\n"
            f"Route Accuracy: {s.route_accuracy:.4f} | "
            f"Abstention Accuracy (q17-q20): {s.abstention_accuracy:.4f} | "
            f"Conflict Detection (q07-q11): {s.conflict_detection_rate:.4f}\n"
            f"Latency p50: {s.p50_latency_ms:.2f}ms | p95: {s.p95_latency_ms:.2f}ms\n"
            f"Report saved to: {output_path}"
        )
        return 0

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
