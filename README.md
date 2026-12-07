# KnowFlow AI — Enterprise Document Intelligence Platform

[![CI](https://github.com/SohailAfridi98/knowflow-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/SohailAfridi98/knowflow-ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SohailAfridi98/knowflow-ai/blob/main/notebooks/demo.ipynb)

**KnowFlow AI** is a modular, production-structured Enterprise Document Intelligence platform built to solve the failure modes that break naive RAG demos in real organizations:

- **Multi-Document Conflicts & Version Authority**: Enterprise knowledge bases contain superseded handbooks alongside newer policy updates (e.g., *2024 Handbook: 20 days annual leave* vs. *2026 HR Leave Policy: 24 days*). KnowFlow explicitly detects contradictions and resolves authority using lifecycle `status` (`active > archived`) and `effective_date`.
- **RBAC Pre-Filtering (Zero Leakage)**: Role (`Admin`, `HR`, `Finance`, `Engineering`, `All`), `workspace_id`, and `status` filters are enforced inside Qdrant and BM25 **before** top-k scoring or reranking — unauthorized chunks never reach the LLM context window.
- **Grounded Verification & Safe Abstention**: A stateful LangGraph orchestrator routes queries (`direct_lookup`, `multi_doc_compare`, `version_diff`, `abstain`), executes bounded self-correction retries, verifies claim support with inline `[filename, p. X]` citations, and abstains cleanly on unanswerable queries.
- **Structured Enterprise Outputs & Auditability**: Returns Pydantic-validated `comparison_matrix`, `version_changelog`, and `compliance_checklist` payloads alongside immutable SQLite query audit logs.

---

## Demo

Multi-document conflict detection, authoritative policy resolution (`active` 2026 policy superseding `archived` 2024 handbook), and structured `comparison_matrix` output in the Streamlit dashboard:

![KnowFlow AI Policy Conflict Alert Demo](docs/demo_conflict_alert.png)

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit Dashboard\n(src/knowflow/ui/app.py)"] --> API["FastAPI REST API\n(src/knowflow/api/v1/routes.py)"]

    API --> ING["Ingestion Pipeline\nPDF / DOCX / TXT -> Chunk -> Embed"]
    ING --> VDB[("Qdrant Vector Store\n+ RBAC/Version Payloads")]
    ING --> SQL[("SQLite Registry\ndocuments + audit_logs")]

    API --> ORCH["LangGraph Agentic Orchestrator\nRoute -> Retrieve -> Verify -> Extract"]
    API --> BASE["Fast Baseline QA\n(POST /api/v1/query)"]

    ORCH --> RET["Pre-Filtered Hybrid Retriever\nDense (BGE) + BM25 + RRF + CrossEncoder"]
    BASE --> RET
    RET -- "RBAC / Workspace / Status Pre-Filter" --> VDB

    ORCH --> LLM["Google Gemini Client\n(google-genai + retry backoff)"]
    BASE --> LLM
    API --> SQL
```

---

## 4-Way Pipeline Benchmark (`live_gemini`)

Evaluated on the 20-question enterprise policy golden dataset (`evals/golden_dataset.json`: single-doc lookups, multi-doc conflicts, version changes, and unanswerable queries) over `evals/sample_docs/` (`evals/reports/phase4_benchmark_all.json`):

| Pipeline | Recall@5 | MRR | Conflict Detection | Abstention Accuracy | p50 Latency (ms) | p95 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Basic Vector RAG (`dense`) | 1.0000 | 0.9187 | 0.0000 | 0.0000 | 40.22 | 46.40 |
| Hybrid RAG (`hybrid`) | 1.0000 | 0.9531 | 0.0000 | 0.0000 | 42.66 | 48.04 |
| Hybrid + Reranking (`hybrid_rerank`) | 1.0000 | 0.9219 | 0.0000 | 0.0000 | 445.87 | 625.19 |
| Agentic Verified RAG (`agentic`) | 1.0000 | 0.9219 | 1.0000 | 1.0000 | 7829.78 | 18047.04 |

> **Takeaway**: Hybrid RRF boosts MRR over dense-only retrieval at ~43ms p50 latency, while the LangGraph Agentic Verified pipeline achieves **100% conflict detection** and **100% abstention accuracy** on unanswerable queries when accuracy and governance outweigh sub-second latency.

---

## Tech Stack & Project Structure

- **API & Validation**: FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`
- **Parsing & Embeddings**: PyMuPDF (`pymupdf`), `python-docx`, `sentence-transformers` (`BAAI/bge-small-en-v1.5`)
- **Retrieval & Reranking**: Qdrant (`qdrant-client`), `rank-bm25`, Reciprocal Rank Fusion, `CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Agentic Orchestration & LLM**: LangGraph (`StateGraph`), Google GenAI SDK (`google-genai`)
- **Persistence & UI**: SQLAlchemy + SQLite / PostgreSQL (`psycopg`), React + TypeScript + Tailwind CSS (`frontend/`), Streamlit (`src/knowflow/ui/`)
- **Packaging & Quality**: Docker Compose (`postgres`, `qdrant`, `backend`, `frontend`), Ruff, pytest (100% offline mocked CI), GitHub Actions

```text
knowflow-ai/
├── .github/workflows/ci.yml        # Ruff + offline pytest CI
├── docs/                           # PROJECT_SPEC.md & ARCHITECTURE.md
├── evals/
│   ├── sample_docs/                # 4 synthetic enterprise policy documents
│   ├── golden_dataset.json         # 20 multi-category evaluation questions
│   └── reports/                    # Saved phase benchmark JSON reports
├── frontend/                       # React + TypeScript + Tailwind enterprise dashboard (Vite)
├── notebooks/demo.ipynb            # Thin Google Colab walkthrough
├── Dockerfile                      # FastAPI backend container image
├── docker-compose.yml              # Full-stack Postgres + Qdrant + Backend + React UI
├── src/knowflow/
│   ├── core/                       # Config (pydantic-settings) & secret-redacting JSON logs
│   ├── database/                   # SQLite document registry & query audit logs
│   ├── ingestion/                  # PDF/DOCX/TXT parsers, structure-aware chunker, pipeline
│   ├── retrieval/                  # Lazy BGE embedder, Qdrant store, BM25, CrossEncoder, RRF
│   ├── llm/                        # Lazy GeminiClient (429/503 retry) & grounded QA service
│   ├── agents/                     # LangGraph router, orchestrator, verifier, structured outputs
│   ├── api/                        # FastAPI app & v1 REST routes (with RBAC headers)
│   ├── evaluation/                 # Baseline, mode ablation, agent eval, and 4-way benchmark CLI
│   └── ui/                         # Streamlit dashboard & testable HTTP client helpers
└── tests/                          # 100% offline unit & API integration test suite
```

---

## Quickstart

### 1. Install & Configure
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
# Add GEMINI_API_KEY=<your-key> to .env
```

### 2. Start the FastAPI Backend
```bash
uvicorn knowflow.api.main:app --reload
```
API docs are available at `http://127.0.0.1:8000/docs`.

### 3. Launch the React + TypeScript Frontend (or Streamlit)

**Option A — React Enterprise Console (`frontend/`, Node 20+):**
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` (configured via `VITE_API_BASE_URL`, default `http://127.0.0.1:8000`).

**Option B — Streamlit Dashboard:**
```bash
streamlit run src/knowflow/ui/app.py
```

**Option C — Full Stack with Docker Compose (PostgreSQL + Qdrant + FastAPI + React/Nginx):**
```bash
docker compose up --build
```
- React Dashboard: `http://localhost:3000`
- FastAPI Docs: `http://localhost:8000/docs`
- Qdrant Dashboard: `http://localhost:6333/dashboard`

### 4. Run Benchmarks & Offline Tests
```bash
# Offline lint & full test suite (zero downloads, zero API calls)
ruff check .
pytest -v

# Reproducible 4-way benchmark (offline smoke mode)
python -m knowflow.evaluation.runner --benchmark-all --offline-smoke

# Reproducible 4-way benchmark (live Gemini with free-tier rate pacing)
python -m knowflow.evaluation.runner --benchmark-all
```

---

## License

Released under the [MIT License](LICENSE).
