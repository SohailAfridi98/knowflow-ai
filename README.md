# KnowFlow AI — Enterprise Document Intelligence Platform (v2)

[![CI](https://github.com/SohailAfridi98/knowflow-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/SohailAfridi98/knowflow-ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SohailAfridi98/knowflow-ai/blob/main/notebooks/demo.ipynb)

Naive RAG demos break down in real enterprises for four predictable reasons: **conflicting policies across documents**, **outdated or archived versions overriding newer rules**, **role-based access control (RBAC) leaks into LLM prompts**, and **confident hallucinations on unanswerable queries**.

**KnowFlow AI** is a full-stack, modular Enterprise Document Intelligence platform engineered to solve all four:

- **Multi-Document Conflict Detection & Version Authority**: Explicitly detects contradictions between superseded handbooks and newer policy updates (e.g., *2024 Handbook: 20 days annual leave* vs. *2026 HR Leave Policy: 24 days*) and resolves authority deterministically using lifecycle `status` (`active > archived`) and `effective_date`.
- **Permission-Enforced RBAC Pre-Filtering**: `workspace_id`, `role` (`Admin`, `HR`, `Finance`, `Engineering`, `All`), and `status` filters are enforced inside Qdrant and BM25 **before** top-k scoring or reranking — unauthorized chunks never enter the ranking pool or LLM prompt context. *(v2 uses simulated `X-User-Role` / `X-Workspace-Id` headers for isolation testing; see the roadmap for server-side JWT/SSO auth.)*
- **Verified Agentic Orchestration & Safe Abstention**: A stateful LangGraph `StateGraph` classifies intent (`direct_lookup`, `multi_doc_compare`, `version_diff`, `abstain`), executes bounded self-correction retries, enforces inline `[filename, p. X]` citations, and abstains cleanly when evidence is missing.
- **Structured Enterprise Outputs & Append-Only Query Audit Log**: Extracts Pydantic-validated `comparison_matrix`, `version_changelog`, and `compliance_checklist` payloads alongside SQLite/PostgreSQL append-only query audit logs.

---

## Demo

### React Enterprise Console — Grounded Answers, Citations & Conflict Alerts
![KnowFlow AI React Intelligence Chat Demo](docs/react_chat_demo.png)

### Structured Enterprise Output — Policy Comparison Matrix & Authority Resolution
![KnowFlow AI Comparison Matrix Demo](docs/react_comparison_matrix.png)

---

## Architecture

```mermaid
flowchart LR
    React["React + TypeScript Console\n(frontend/ · Vite + Tailwind)"] --> API["FastAPI REST API\n(src/knowflow/api/v1)"]
    Streamlit["Streamlit Dashboard\n(src/knowflow/ui/app.py)"] --> API

    API --> ING["Ingestion Pipeline\nPyMuPDF · python-docx · TXT\nChunker -> BGE-small-en-v1.5"]
    ING --> VDB[("Qdrant Vector Store\nLocal Disk or Server Mode\n+ RBAC/Version Payloads")]
    ING --> DB[("SQLAlchemy Metadata & Audit DB\nSQLite (local) / PostgreSQL (Docker)")]

    API --> ORCH["LangGraph Agentic Orchestrator\nRoute -> Retrieve -> Retry -> Verify -> Extract"]
    API --> BASE["Fast Baseline QA\n(POST /api/v1/query)"]

    ORCH --> RET["Pre-Filtered Hybrid Retriever\nDense (BGE) + BM25 + RRF (k=60)\n+ MiniLM Cross-Encoder Reranker"]
    BASE --> RET
    RET -- "RBAC / Workspace / Status Pre-Filter" --> VDB

    ORCH --> LLM["Google Gemini Client\ngemini-3.5-flash-lite\n(429/503 Retry Backoff)"]
    BASE --> LLM
    API --> DB
```

---

## Benchmark Results

Live Gemini 4-way pipeline benchmark (`evals/reports/phase4_benchmark_all.json`, `mode: live_gemini`) evaluated across the 20-question enterprise golden dataset (`evals/golden_dataset.json`: single-doc lookups, multi-doc conflicts, version diffs, and unanswerable queries) over `evals/sample_docs/`:

| Pipeline | Recall@5 | MRR | Conflict Detection | Abstention Accuracy | p50 Latency (ms) | p95 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Basic Vector RAG (`dense`) | 1.0000 | 0.9187 | — | — | 40.22 | 46.40 |
| Hybrid RAG (`hybrid`) | 1.0000 | 0.9531 | — | — | 42.66 | 48.04 |
| Hybrid + Reranking (`hybrid_rerank`) | 1.0000 | 0.9219 | — | — | 445.87 | 625.19 |
| Agentic Verified RAG (`agentic`) | 1.0000 | 0.9219 | 1.0000 | 1.0000 | 7829.78 | 18047.04 |

*\*`—` indicates metrics unsupported in retrieval-only baselines. Baseline latencies (`dense`, `hybrid`, `hybrid_rerank`) measure local CPU retrieval-only, whereas `agentic` measures end-to-end retrieval plus live Gemini API latency (single run across 20 synthetic enterprise queries).*

> **Trade-off Takeaway**: Hybrid RRF delivers sub-50ms retrieval with the highest MRR (`0.9531`) for fast lookups, while the Agentic Verified pipeline trades higher end-to-end LLM latency for **100% conflict detection** and **100% abstention accuracy** on unanswerable queries.

---

## Tech Stack

- **Backend & API**: FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`, CORSMiddleware
- **Agentic Orchestration & LLM**: LangGraph (`StateGraph`), Google GenAI SDK (`google-genai`, default `gemini-3.5-flash-lite` with bounded `429`/`503` backoff)
- **Ingestion & Retrieval**: PyMuPDF (`pymupdf`), `python-docx`, `sentence-transformers` (`BAAI/bge-small-en-v1.5`), Qdrant (`qdrant-client`, local path or server URL), `rank-bm25` (`BM25Okapi`), Reciprocal Rank Fusion (`k=60`), `CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Database & Governance**: SQLAlchemy 2.0 + SQLite (default local/tests) or PostgreSQL (`psycopg[binary]`) for document registry & append-only query `audit_logs`
- **Frontend UIs**: React 18 + TypeScript + Vite + Tailwind CSS + `react-markdown` (`frontend/`), plus a Streamlit dashboard (`src/knowflow/ui/app.py`)
- **Packaging & CI**: Multi-stage Dockerfiles, Docker Compose (`postgres`, `qdrant`, `backend`, `frontend`), Ruff, 100% offline mocked pytest suite, and GitHub Actions (`lint-and-test` + `frontend`)

---

## Project Structure

```text
knowflow-ai/
├── .github/workflows/ci.yml        # Python (Ruff + pytest) & React (tsc + Vite build) CI
├── docs/                           # PROJECT_SPEC.md, ARCHITECTURE.md, UI screenshots
├── evals/
│   ├── sample_docs/                # 4 synthetic enterprise policy documents (2024–2026)
│   ├── golden_dataset.json         # 20 multi-category evaluation questions
│   └── reports/                    # Saved phase benchmark JSON reports
├── frontend/                       # React + TypeScript + Tailwind enterprise console
├── notebooks/demo.ipynb            # Thin Google Colab walkthrough
├── src/knowflow/
│   ├── core/                       # Settings (pydantic-settings) & secret-redacting JSON logs
│   ├── database/                   # SQLAlchemy document registry & audit_logs (SQLite/Postgres)
│   ├── ingestion/                  # PDF/DOCX/TXT parsers, structure-aware chunker, pipeline
│   ├── retrieval/                  # Lazy BGE embedder, Qdrant store, BM25, CrossEncoder, RRF
│   ├── llm/                        # Lazy GeminiClient (429/503 retry) & baseline QA service
│   ├── agents/                     # LangGraph router, orchestrator, verifier, structured outputs
│   ├── api/                        # FastAPI app, CORS, RBAC headers & v1 REST routes
│   ├── evaluation/                 # Baseline, ablation, agent eval, and 4-way benchmark CLI
│   └── ui/                         # Streamlit dashboard & testable HTTP client helpers
├── tests/                          # 75 offline unit & API tests (zero downloads or API keys)
├── Dockerfile                      # FastAPI backend image
├── Dockerfile.hf                   # Single-container FastAPI + React SPA image
├── docker-compose.yml              # Full-stack Postgres + Qdrant + Backend + React/Nginx
├── pyproject.toml                  # Package metadata, dependencies, Ruff & pytest config
└── requirements.txt                # Flat runtime dependency list for hosted demos
```

---

## Quickstart

### 1. Local Backend + React Frontend (Recommended Dev Setup)

```bash
# Clone & set up Python environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
# Set GEMINI_API_KEY=<your-key> in .env
```

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000/docs`):**
```bash
uvicorn knowflow.api.main:app --reload
```

**Terminal 2 — React + TypeScript Console (`http://localhost:5173`):**
```bash
cd frontend
npm install
npm run dev
```

> **Tip — Seed Sample Policies:** Set `AUTO_SEED_SAMPLE_CORPUS=true` in `.env` before starting the backend to auto-index the 4 sample enterprise policies from `evals/sample_docs/` on startup (or upload them manually via the **Documents** tab in the React console).

### 2. Streamlit Alternative

With the FastAPI backend running on port `8000`:
```bash
streamlit run src/knowflow/ui/app.py
```

### 3. Full Stack via Docker Compose (PostgreSQL + Qdrant + FastAPI + React/Nginx)

Ensure `GEMINI_API_KEY` is set in `.env`, then run:
```bash
docker compose up --build
```
- **React Enterprise Console**: `http://localhost:3000`
- **FastAPI Swagger Docs**: `http://localhost:8000/docs`
- **Qdrant Dashboard**: `http://localhost:6333/dashboard`

### 4. Offline Tests & Reproducible Benchmarks

```bash
# Lint & 100% offline test suite (no model downloads or API keys required)
ruff check .
pytest -v

# Live 4-way pipeline benchmark (saves evals/reports/phase4_benchmark_all.json)
python -m knowflow.evaluation.runner --benchmark-all

# Fast offline smoke benchmark (zero downloads or API calls)
python -m knowflow.evaluation.runner --benchmark-all --offline-smoke
```

---

## Production Hardening Roadmap

- **Server-Side JWT / SSO Authorization**: Replace simulated `X-User-Role` / `X-Workspace-Id` headers with cryptographically verified OIDC/JWT claims and tenant-bound RBAC middleware.
- **Tamper-Evident Audit Logs**: Upgrade append-only `audit_logs` with cryptographic hash chaining (and optional WORM export) for verifiable compliance audits.
- **Multi-Field Policy Precedence & Document Impact Analysis**: Expand deterministic authority resolution beyond `status` and `effective_date` (e.g., jurisdiction, department hierarchy, policy tier) alongside automated impact reports when new policies supersede existing rules.

---

## License

Released under the [MIT License](LICENSE).
