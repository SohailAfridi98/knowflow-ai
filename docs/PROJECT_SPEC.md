# KnowFlow AI — Project Specification

## 1. Overview

**KnowFlow AI** is a modular Enterprise Document Intelligence platform designed to ingest internal enterprise documents, retrieve relevant evidence securely under role-based access control (RBAC), synthesize grounded answers with verification, and extract structured domain records with full auditability.

The platform is built incrementally across a foundation phase and five functional build phases so every layer is tested, measurable, and production-hardened before introducing higher-level orchestration.

---

## 2. Goals & Design Principles

- **Modularity**: Strict separation between API transport, core configuration/logging, ingestion, retrieval, orchestration, extraction, and persistence.
- **Security by Default**:
  - RBAC enforcement via metadata **pre-filtering** inside the vector store before ranking or LLM synthesis (never post-hoc filtering after generation).
  - Zero secret leakage in logs, error payloads, or committed configuration.
- **Measurable Quality**: Establish an automated retrieval and answer evaluation harness in Phase 1 before introducing hybrid search, reranking, or multi-step agents.
- **Graceful Boot & Local-First Development**: Core service boots cleanly without external credentials (e.g., `GEMINI_API_KEY` is optional at startup) and uses local storage paths (`./storage/qdrant`, `./storage/knowflow.db`) that remain git-ignored.

---

## 3. Configuration Contract

All runtime settings are loaded via `pydantic-settings` from environment variables and an optional `.env` file (see `.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_NAME` | `KnowFlow AI` | Service display name |
| `APP_ENV` | `development` | Deployment environment identifier |
| `DEBUG` | `false` (`true` in `.env.example`) | Debug logging & FastAPI debug flag |
| `GEMINI_API_KEY` | *(unset)* | API key for Gemini generation (optional at startup) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Default Gemini model identifier |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Dense embedding model for indexing/retrieval |
| `QDRANT_PATH` | `./storage/qdrant` | Local Qdrant persistence directory |
| `DATABASE_URL` | `sqlite:///./storage/knowflow.db` | Relational metadata & audit database URL |
| `CHUNK_SIZE` | `500` | Target chunk size for document splitting |
| `CHUNK_OVERLAP` | `80` | Overlap between consecutive chunks (`< CHUNK_SIZE`) |
| `RETRIEVAL_TOP_K` | `5` | Default top-K retrieved chunks |

---

## 4. Phased Delivery Plan

### Phase 0 — Project Foundation *(Current)*
- Clean `src/knowflow` Python package with `pyproject.toml`, `.gitignore`, and `.env.example`.
- Typed settings (`knowflow.core.config`) loading cleanly without `GEMINI_API_KEY`.
- Structured JSON logging (`knowflow.core.logging`) with automatic secret redaction.
- FastAPI service (`knowflow.api.main`) exposing `GET /health`.
- Automated unit tests (`tests/test_health.py`) and GitHub Actions CI (`ruff check .`, `pytest -v`).
- Project specification and architecture documentation.

### Phase 1 — Core RAG + Eval Harness
- Document ingestion pipeline (parsing, normalization, configurable chunking, metadata persistence).
- Dense embeddings (`BAAI/bge-small-en-v1.5`) indexed into local Qdrant (`QDRANT_PATH`).
- Baseline RAG query endpoint using Gemini (`GEMINI_MODEL`) with source citations.
- Automated evaluation harness measuring retrieval quality (Recall@K, MRR) and answer faithfulness/relevance on a curated golden dataset to establish baseline metrics.

### Phase 2 — Hybrid + Reranking + RBAC Pre-Filtering
- Sparse + dense hybrid retrieval combining lexical signals (BM25/sparse vectors) with dense semantic search via reciprocal rank fusion (RRF).
- Cross-encoder / reranker stage refining candidate chunks before synthesis.
- Enterprise RBAC metadata schema (tenant, department, roles, clearance level) persisted per chunk and enforced as mandatory Qdrant **pre-filters** prior to scoring.
- Comparative evaluation benchmarks verifying retrieval gains and zero RBAC leakage across role test suites.

### Phase 3 — LangGraph Orchestrator + Verification
- Stateful LangGraph workflow coordinating query classification, query rewriting/decomposition, RBAC-scoped retrieval, grounded synthesis, and post-generation claim verification.
- Self-check / grounding verifier ensuring every claim maps to retrieved evidence, triggering fallback refusal or targeted re-retrieval when evidence is insufficient.
- Deterministic execution traces for debugging and evaluation.

### Phase 4 — Structured Extraction + Audit Logs
- Schema-validated structured extraction pipelines (Pydantic output contracts for enterprise artifacts such as policies, contracts, SLAs, or compliance records) backed by citation spans.
- Persistent immutable audit logging in the relational database (`DATABASE_URL`) capturing actor identity, RBAC context, query/extraction metadata, retrieved document IDs, latency, and verification outcomes (never storing raw secrets).
- Admin/audit query endpoints with pagination and filtering.

### Phase 5 — UI + Release
- Web interface for document upload/management, RBAC-aware conversational Q&A with inline citations, structured extraction review, and audit log inspection.
- Containerization (Dockerfile / Compose), production configuration hardening, migration tooling, operational runbooks, and versioned release packaging.

---

## 5. Non-Functional Requirements

- **Code Quality**: Zero Ruff lint errors; strict typing on public interfaces; isolated unit and integration tests runnable without live external API keys.
- **Observability**: Machine-parseable JSON logs across all services; request correlation and stage-level timing introduced alongside pipeline phases.
- **Security**: No credentials committed to Git; runtime secret redaction in logs; RBAC pre-filtering validated by dedicated negative security tests.
- **Reproducibility**: Versioned evaluation datasets and pinned baseline metrics tracked across phases.
