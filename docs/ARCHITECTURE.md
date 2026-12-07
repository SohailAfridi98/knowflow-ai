# KnowFlow AI — System Architecture

## 1. Architectural Vision

KnowFlow AI is structured as a modular Python backend (`src/knowflow`) centered on a FastAPI HTTP boundary, a clean core infrastructure layer, and incrementally introduced domain engines for ingestion, RBAC-safe hybrid retrieval, LangGraph verification orchestration, structured extraction, and audit persistence.

Each build phase extends the architecture cleanly without speculative scaffolding or stubbed modules.

---

## 2. Current Architecture (Phase 0)

Phase 0 establishes the package layout, configuration boundary, secret-safe structured logging, API bootstrap, and CI verification:

```text
knowflow-ai/
├── .github/workflows/ci.yml      # Ruff + pytest CI pipeline
├── docs/
│   ├── ARCHITECTURE.md           # System design & phased architecture
│   └── PROJECT_SPEC.md           # Requirements & delivery plan
├── src/knowflow/
│   ├── __init__.py               # Package metadata (__version__)
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py               # FastAPI factory (create_app) & GET /health
│   └── core/
│       ├── __init__.py
│       ├── config.py             # pydantic-settings runtime configuration
│       └── logging.py            # Structured JSON logger with secret redaction
├── tests/
│   └── test_health.py            # API health, config, and redaction tests
├── .env.example                  # Documented environment variable contract
├── .gitignore
└── pyproject.toml                # Packaging, dependencies, Ruff & pytest config
```

### Key Phase 0 Design Choices
- **Application Factory (`create_app`)**: Enables clean dependency injection of `Settings` in tests without mutating global state.
- **Lazy Credential Requirement**: `Settings.gemini_api_key` is typed as `SecretStr | None` and defaults to `None`, allowing the service, health probes, and offline tests to start cleanly without live API keys.
- **Defense-in-Depth Log Redaction**: `StructuredJsonFormatter` redacts both sensitive field keys (e.g., `api_key`, `authorization`, `token`, `secret`) and any configured raw secret values before serializing logs to JSON.

---

## 3. Target System Architecture (Phases 1–5)

```mermaid
flowchart LR
    UI["Phase 5: Web UI / Client"] --> API["FastAPI API Layer (src/knowflow/api)"]

    subgraph Core["Phase 0: Core Infrastructure"]
        CFG["Config (pydantic-settings)"]
        LOG["Structured Logging + Redaction"]
    end

    API --> Core
    API --> ING["Phase 1: Ingestion & Chunking"]
    API --> ORCH["Phase 3: LangGraph Orchestrator + Verifier"]
    API --> EXT["Phase 4: Structured Extraction"]
    API --> AUD["Phase 4: Audit Log Service"]

    ING --> EMB["Embeddings (BGE)"]
    ING --> VDB[("Qdrant Vector Store")]
    ING --> RDB[("SQLite / Relational DB")]

    ORCH --> RET["Phase 2: Hybrid Retriever + Reranker"]
    RET -- "RBAC Pre-Filter" --> VDB
    ORCH --> LLM["Gemini LLM Client"]
    ORCH --> AUD

    EXT --> RET
    EXT --> LLM
    EXT --> AUD
    AUD --> RDB

    EVAL["Phase 1–3: Eval Harness"] -. "Measures Recall/MRR/Faithfulness" .-> RET
    EVAL -.-> ORCH
```

---

## 4. Phase-by-Phase Component Evolution

### Phase 1: Core RAG + Eval Harness
- **Ingestion Module**: Document loader/parser -> deterministic text cleaner -> configurable chunker (`CHUNK_SIZE`, `CHUNK_OVERLAP`) -> embedding generator (`BAAI/bge-small-en-v1.5`).
- **Vector & Metadata Storage**: Chunk embeddings and document payloads written to Qdrant (`QDRANT_PATH`); document inventory and ingestion status tracked in SQLite (`DATABASE_URL`).
- **Baseline RAG Pipeline**: Query embedding -> Qdrant top-K dense search (`RETRIEVAL_TOP_K`) -> Gemini synthesis (`GEMINI_MODEL`) -> response with chunk citations.
- **Evaluation Harness**: Offline/CI runner executing golden QA sets to record retrieval recall, MRR, and groundedness metrics.

### Phase 2: Hybrid + Reranking + RBAC Pre-Filtering
- **Hybrid Retrieval**: Combines dense vector search with sparse/lexical retrieval fused via RRF to handle both semantic queries and exact enterprise identifiers (policy IDs, SKUs, acronyms).
- **Reranking Stage**: Re-scores top candidate chunks with a cross-encoder before context assembly, improving precision at small K.
- **RBAC Pre-Filtering**:
  - Every indexed chunk stores normalized ACL metadata (e.g., `tenant_id`, `allowed_roles`, `classification`).
  - Every retrieval request attaches a verified caller security context translated into a mandatory Qdrant `Filter` executed **before** ANN vector scoring and reranking.
  - Unauthorized chunks never enter the ranking pool or LLM prompt context.

```mermaid
sequenceDiagram
    participant C as Caller (Identity + Roles)
    participant A as FastAPI API
    participant R as Hybrid Retriever
    participant Q as Qdrant
    participant RR as Reranker

    C->>A: Query + Security Context
    A->>R: retrieve(query, security_context)
    R->>Q: Hybrid Search + Mandatory RBAC Pre-Filter
    Q-->>R: Authorized Candidate Chunks Only
    R->>RR: Rerank Candidates
    RR-->>A: Top-K Verified Chunks
```

### Phase 3: LangGraph Orchestrator + Verification
- **Stateful Workflow Graph**:
  1. `route_query`: Classifies intent (standard Q&A, multi-hop lookup, extraction, out-of-scope).
  2. `rewrite_or_decompose`: Normalizes ambiguous queries or splits compound questions.
  3. `retrieve_evidence`: Invokes Phase 2 RBAC-filtered hybrid retriever + reranker.
  4. `synthesize_answer`: Generates an answer strictly grounded in retrieved chunks with inline citation markers.
  5. `verify_grounding`: Checks claim support against retrieved evidence; if unsupported, either triggers a bounded re-retrieval retry or returns an explicit insufficient-evidence response.

### Phase 4: Structured Extraction + Audit Logs
- **Structured Extraction Engine**: Runs schema-constrained Gemini generation against RBAC-filtered evidence, validating outputs against registered Pydantic schemas and attaching chunk-level provenance.
- **Audit Logging Subsystem**: Persists append-only audit records in the relational database (`DATABASE_URL`) for every ingestion, query, extraction, and access-denial event, linking actor, timestamp, RBAC scope, document/chunk IDs accessed, verification verdict, and latency.

### Phase 5: UI + Release
- **Client UI**: Lightweight web UI consuming the versioned FastAPI endpoints for document administration, cited Q&A, structured extraction inspection, and audit log exploration.
- **Production Packaging**: Containerized runtime, database migrations, environment-specific deployment templates, and automated release verification.

---

## 5. Boundary & Quality Guardrails

1. **No Premature Abstractions**: Modules are introduced strictly in the phase that needs them.
2. **Testability Without Live Cloud Calls**: Core API, config, logging, RBAC filter construction, and graph transitions remain testable offline via dependency injection and mocks.
3. **Storage Isolation**: Local runtime artifacts under `storage/` are excluded from Git and created on demand by future persistence layers.
