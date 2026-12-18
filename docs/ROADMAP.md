# AIRAG Roadmap and Implementation History

> Detailed companion to the [README](../README.md): the full phase roadmap,
> stage-by-stage execution status and resolved design decisions.

---

## Development Roadmap (Phases 0-11, plus Phase 12 planned)

### Phase 0 – Project Foundation ✅ **Complete**
- [x] Repository initialized with Git remote (`origin` → GitHub)
- [x] Architecture planned and documented
- [x] Technology stack selected and documented
- [x] Python environment setup (Python 3.15.2, `.venv` virtual environment)
- [x] Dependency management (`pyproject.toml` + `requirements.txt` with pinned versions)
- [x] `.gitignore` configured (Python, IDE, OS, ML artifacts, HuggingFace cache)
- [x] `.env.example` created with all configuration options
- [x] Development conventions documented in README
- [x] Source package scaffold: `src/airag/` with `__init__.py`, `config.py`, `core/`
- [x] Tests directory created: `tests/`
- [x] All core dependencies installed and verified (70+ packages via Tsinghua mirror)
- [x] Configuration system: Pydantic Settings loading from `.env` with validation

> **Note on Python 3.15 + onnxruntime:** ChromaDB 1.5.9 requires `onnxruntime` which has no wheel for Python 3.15 yet. **Workaround**: Use `SentenceTransformerEmbeddingFunction` (our intended architecture) instead of ChromaDB's default ONNX embedder. Verified working.

### Phase 1 – Understanding RAG Concepts ✅ **Complete**
*Before coding: interactive learning sessions with code demonstrations*
- What are LLMs, Transformers, tokens?
- What are embeddings and vector space?
- Semantic search vs keyword search
- Vector databases and ANN algorithms
- Complete RAG pipeline walkthrough

### Phase 2 – Document Ingestion ✅ **Complete**
- [x] Multi-format loaders: PDF, DOCX, Markdown, TXT (factory-based extension routing)
- [x] Metadata extraction: source, page count, format, dates, encoding, structure
- [x] Error handling for corrupted, encrypted and unsupported files
- [x] `ExtractedDocument` / `LoadResult` models with SHA-256 content hash and timestamps
- [x] Recursive directory ingestion service with content deduplication
- [x] CLI: `python -m src.airag.ingestion.cli {directory,files,extensions,ingest}`
- [x] Unit tests/integration tests for loaders, factory, models, service, CLI, exceptions, logging, metrics, DLQ, chunking (fixed, sentence, semantic, parent-child), retrieval (base, Chroma, preprocessing, evaluation, config wiring, metadata filters, BM25, hybrid fusion, cross-encoder reranking, multi-query rewriting/cache, parent expansion, strategy benchmark/A-B reports, Stage B A/B benchmarks), generation (Ollama client/config/factory + prompt/citation templates + context assembler + grounding gate + generation service), API app factory/health/errors, document upload/list/delete/jobs/DLQ/query/ASGI, API security (upload content validation, API-key auth, rate limiting, path containment), reliability (embedding retry caps, targeted DLQ replay, backup/restore + restore drill), performance (scripted-clock latency/throughput helpers, embedding cache concurrency, async offload, `/metrics` endpoint contracts), startup configuration/secrets, container deployment invariants and documentation contracts (2223 passing, 3 skipped)
- [x] Chunking contract (step 2.3.1: `Chunker` / `ChunkConfig` / `Chunk`)
- [x] Fixed-size chunking (step 2.3.2: char/token aware, page-preserving)
- [x] Sentence-aware chunking (step 2.3.3: boundaries, abbreviations, overlap)
- [x] Semantic chunking (step 2.3.4: embedding-similarity boundaries)
- [x] Embedding service (step 2.4.1: batched, cached, retry/backoff)
- [x] Vector store writer (step 2.4.2: batched upsert, idempotent by hash)
- [x] Chunk → embedding → document ID pipeline (step 2.4.3)
- [x] Full `IngestionPipeline` orchestrator (step 2.5.1)
- [x] YAML/JSON config + CLI wired to the orchestrator (step 2.5.2)
- [x] Progress reporting and checkpoint resume (step 2.5.4)
- [x] Exception hierarchy finalized (step 2.6.1)
- [x] Structured JSON logging with correlation IDs (step 2.6.2)
- [x] In-process metrics registry and pipeline instrumentation (step 2.6.3)
- [x] Dead letter queue for failed files (step 2.6.4: JSONL review + retry)

> **Roadmap note:** the phase headings below are the original learning-journey
> numbering. Chunking (Phase 3), embeddings (Phase 4) and vector storage
> (Phase 5) are tracked in this project as Phase 2 steps **2.3** and **2.4**.
> The detailed section after Phase 11 is authoritative for step numbers,
> file outputs, coverage targets and acceptance criteria.

### Phase 3 – Text Chunking ✅ *(tracked as Phase 2 step 2.3 — implemented)*
- Configurable chunk size / overlap
- Strategies: fixed-size, sentence-aware, semantic
- Metadata propagation to chunks
- Visualization of chunk boundaries

### Phase 4 – Embeddings ✅ *(tracked as Phase 2 step 2.4.1 — implemented)*
- Sentence Transformers integration
- Model comparison (MiniLM, MPNet, E5, BGE)
- Batch embedding generation
- Dimension and similarity metric analysis

### Phase 5 – Vector Database ✅ *(tracked as steps 2.4.2–2.4.4 plus Phase 6 retrieval; writer + retriever implemented)*
- ChromaDB setup (persistent client)
- Collection management
- Vector upserts and retrieval; full CRUD endpoints remain Phase 8
- Similarity search with filters

### Phase 6 – Retrieval Pipeline ✅ *(Stage B complete; steps 6.1–6.5)*
- Query preprocessing
- Top-k retrieval with thresholds
- Retrieval evaluation (precision/recall concepts)
- Metadata filtering
- Config-driven retriever factory and evaluation defaults

### Phase 7 – LLM Integration & Generation ✅ *(Stage C complete; 7.1–7.5 done)*
- Ollama client wrapper ✅
- Prompt templates (system, user, context) ✅
- Source citation formatting ✅ (`[source, page]`)
- Context assembly ✅ (deduplicated, token-budgeted, citation-ready)
- Streaming responses ✅ (`answer()` non-streaming + `answer_stream()`; service in 7.5)
- Grounding gate ✅ (no results / low score / empty context → refusal with zero LLM calls)

### Phase 8 – Complete RAG API ✅ *(Stage D complete; 8.1-8.6 done)*
- [x] FastAPI application structure (app factory + settings validation)
- [x] Health/readiness endpoints (`/healthz`, `/readyz`) and OpenAPI/Swagger docs
- [x] Request validation + `IngestionError` -> HTTP error-handler wiring (correlation IDs)
- [x] Document upload: `POST /documents` multipart, extension/size validation, background ingestion job records (8.2)
- [x] Document/job/DLQ listing and `DELETE /documents/{id}` with vector-store cleanup (8.3)
- [x] Query endpoint (`POST /query` over `GenerationService`) (8.4)
- [x] Final error-status mapping across endpoints (8.5)
- [x] API integration tests expansion (ASGI transport + OpenAPI/Swagger verification) (8.6)

### Phase 9 – Frontend ✅ *(Stage E complete; 9.1-9.5 done)*
- React + TypeScript setup
- Document upload & management UI
- Chat interface with citations
- Conversation history panel

### Phase 10 – Advanced RAG ✅ *(Stage F complete; 10.1-10.5)*
- Hybrid search (BM25 + vector) ✅ (10.1)
- Reranking (cross-encoders) ✅ (10.2)
- Query rewriting / multi-query ✅ (10.3)
- Parent-child chunking ✅ (10.4)
- Baseline vs. each strategy A/B report ✅ (10.5)
- Agentic RAG patterns (optional, deferred)

### Phase 11 – Production Readiness ✅ *(Stage G complete; 11.1-11.7)*
- Multi-stage Docker builds ✅ (11.1: builder/test/runtime, non-root, healthchecks)
- Docker Compose stack for API + Ollama + persistent Chroma/uploads/cache volumes ✅ (11.1)
- Structured logging (structlog)
- Configuration management and startup validation ✅ (11.2: pydantic-settings, complete `.env.example`, secret hygiene and rotation docs)
- Security (upload/content validation, path containment, API-key auth, rate limiting) ✅ (11.3)
- Reliability (bounded retries, DLQ replay, checksummed backup/restore and restore drill) ✅ (11.4)
- Performance (embedding batch/cache verification, async query offload, JSON `/metrics` endpoint, p95/throughput targets + baseline in `docs/PERFORMANCE.md`) ✅ (11.5)
- CI/CD (GitHub Actions CI gates, tag-driven releases, wheel/sdist, GHCR image, `CHANGELOG.md`) ✅ (11.6)
- Monitoring (Prometheus/Grafana hooks; in-process JSON `/metrics` implemented, external stack deferred)
- Deployment, ingestion, API and operations documentation ✅ (11.1-11.7: `DEPLOYMENT.md`, `INGESTION.md`, `API.md`, `RUNBOOK.md`, `DEVELOPMENT_LOG.md`, ADRs and `LICENSE`)

### Phase 2 – Detailed Implementation Plan (authoritative)

Source of truth: `E:\projects\airag_phase2_planning.md` (kept outside the repo).
This section mirrors that plan and adds live status; use **these** step IDs,
output paths and targets when choosing the next development task.

**Strategy:** modular, test-first, configurable, observable — loader abstraction
→ metadata → chunking → embedding/vector store → orchestration/CLI → errors/logging.

#### 2.1 Loader abstraction & factory

| Step | Description | Output | Status |
|------|-------------|--------|--------|
| 2.1.1 | `DocumentLoader` abstract base class | `loaders/base.py` | ✅ |
| 2.1.2 | `PDFLoader` (PyMuPDF) | `loaders/pdf.py` | ✅ |
| 2.1.3 | `DocxLoader`, `MarkdownLoader`, `TextLoader` | `loaders/*.py` | ✅ |
| 2.1.4 | `LoaderFactory` (extension → loader) | `factory.py` | ✅ |

#### 2.2 Text extraction & metadata

| Step | Description | Output | Status |
|------|-------------|--------|--------|
| 2.2.1 | `ExtractedDocument` dataclass | `models.py` | ✅ |
| 2.2.2 | PDF metadata: page count, title, author, dates | `pdf.py::extract_metadata()` | ✅ |
| 2.2.3 | DOCX metadata: core + custom properties | `docx.py::extract_metadata()` | ✅ |
| 2.2.4 | Markdown metadata: frontmatter, heading hierarchy | `markdown.py::extract_metadata()` | ✅ |
| 2.2.5 | Text metadata: encoding, line/char counts | `text.py::extract_metadata()` | ✅ |

#### 2.3 Chunking strategies

| Step | Description | Output | Status |
|------|-------------|--------|--------|
| 2.3.1 | `Chunker` protocol + `ChunkConfig` dataclass | `chunking/base.py` | ✅ (includes `Chunk` value object) |
| 2.3.2 | `FixedSizeChunker` (size + overlap, char/token aware) | `chunking/fixed.py` | ✅ (100% coverage) |
| 2.3.3 | `SentenceAwareChunker` (sentence boundaries + overlap) | `chunking/sentence.py` | ✅ (100% coverage; see deviation note) |
| 2.3.4 | `SemanticChunker` (embedding-based boundaries) | `chunking/semantic.py` | ✅ (100% coverage) |

#### 2.4 Embedding & vector store integration

| Step | Description | Output | Status |
|------|-------------|--------|--------|
| 2.4.1 | `EmbeddingService` (batched, cached, retry) | `embedding.py` | ✅ (100% coverage) |
| 2.4.2 | `VectorStoreWriter` (upsert by content hash) | `vector_store.py` | ✅ (100% coverage) |
| 2.4.3 | Chunk → embedding → document ID pipeline | `pipeline.py` (`EmbeddingPipeline`) | ✅ (100% coverage) |
| 2.4.4 | Idempotent write: hash → skip if exists | `vector_store.py` | ✅ (skip-if-unchanged implemented in 2.4.2) |

#### 2.5 Orchestration & CLI

| Step | Description | Output | Status |
|------|-------------|--------|--------|
| 2.5.1 | `IngestionPipeline` (load → extract → chunk → embed → store) | `pipeline.py` | ✅ (full orchestrator; 100% coverage) |
| 2.5.2 | CLI: `airag ingest <path> [--recursive] [--config]` | `cli/ingest.py` | ✅ (as `ingestion/cli.py`, full pipeline wired) |
| 2.5.2* | YAML/JSON config for chunking/embedding/loaders | `config/ingestion.yaml` | ✅ (`ingestion/config.py` + sample file) |
| 2.5.4 | Progress reporting (tqdm), resume/checkpoint | `pipeline.py` | ✅ (`CheckpointManager` + `TqdmProgress`, 100% coverage) |

> There is **no step 2.5.5** in the source plan. Directory traversal is a
> 2.5.1 responsibility; the existing service/CLI are documented against 2.5.1/2.5.2.

#### 2.6 Error handling & observability

| Step | Description | Output | Status |
|------|-------------|--------|--------|
| 2.6.1 | Exception hierarchy (`LoadError`, `ChunkError`, `EmbeddingError`) | `exceptions.py` | ✅ (finalized, 100% coverage) |
| 2.6.2 | Structured logging (JSON, correlation IDs) | `logging.py` | ✅ (100% coverage, CLI wired) |
| 2.6.3 | Metrics: files, chunks, latency | `metrics.py` | ✅ (100% coverage, pipelines + CLI wired) |
| 2.6.4 | Dead letter queue: failed files → retry / review | `dlq.py`, `pipeline.py` | ✅ (100% coverage, CLI retry wired) |

#### Testing framework and targets

| Module | Target coverage | Current |
|--------|-----------------|---------|
| `loaders/pdf.py` | 90% | 92% |
| `loaders/docx.py` | 90% | 100% |
| `loaders/markdown.py` | 90% | 95% |
| `chunking/base.py` | — (contract; not in plan table) | 100% |
| `chunking/fixed.py` | 95% | 100% |
| `chunking/sentence.py` | 85% | 100% |
| `chunking/semantic.py` | 80% | 100% |
| `embedding.py` | 90% | 100% |
| `exceptions.py` | — (not in plan table) | 100% |
| `logging.py` | — (not in plan table) | 100% |
| `metrics.py` | — (not in plan table) | 100% |
| `dlq.py` | — (not in plan table) | 100% |
| `retrieval/base.py` | — (6.1; not in Phase 2 plan table) | 100% |
| `retrieval/chroma.py` | — (6.2; not in Phase 2 plan table) | 100% |
| `retrieval/preprocessing.py` | — (6.3; not in Phase 2 plan table) | 100% |
| `retrieval/evaluation.py` | — (6.4; not in Phase 2 plan table) | 100% |
| `retrieval/factory.py` | — (6.5; not in Phase 2 plan table) | 100% |
| `generation/client.py` | — (7.1; not in Phase 2 plan table) | 100% |
| `generation/config.py` | — (7.1; not in Phase 2 plan table) | 100% |
| `generation/factory.py` | — (7.1; not in Phase 2 plan table) | 100% |
| `generation/prompts.py` | — (7.2; not in Phase 2 plan table) | 100% |
| `generation/context.py` | — (7.3; not in Phase 2 plan table) | 100% |
| `generation/grounding.py` | — (7.4; not in Phase 2 plan table) | 100% |
| `generation/service.py` | - (7.5; not in Phase 2 plan table) | 100% |
| `vector_store.py` | 95% | 100% |
| `pipeline.py` | — (2.4.3/2.5.1/2.5.4; not in plan table) | 100% |
| `config.py` | — (2.5.2; not in plan table) | 100% |
| `cli.py` | — (2.5.2; not in plan table) | 98% |

Integration scenarios (8): PDF→chunks→embeddings→ChromaDB; DOCX tables/images;
50-page PDF streaming; corrupted PDF → `LoadError`+DLQ; duplicate file → idempotent
upsert; recursive mixed-format directory; config override (`--chunk-size 500`);
resume after interrupt.
E2E scenarios (3): full ingest→query→answer with citations; incremental update;
metadata filtering.

Test layout: `tests/unit/` (loader, factory, model, service, CLI, retrieval, generation and API unit tests) plus
`tests/unit/ingestion/chunking/` for the 2.3.x contract and strategies, with
`tests/integration/` now holding the Stage D API tests, `tests/e2e/` still planned, and binary
`tests/fixtures/` avoided — generate small fixtures in `tmp_path` instead of committing binaries.

CI/CD gates (from the plan): `pytest tests/unit -x --cov=src/airag/ingestion
--cov-fail-under=85`; `pytest tests/integration -x --timeout=120`; `pytest tests/e2e
-x --timeout=300`; `ruff src/ tests/`; `mypy src/airag/ingestion`. The whole-tree
ruff gate currently has pre-existing debt in `test_pdf.py` and a few loader files.

#### Milestones

| Week | Focus | Deliverable | Status |
|------|-------|-------------|--------|
| 1 | Loaders + factory | All 4 loaders working, factory tested | ✅ |
| 2 | Chunking + metadata | 3 chunkers, full metadata extraction | ✅ (chunkers done; `section` metadata open) |
| 3 | Embedding + vector store | Batched embedding, idempotent ChromaDB writes | ✅ (services done; retrieval in Phase 6) |
| 4 | Pipeline + CLI + tests | End-to-end ingest, full test suite green | ✅ (orchestrator, CLI, config, checkpoint done) |

#### Definition of Done (Phase 2)

- [x] All 4 loaders handle varied test files without crashes
- [x] Chunking strategies produce correct overlap/size (fixed/sentence/semantic unit tests)
- [ ] Metadata includes: source, page, section, hash, timestamps (`section` not yet defined)
- [x] Idempotent: re-ingest same dir → 0 new chunks (orchestration test + live ChromaDB smoke)
- [x] Resume: interrupt between documents → restart completes (per-document checkpoint, two-run smoke)
- [ ] Observability: JSON logs, Prometheus metrics exposed
- [x] Coverage ≥85% unit (current: 99% ingestion, 100% API/vector-store/retrieval/generation/reliability/config/prompts/context/grounding/service/performance/release, 2223 tests)
- [x] Documentation: `docs/INGESTION.md` with config examples (11.7)

### Next step: Phase 12 → Post-readiness hardening

Phase 11 is complete: 11.1 container baseline, 11.2 configuration/secrets, 11.3 security, 11.4 reliability, 11.5 performance/metrics, 11.6 CI/CD and 11.7 documentation/runbooks/ADRs/`LICENSE` are implemented and verified. The next planned work is **Phase 12 - post-readiness hardening**:

- a separate E2E suite (upload -> ingest -> query -> delete) in CI;
- Prometheus/Grafana hooks and multi-worker metric aggregation;
- an external job store and shared rate limiter for horizontal scaling;
- TLS and a CORS policy for non-localhost deployments;
- scheduled, encrypted and offsite backups;
- optional vector-DB migration evaluation near ~1M vectors.


---

## Execution Status (Stages A-G)


### Status legend

✅ Completed · 🔄 Partially implemented / in progress · 📋 Planned · 🚫 Missing / not defined · ⚠️ Needs improvement

### Verified current state (2026-12-18)

- Last committed snapshot: `22b8a12 perf: add performance checks, async offload and latency targets (step 11.5)`; steps 11.6 (CI/CD) and 11.7 (documentation/runbooks) are implemented in this working tree and ready to commit together.
- Tests: **2223 passing, 3 skipped** (Python) and **105 passing** (frontend vitest); API **100%** (including auth, rate limit, upload validation and metrics), vector store **100%**, generation **100%**, reliability **100%** (backup/restore plus CLI), `performance.py` **100%**, `release.py` **100%** and ingestion 99%, retrieval/config **100%** and strategy benchmark **100%** coverage; whole-tree ruff (`src/airag tests`) and mypy (`airag`) are clean; CI workflow YAML and commands are statically validated and the same gates pass locally (no GitHub-hosted workflow run was executed here); the 11.7 docs contracts add 30 deterministic tests.
- Production code exists in `src/airag/config.py`, `src/airag/performance.py`, `src/airag/release.py`, `src/airag/ingestion/**`, `src/airag/retrieval/**`, `src/airag/generation/**`, `src/airag/api/**` and `src/airag/reliability/**`; labelled fixtures live in `tests/fixtures/queries.jsonl`. Retrieval is config-wired via `create_retriever()` (dense default, opt-in BM25 + dense fusion with metadata filters, opt-in cached multi-query rewriting, opt-in cross-encoder reranking with injectable rewriter/scorer, and automatic parent expansion when `chunker: parent_child`), `retrieval/benchmark.py` compares baseline vs. each strategy, and the Stage B results are recorded in `docs/EVALUATION.md`; generation via `create_ollama_client()`, and the Stage D API now exposes the app factory, health/readiness probes, error envelopes, multipart document upload with background ingestion job records, job/DLQ listing, document deletion with vector cleanup and a grounded query endpoint; the frontend provides the complete Stage E UI: ingestion dashboard, grounded chat, browser-persisted conversation history and accessible loading/error/empty states (9.1-9.5). Step 11.1 adds a three-stage `Dockerfile` (builder/test/runtime), a non-root UID 10001 runtime with `/healthz` healthchecks, `docker-compose.yml` for API + Ollama with persistent Chroma/uploads/DLQ/model-cache volumes, `.dockerignore`, pinned test tooling (`requirements-dev.txt`) and `docs/DEPLOYMENT.md`; model-free deployment tests parse each contract. Step 11.2 adds pydantic-settings constraints and cross-field validators for every environment setting, a complete and loadable `.env.example`, `.env`/`.env.*` exclusions in Git and the Docker build context, startup revalidation for injected settings, and deployment docs covering secret inventory, storage and rotation; model-free config tests cover the template, invalid startup values and secret hygiene. Step 11.3 adds constant-time API-key authentication (`X-API-Key` or Bearer) on every non-health route, production key requirements, a fixed-window per-IP rate limiter with 429/`Retry-After`/`X-RateLimit-*` headers and an injectable clock, PDF/DOCX/plain-text content validation with failed-upload cleanup, pre-delete path containment, and authenticating the frontend client; deterministic auth, rate-limit, upload and security integration tests cover the HTTP contracts. Step 11.4 adds capped exponential embedding retries wired through `Settings` -> `IngestionConfig` -> `create_components()`/`create_retriever()`, targeted and deduplicated `IngestionPipeline.retry_dlq(sources)` replay, an authenticated `POST /documents/dlq/retry` endpoint (409 when `DLQ_PATH` is unset), and a dependency-free `reliability` package whose zip bundle records every source file's size and SHA-256 in a versioned manifest. The backup CLI (`python -m src.airag.reliability backup|inspect|restore`) rejects unsafe paths, duplicate/symlink/directory zip entries, existing targets without `--force`, incomplete target maps and checksum mismatches before committing; directory restores stage and verify every file, then swap via sibling rename with rollback. A restore-drill integration test rebuilds real checkpoint and DLQ state, while deterministic failure tests cover corrupted archives and rollback. Step 11.5 adds `EMBEDDING_CACHE_SIZE` (default 1024) mapped through `Settings` -> `IngestionConfig` -> `create_components()`/`create_retriever()`, makes `EmbeddingService` cache/dimension/lazy-model initialization thread-safe, and offloads synchronous query preparation in `GenerationService.answer()`/`answer_stream()` with `asyncio.to_thread` while preserving the zero-LLM refusal gate. It adds a shared app-wide `MetricsRegistry`, the authenticated and rate-limited `GET /metrics` endpoint exposing files/chunks counters and load/chunk/embed/store/query latency histograms, `/query` latency instrumentation, and schema mirrors; `docs/PERFORMANCE.md` records the embedding cache/batch verification, async-path notes, `/metrics` behavior, targets (grounded query p95 <= 5000 ms, refusal p95 <= 500 ms, ingestion >= 10 chunks/s) and a clearly separated local model-free baseline. Step 11.6 adds `.github/workflows/ci.yml` (Python 3.12 backend lint/mypy/full model-free suite with an 85% coverage gate and coverage artifact, Node 22 frontend tests/build/lint), `.github/workflows/release.yml` (on `v*.*.*` tags: stdlib-only `src/airag/release.py` tag/version/CHANGELOG validation, `python -m build` wheel/sdist, GHCR runtime-image push and GitHub Release with attached artifacts), `CHANGELOG.md` (Keep-a-Changelog, `0.1.0`) and deterministic static workflow/release tests; the whole-tree ruff and mypy gates were also cleaned up so CI can enforce them. Step 11.7 adds the complete documentation set (`INGESTION.md`, `API.md`, `RUNBOOK.md`, `DEVELOPMENT_LOG.md`), a refreshed `DEPLOYMENT.md`, accepted ADRs 004-013 with a deferred-decision table, an MIT `LICENSE`, and `tests/unit/test_docs_contracts.py`, which statically verifies required files/sections, local links, API routes, ingestion CLI options, `IngestionConfig` fields, ADR index consistency and README/roadmap status.
- `demo/session_1_*.py` are learning scripts with model-free self-tests; they are not production services.
- `docs/ARCHITECTURE.md`, `DECISIONS.md`, `LEARNING_ROADMAP.md` and `RAG_CONCEPTS.md` contain substantial reference material. The 11.7 set now includes `docs/INGESTION.md`, `docs/API.md`, `docs/RUNBOOK.md` and `docs/DEVELOPMENT_LOG.md`; `DECISIONS.md` holds accepted ADRs 001-013 plus deferred decisions. `docs/ARCHITECTURE.md` was last refreshed on 2026-11-09 and is a useful conceptual reference, not a step-status source.

### Gap analysis

| Category | Items | Evidence / notes |
|----------|-------|------------------|
| ✅ Completed | Phases 0-2 (Phase 2 steps 2.1.1-2.6.4), Phase 6 steps 6.1-6.5 and Phase 7 steps 7.1-7.5 | Loaders, factory, models, metadata, 4 chunkers, embedding service, vector writer, pipelines, CLI, config, progress/checkpoint, finalized exceptions, structured JSON logging, in-process metrics, JSONL DLQ with retry, retrieval protocol/result, Chroma retriever, query preprocessing, evaluation harness, config-driven retriever factory, a retrying typed Ollama client with config/env wiring, validated grounded prompt/citation templates, a deduplicated token-budgeted context assembler, a zero-LLM-call grounding gate, and a streaming/non-streaming generation service; all unit-tested |
| ✅ Completed | API (Stage D, 8.1-8.6) | App factory/health/readiness/error wiring, document upload with background jobs, document/job/DLQ listing + delete, grounded query endpoint, finalized error-status mapping and ASGI/OpenAPI integration tests |
| ✅ Completed | Frontend (Stage E, 9.1-9.5) | Ingestion dashboard, grounded chat with clickable citation previews, persisted conversation history and accessible loading/error/empty states are implemented; Stage E is complete |
| ✅ Completed | Advanced RAG (Stage F, 10.1-10.5) | BM25 + dense hybrid retrieval, opt-in cross-encoder reranking, opt-in cached multi-query rewriting, opt-in parent-child chunking with automatic parent expansion and a strategy benchmark/A-B report are implemented and config-wired; Stage B results and opt-in rationale are in `docs/EVALUATION.md` |
| ✅ Completed | Production readiness (Phase 11.1-11.7) | Multi-stage Docker image, Compose stack, non-root runtime, healthchecks, startup-validated configuration, complete `.env.example`, secret hygiene, deployment/rotation docs, upload content validation, path containment, API-key authentication, rate limiting, capped embedding retries, DLQ replay, checksummed backup/restore with a drill, embedding batch/cache verification, async query offload, `/metrics` endpoint, documented performance targets/baseline, GitHub Actions CI gates, tag-driven releases (wheel/sdist, GHCR image, CHANGELOG), ingestion/API guides, operations runbook, development log, refreshed ADRs, MIT `LICENSE` and docs-contract tests |
| 🚫 Missing | Separate E2E suite (planned Phase 12) | Unit, integration, security and restore-drill suites exist; a browser/API E2E job is not implemented |
| ⚠️ Needs improvement | Stale README statuses, duplicate chunk-size settings, model-download strategy, empty `src/airag/core/`, stray `pyproject.toml.bak` | See [Appendix C](#appendix-c-known-issues-risks-and-technical-debt) |

### Phase sequence overview

| Stage | Phase | Objective | Depends on | Status |
|-------|-------|-----------|------------|--------|
| A | 2.6 | Error handling, observability, failure recovery | Phase 2 ingestion (done) | ✅ Completed |
| B | 6 | Retrieval service over stored chunks | A (errors/metrics), vector store | ✅ Completed (6.1–6.5) |
| C | 7 | Grounded answer generation with citations | B, embedding model, Ollama | ✅ Completed (7.1–7.5) |
| D | 8 | FastAPI REST API exposing ingestion + Q&A | A–C | ✅ Completed (8.1-8.6) |
| E | 9 | React frontend | D | ✅ Completed (9.1-9.5) |
| F | 10 | Advanced RAG (hybrid, rerank, rewrite, parent-child) | B–D + evaluation harness | ✅ Completed (10.1-10.5) |
| G | 11 | Production readiness (security, deploy, ops, docs) | A–E | ✅ Completed (11.1-11.7) |

Cross-cutting work (documentation, integration/E2E tests, CI) advances with every stage; it is not deferred to the end.

---

### Stage A — Phase 2.6: Error handling & observability ✅ **Completed**

**Objective:** make failures typed, visible and recoverable before adding online query/generation paths.

**Scope:** `exceptions.py`, new `logging.py` / `metrics.py`, DLQ in `pipeline.py`, CLI/API error boundaries.

**Implementation tasks**
- [x] 2.6.1 Finalize exception hierarchy: removed `TODO(2.6.1)`; added `VectorStoreError` and `PipelineError` under `IngestionError`; existing error behaviour unchanged. HTTP status mapping deferred to Phase 8.
- [x] 2.6.2 Structured logging: `logging.py` with a JSON formatter (`python-json-logger`) and correlation-ID `ContextVar`; configured once at the CLI boundary via global `--log-level`; stderr only, sensitive `extra` fields redacted; module-level `getLogger(__name__)` calls unchanged.
- [x] 2.6.3 Metrics: dependency-free `metrics.py` with thread-safe counters and latency histograms; `snapshot()` exposes a future HTTP shape; instrumented in `EmbeddingPipeline` (embed/store + chunk counters) and `IngestionPipeline` (files + load/chunk latency); CLI summary/JSON include metrics.
- [x] 2.6.4 Dead letter queue: `dlq.py` JSONL queue (source, error type/message, timestamp, hash, chunk count) with dedup, `pending_sources()` review list, `remove()`/`clear()`, pipeline failure recording and `retry_dlq()`; CLI `--dlq` / `--retry-dlq` flags and `dlq` info in JSON output.

**Technical considerations:** use stdlib `logging` + `python-json-logger` (already declared); no new heavy dependency; correlation IDs must survive CLI and future async API paths.

**Dependencies:** Phase 2 ingestion code (done). Blocks metric endpoints in Phase 8 and retry UX in Phase 9.

**Deliverables:** `exceptions.py` final, `logging.py`, `metrics.py`, DLQ support in `pipeline.py`, `tests/unit/test_logging.py`, `test_metrics.py`, updated exception tests.

**Acceptance criteria:** no `TODO(2.6.1)` remains; one JSON log line per processed file with a correlation ID; metrics counters match `PipelineRunResult`; failed file appears in DLQ and can be retried; all gates green.

**Testing:** unit tests for formatter/context, metric increments, DLQ round-trip; integration test with one corrupt PDF + one good TXT.

---

### Stage B — Phase 6: Retrieval service ✅ **Completed**

**Objective:** answer “which stored chunks are relevant to this question?” with measurable quality.

**Scope:** `src/airag/retrieval/` — protocol, Chroma implementation, query preprocessing, evaluation and config wiring.

**Implementation tasks**
- [x] 6.1 `Retriever` protocol and `RetrievalResult` (chunk text, score, source/page/section metadata) — `src/airag/retrieval/base.py`, 100% coverage.
- [x] 6.2 `ChromaRetriever`: query embedding via `EmbeddingService`, top-k, `score_threshold`, metadata filters (`source`, `format`, `page`), collection/persist path from config — `src/airag/retrieval/chroma.py`, 100% coverage.
- [x] 6.3 Query preprocessing: whitespace normalization, optional expansion; length guard against embedding model token limit — `src/airag/retrieval/preprocessing.py`, wired into `ChromaRetriever`, 100% coverage.
- [x] 6.4 Retrieval evaluation harness: recall@k / precision@k / MRR on a small labelled query set committed as `tests/fixtures/queries.jsonl`, with a deterministic `FixtureRetriever`, JSON/human report CLI and optional baseline regression — `src/airag/retrieval/evaluation.py`, 100% coverage.
- [x] 6.5 Config wiring: `retrieval_top_k`, `score_threshold`, `max_query_tokens` and `expansion_map` on `IngestionConfig`, an env→config bridge (`from_settings`), `create_retriever()` / `create_preprocessor()` factories, configured retriever defaults and evaluation `--config` defaults — `src/airag/retrieval/factory.py`, 100% coverage.

**Dependencies:** Stage A metrics/errors; vector store and embedding service (done). Unblocks Stage C and the API query endpoint.

**Deliverables:** `retrieval/base.py`, `chroma.py`, `preprocessing.py`, `evaluation.py`, `factory.py`, `tests/unit/test_retrieval*.py`, `tests/fixtures/queries.jsonl`.

**Acceptance criteria:** given an ingested corpus, a known query returns the expected chunk in top-k; metadata filters reduce results correctly; evaluation command prints recall@k and MRR; no results → empty list, not an exception; config-provided top-k/threshold reach the retriever without call-site duplication.

**Testing:** unit with a fake collection; integration with real ChromaDB ephemeral and injected embeddings; quality regression test on the labelled fixture set; config layering/factory/evaluation-default tests with no model download.

---

### Stage C – Phase 7: LLM integration & generation ✅ **Completed**

**Objective:** produce grounded answers with citations, or explicitly refuse when context is insufficient.

**Scope:** `src/airag/generation/` – Ollama client, prompts, context assembly, grounding gate, streaming service.

**Implementation tasks**
- [x] 7.1 `OllamaClient`: async wrapper over `ollama`/`httpx` with config model/options/timeouts, bounded retries with backoff, generate/chat/stream/complete, typed errors → `src/airag/generation/{config,client,factory}.py`, 100% coverage.
- [x] 7.2 Prompt templates: validated grounding system prompt, user/context template, refusal string, citation formatting/parsing (`[source, page]`) and prompt-injection-safe rendering → `src/airag/generation/prompts.py`, 100% coverage.
- [x] 7.3 Context assembler: top-k retrieval results → deduplicated, token-budgeted, citation-ready context block with injectable/lazy tokenizer and assembly stats → `src/airag/generation/context.py`, 100% coverage.
- [x] 7.4 Grounding gate: no results, `best_score < threshold` or empty assembled context → `DEFAULT_REFUSAL_MESSAGE` with zero LLM calls; immutable decision with reason/score/count stats and settings bridge → `src/airag/generation/grounding.py`, 100% coverage.
- [x] 7.5 Generation service: `retrieve -> assemble -> gate -> prompt -> client` orchestration with `answer()` and `answer_stream()`; refusals return/yield without LLM calls; parsed citations and provenance in `GenerationAnswer`; provider failures propagate as typed `GenerationError` → `src/airag/generation/service.py`, 100% coverage.

**Dependencies:** Stage B retriever, Ollama installed locally for manual checks; tests use a fake client.

**Deliverables:** `generation/client.py`, `config.py`, `factory.py`, `prompts.py`, `context.py`, `grounding.py`, `service.py`, `tests/unit/test_generation_*.py`.

**Acceptance criteria:** answer text contains at least one valid citation when context is sufficient; insufficient context returns the refusal string and makes zero LLM calls; streaming yields incremental chunks; provider failure raises a typed error.

**Testing:** unit with fake client/retriever; prompt-injection and context dedupe/budget tests; refusal and streaming tests assert zero LLM calls; optional manual smoke with `llama3.2:3b`.
---

### Stage D — Phase 8: FastAPI RAG API ✅ **Completed**

**Objective:** expose ingestion and Q&A over HTTP with validated contracts and OpenAPI docs.

**Scope:** `src/airag/api/` — app factory, routers, schemas, error handlers, background ingest.

**Implementation tasks**
- [x] 8.1 App factory + `Settings` validation; health (`/healthz`) and readiness (`/readyz`) endpoints.
- [x] 8.2 `POST /documents` upload: file size/type validation, stream to `upload_dir`, enqueue `IngestionPipeline.ingest` as a background task, return job ID - `api/routers/documents.py`, `api/jobs.py`, `api/deps.py`.
- [x] 8.3 `GET /documents` and `GET /jobs/{id}` for status/DLQ entries; `DELETE /documents/{id}` with vector-store cleanup decision - `api/routers/documents.py`, `api/routers/jobs.py`, `api/exceptions.py`, `VectorStoreWriter.delete_by_source()`.
- [x] 8.4 `POST /query`: Pydantic request/response models, call retriever + generation service, return answer + citations + scores.
- [x] 8.5 Error handlers mapping `IngestionError` subclasses to HTTP 400/404/409/422/503; correlation IDs from Stage A in response headers.
- [x] 8.6 Integration tests with `httpx.ASGITransport`; OpenAPI/Swagger at `/docs`.

**Dependencies:** Stages A–C; Pydantic/FastAPI already installed. Blocks frontend and production deployment.

**Deliverables:** `api/main.py`, `api/routers/`, `api/schemas.py`, `tests/integration/test_api.py`.

**Acceptance criteria:** upload→query→answer-with-citations works end-to-end without model download in tests; invalid file returns 422; `/docs` renders; CI runs integration tests.

---

### Stage E — Phase 9: Frontend ✅

**Objective:** usable browser UI for document management and grounded chat.

**Scope:** `frontend/` React + TypeScript (Vite), API client, three screens.

**Implementation tasks**
- [x] 9.1 Project scaffold, env-based API base URL, typed API client.
- [x] 9.2 Document list/upload with progress and job status polling.
- [x] 9.3 Chat interface rendering answer, clickable citations opening source text/page.
- [x] 9.4 Conversation history panel persisted in browser storage.
- [x] 9.5 Error/empty states and basic accessibility.

**Dependencies:** Stage D API contract. Deliverables: `frontend/`, `npm run dev` and build instructions.

**Acceptance criteria:** upload a PDF, ask a question, see answer with working citations; build passes; no secrets in frontend bundle.

---

### Stage F — Phase 10: Advanced RAG ✅ *(10.1-10.5 complete)*

**Objective:** improve retrieval quality with measurable A/B comparisons, not by default complexity.

**Scope:** hybrid search, reranking, query rewriting, parent-child chunking, optional agentic patterns.

**Implementation tasks**
- [x] 10.1 BM25 + dense hybrid retriever (`rank-bm25`) with weighted fusion, Chroma-style metadata filters and config/env wiring; dense remains the default.
- [x] 10.2 Cross-encoder reranker behind a feature flag; model choice documented (`cross-encoder/ms-marco-MiniLM-L-6-v2`, lazy-loaded, sigmoid scores, injectable scorer).
- [x] 10.3 Query rewriting / multi-query expansion with cache (rule-based phrase alternatives, bounded LRU rewrite cache, max-score fusion, opt-in via `enable_multi_query`).
- [x] 10.4 Parent-child chunking strategy implementing the same `Chunker` protocol (sentence-aware parents and children, parent text/span in child metadata, automatic parent expansion in `create_retriever()`, opt-in via `chunker: parent_child`).
- [x] 10.5 Evaluation report comparing baseline vs. each strategy on the Stage B labelled set (`retrieval/benchmark.py` with injectable retrievers/config factory, text/JSON/Markdown output, `config/benchmark/` overlays and `docs/EVALUATION.md`).

**Dependencies:** Stages B–D + evaluation harness. Acceptance: each strategy shows a measured gain or is disabled with rationale; no regression in baseline tests. Hybrid mode (10.1) is opt-in: fused scores are normalized per query, so dense-only similarity/grounding thresholds must be recalibrated before enabling it. Reranking (10.2) is also opt-in (`enable_reranking`, default off): its scores are cross-encoder sigmoid probabilities, so `score_threshold`/grounding thresholds need the same recalibration. Multi-query (10.3) is opt-in (`enable_multi_query`, default off), is a no-op until `query_rewrites` is configured, and preserves the base score scale by fusing with the maximum score. Parent-child chunking (10.4) is opt-in via `chunker: parent_child`; children are embedded and scored, parent text is fetched from metadata after ranking so ordering and thresholds keep their child-level meaning. 10.5 measured the Stage B comparison (`docs/EVALUATION.md`): hybrid, reranking and multi-query each gain +0.167 MRR; parent-child is neutral by design and stays disabled with that rationale; defaults remain dense pending real-corpus threshold calibration.

---

### Stage G — Phase 11: Production readiness ✅

**Objective:** make the application deployable, observable, secure and recoverable.

**Scope:** containers, configuration/secrets, security, performance, operations, documentation, release.

**Implementation tasks**
- [x] 11.1 Multi-stage `Dockerfile` (build/test/runtime), `docker-compose.yml` for app + Chroma volume + Ollama, non-root user, healthchecks.
- [x] 11.2 Secrets/config: `.env.example` complete and loadable; `pydantic-settings` constraints/validators run at startup and on injected settings; `.env`/`.env.*` excluded from Git and Docker builds; credential inventory and rotation documented in `docs/DEPLOYMENT.md`.
- [x] 11.3 Security: upload validation (extension allowlist, PDF/DOCX/text magic bytes, size cap), path-traversal checks, API-key auth (JWT/user sessions deferred) and fixed-window rate limiting. Production requires a 16+ character key; health probes stay public.
- [x] 11.4 Reliability: capped exponential embedding retries (config/env/CLI bridge), authenticated and targeted DLQ replay, checksummed Chroma/checkpoint/DLQ backup + restore CLI (`python -m src.airag.reliability`) and a restore-drill integration test. See `docs/DEPLOYMENT.md#backup-and-restore-114`.
- [x] 11.5 Performance: verified embedding batch/cache settings (`EMBEDDING_BATCH_SIZE`, `EMBEDDING_CACHE_SIZE`, thread-safe cache), offloaded synchronous query preparation with `asyncio.to_thread`, added authenticated/rate-limited `GET /metrics` (files/chunks counters + load/chunk/embed/store/query p50/p95) and recorded p95 query / ingestion throughput targets plus a local model-free baseline in `docs/PERFORMANCE.md`.
- [x] 11.6 CI/CD: `.github/workflows/ci.yml` (Python 3.12 ruff + mypy + full model-free pytest with an 85% coverage gate and artifact upload; Node 22 frontend test/build/lint), `.github/workflows/release.yml` on `v*.*.*` tags (tag/version/CHANGELOG validation, wheel/sdist build, GHCR runtime image, GitHub Release), `CHANGELOG.md` and deterministic static tests.
- [x] 11.7 Documentation: `docs/INGESTION.md`, `docs/API.md`, `docs/RUNBOOK.md`, `docs/DEVELOPMENT_LOG.md`, refreshed `docs/DEPLOYMENT.md` and ADRs, MIT `LICENSE` and deterministic docs-contract tests.

**Acceptance criteria:** all Phase 11 implementation tasks are complete; `docker compose up` is documented and statically validated (a live Docker run remains a release smoke test); the restore drill succeeds; CI-equivalent gates pass locally; an on-call person can follow the runbook without asking the author. The separate E2E suite is explicitly deferred to Phase 12.

---

### Production-readiness checklist

- [ ] Application starts from a clean checkout via documented commands; `/healthz` and `/readyz` return 200.
- [x] No secrets or credentials in the repository; configuration validated at startup.
- [x] Uploads validated by extension, magic bytes and size; path traversal rejected.
- [x] Authentication and rate limiting enabled on all non-health endpoints.
- [x] JSON logs with correlation IDs from Stage A; authenticated `/metrics` endpoint exposes files/chunks/latency (11.5).
- [x] Retries/backoff on Ollama and embedding calls; failures land in DLQ with replay path.
- [x] ChromaDB data and checkpoint files have documented backup + tested restore.
- [x] Integration and security tests pass in CI; unit coverage gate ≥85% (11.6 CI runs unit, integration and security suites with an 85% coverage gate; the separate browser/API E2E suite is deferred to Phase 12).
- [x] p95 query latency and ingestion throughput targets measured and documented (`docs/PERFORMANCE.md`, `src/airag/performance.py`, deterministic tests).
- [x] Deployment, operations and rollback runbooks exist; `LICENSE` and CHANGELOG present (11.7 added `docs/RUNBOOK.md`, `docs/INGESTION.md`, `docs/API.md`, `docs/DEVELOPMENT_LOG.md`, ADRs and MIT `LICENSE`).

### Development log and next action

1. **Done → Stage A / 2.6.1:** finalized `exceptions.py` (no `TODO(2.6.1)`), added `VectorStoreError`/`PipelineError`, kept existing error behaviour, with tests and README updated.
2. **Done → 2.6.2 structured logging:** added `logging.py`, CLI `--log-level`, correlation IDs and redaction; 12 new tests.
3. **Done → 2.6.3 metrics:** added `metrics.py`, instrumented both pipelines and CLI output; 13 new tests.
4. **Done → 2.6.4 DLQ:** added `dlq.py`, pipeline failure recording, `retry_dlq()` and CLI flags; 18 new tests.
5. **Done → Stage B / 6.1:** added `src/airag/retrieval/base.py` with `RetrievalResult`, `Retriever` protocol and validation helpers; 35 new tests.
6. **Done → 6.2 `ChromaRetriever`:** added `retrieval/chroma.py` with injected/lazy Chroma, threshold/filters and result mapping; 24 new tests.
7. **Done → 6.3 query preprocessing:** added `retrieval/preprocessing.py` with whitespace/case/expansion/token-limit controls and wired it into `ChromaRetriever`; 25 new tests.
8. **Done → 6.4 evaluation harness:** added `retrieval/evaluation.py`, `tests/fixtures/queries.jsonl`, metrics/CLI/baseline checks; 35 new tests.
9. **Done → 6.5 config wiring:** added retrieval fields to `IngestionConfig`, `from_settings()` layering, `retrieval/factory.py`, configurable `ChromaRetriever` defaults and evaluation `--config`; 34 new tests (599 total).
10. **Done → Stage C / 7.1 Ollama client:** added `generation/config.py`, `client.py` and `factory.py` with env/YAML layering, bounded retry/backoff, generate/chat/stream/mode dispatch, typed errors and lazy provider injection; 160 new tests (759 total).
11. **Done → Stage C / 7.2 prompt templates:** added `generation/prompts.py` with grounded system/user/refusal templates, placeholder validation, citation formatting/parsing and injection-safe rendering; 76 new tests (835 total).
12. **Done → Stage C / 7.3 context assembler:** added `generation/context.py` with chunk/text deduplication, rank preservation, canonical citation headers, token-budgeted greedy packing with truncation, lazy/injectable tokenizer and assembly statistics; 66 new tests (901 total).
13. **Done -> Stage C / 7.4 grounding gate:** added `generation/grounding.py` with a pure, immutable decision (`no_results` / `below_threshold` / `empty_context` / `grounded`), best-score threshold from `Settings.similarity_threshold`, optional 7.3 context check, refusal constant and structural zero-LLM-call guarantee; 79 new tests (980 total).
14. **Done -> Stage C / 7.5 generation service:** added `generation/service.py` with `GenerationAnswer` + `GenerationService` (`retrieve -> assemble -> gate -> prompt -> client`), non-streaming `answer()` and streaming `answer_stream()`, gate-first refusal with zero LLM calls, citation/provenance packaging and typed-error passthrough; 31 new tests (1011 total).
15. **Done -> Stage D / 8.1 FastAPI app factory:** added `src/airag/api/` (`main.py` app factory + settings validation + correlation-id middleware, `errors.py` `IngestionError`/request-validation handlers, `schemas.py`, `routers/health.py` `/healthz`+`/readyz`), plus 35 integration tests (1046 total, 1 skipped).
16. **Done -> Stage D / 8.2 document upload endpoint:** added `api/routers/documents.py` (`POST /documents` multipart upload, extension/size validation, chunked streaming to `upload_dir`, background `IngestionPipeline.ingest`), `api/jobs.py` (thread-safe bounded job registry), `api/deps.py` (request accessors + lazy real pipeline) and `JobResponse`; 83 new tests (1129 total, 1 skipped).
17. **Done -> Stage D / 8.3 document and job endpoints:** added `GET /documents` (status/limit filters), `GET /jobs/{job_id}`, `GET /documents/dlq`, `DELETE /documents/{job_id}` with vector cleanup via `VectorStoreWriter.delete_by_source()`, `api/exceptions.py` (404/409 mapping), `vector_store` injection, `Settings.dlq_path` and DLQ wiring in the lazy pipeline; 40 new tests (1169 total, 1 skipped).
18. **Done -> Stage D / 8.4 query endpoint:** added `api/routers/query.py`, `QueryRequest`/`QueryResponse`/citation/score schemas, `build_generation_service()`/`get_generation_service()` deps and `generation_service` injection; 19 new tests (1188 total, 1 skipped).
19. **Done -> Stage D / 8.5 error-status mapping:** finalized the ordered `_STATUS_BY_TYPE` table (incl. explicit `APIError -> 500`), normalized framework `HTTPException`s and unexpected exceptions into the shared envelope with correlation headers; 20 new tests (1208 total, 1 skipped).
20. **Done -> Stage D / 8.6 ASGI integration tests:** added `tests/integration/test_api_asgi.py` (explicit `httpx.ASGITransport`, OpenAPI route/schema contract, Swagger UI, upload->query->delete round trip, refusal/validation paths); 8 new tests (1216 total, 1 skipped). Stage D complete.
21. **Done -> Stage E / 9.1 frontend scaffold:** added `frontend/` (Vite 8 + React 19 + TypeScript 7) with `src/api/types.ts` (Stage D schema mirrors), `src/api/client.ts` (`ApiClient`/`ApiError`/`apiClient`, `VITE_API_BASE_URL`), an app shell and 17 vitest tests (14 client + 3 app); build and oxlint clean. Next: document UI, chat with citations and history panels (9.2-9.5).
22. **Done -> Stage E / 9.2 document dashboard:** added `hooks/useIngestionJobs.ts` (list/upload/delete + polling while jobs are active), `components/UploadForm.tsx` (file picker + byte progress) and `components/DocumentList.tsx` (status table, delete for terminal jobs), XHR upload progress in the API client, `lib/format.ts`, and 31 new vitest tests (48 total); build and oxlint clean. Next: 9.3 chat interface.
23. **Done -> Stage E / 9.3 chat interface:** added `hooks/useChat.ts`, `components/ChatPanel.tsx` (grounded answer, refusal/error states, clickable citations with source text previews and a retrieved-passage fallback), the additive `/query` result `text` field, and 18 new vitest tests (66 total); build and oxlint clean. Next: 9.4 conversation history.
24. **Done -> Stage E / 9.4 conversation history:** added `lib/chatHistory.ts` (versioned `localStorage` key `airag.chat.history.v1`, untrusted-JSON normalization, 20-entry cap, duplicate handling, graceful storage failure), `components/ConversationHistory.tsx` (newest-first list, active state, remove/clear controls) and history/restore/remove/clear support in `hooks/useChat.ts`; 27 new vitest tests (93 total); build and oxlint clean. Next: 9.5 error/empty states and accessibility.
25. **Done -> Stage E / 9.5 error/empty states and accessibility:** added a skip link and focus-visible styles; client-side upload extension validation with hint/error wiring and busy state; document loading/error/empty distinction, table caption, live count summary and uniquely named delete actions; chat idle state, live answer announcement, focus-managed source previews with Escape/Close return and `aria-busy`; clearer history copy and clear-history label; dark-mode status contrast; 8 new vitest tests (101 total); build and oxlint clean. Stage E complete. Next: Stage F / 10.1 hybrid retrieval.
26. **Done -> Stage F / 10.1 hybrid retrieval:** added `retrieval/filters.py` (Chroma-style metadata operators), `retrieval/bm25.py` (`BM25Retriever` over an in-memory corpus + `ChromaBM25Retriever` refreshing from the same collection), `retrieval/hybrid.py` (best-score normalization, weighted dense/sparse fusion, deeper candidate pool), factory/config/env wiring (`retrieval_strategy`, weights, candidate multiplier) and exports; dense stays the default to avoid uncalibrated grounding thresholds; 163 new tests (1379 total, 1 skipped), retrieval/config 100% coverage. Next: 10.2 reranking.
27. **Done -> Stage F / 10.2 cross-encoder reranking:** added `retrieval/reranking.py` (`CrossEncoderReranker` + `RerankingRetriever`), factory/config/env wiring (`enable_reranking`, `reranker_model`, `reranker_candidate_multiplier`, `reranker_batch_size`) and exports; reranking stays opt-in and composes with dense or hybrid retrieval; 99 new tests (1478 total, 1 skipped), retrieval/config 100% coverage. Next: 10.3 query rewriting / multi-query.
28. **Done -> Stage F / 10.3 query rewriting / multi-query:** added `retrieval/rewriting.py` (`RuleBasedQueryRewriter`, `QueryRewriteCache`, `CachedQueryRewriter`, `MultiQueryRetriever`), factory/config/env wiring (`enable_multi_query`, variant/candidate/cache settings, `query_rewrites`) and exports; multi-query stays opt-in, composes before reranking and preserves the base score scale via max-score fusion; 153 new tests (1631 total, 1 skipped), retrieval/config 100% coverage. Next: 10.4 parent-child chunking.
29. **Done -> Stage F / 10.4 parent-child chunking:** added `ingestion/chunking/parent_child.py` (`ParentChildChunker` emitting sentence-aware child chunks with parent text/span metadata) and `retrieval/parent_child.py` (`ParentExpandingRetriever` deduplicating children by parent before prompt assembly), factory/config/env/CLI wiring (`chunker: parent_child`, `parent_chunk_size`, `parent_candidate_multiplier`) and exports; opt-in and model-free, with child-level scores and thresholds preserved; 80 new tests (1711 total, 1 skipped), parent-child chunker, retrieval and config at 100% coverage. Next: 10.5 evaluation report.
30. **Done -> Stage F / 10.5 evaluation report:** added `retrieval/benchmark.py` (`BenchmarkReport`/`StrategyReport`, injectable `compare_retrievers`/`compare_configs`, text/JSON/Markdown output and a config-driven CLI), lazy package exports, `config/benchmark/*.yaml` overlays and `docs/EVALUATION.md`; the deterministic Stage B comparison records +0.167 MRR for hybrid, reranking and multi-query, neutral MRR for parent-child, and keeps dense as the default pending threshold calibration; 66 new tests (1777 total, 1 skipped), benchmark module at 100% coverage. Stage F complete. Next: Stage G / 11.1 multi-stage Dockerfile.
31. **Done -> Stage G / 11.1 container baseline:** added a three-stage `Dockerfile` (`builder` → `test` → `runtime`), a CPU-torch builder, pinned test tooling in `requirements-dev.txt`, a non-root UID/GID 10001 runtime with `/healthz` healthchecks and single-worker uvicorn, `docker-compose.yml` for the API + Ollama with persistent Chroma/uploads/DLQ/HF/Ollama volumes and localhost-only ports, `.dockerignore`, `.env.example` Compose overrides and `docs/DEPLOYMENT.md`; 27 deployment-contract tests (1804 total, 1 skipped) parse the artifacts without a Docker daemon. Next: Stage G / 11.2 secrets/config.
32. **Done -> Stage G / 11.2 configuration/secrets:** added field and cross-field validation to `Settings` (port range, chunk size/overlap, parent-child sizing, strategy/distance/mode choices, hybrid weights, thresholds, URLs, booleans, `APP_ENV=production` requires `DEBUG=false`), startup revalidation for injected/mutated settings with field-specific errors, a complete `.env.example` that loads as-is (JSON or comma-separated `ALLOWED_EXTENSIONS` via the `NoDecode` marker, raising the `pydantic-settings` floor to 2.7), `.env`/`.env.*` exclusions with a `.env.example` negation in both `.gitignore` and `.dockerignore`, `APP_ENV` support, the `AIRAG_IMAGE_TAG` typo fix, and deployment docs with a credential inventory and rotation procedure; 52 new model-free tests (1856 total, 1 skipped). Next: Stage G / 11.3 security.
33. **Done -> Stage G / 11.3 security:** added `api/auth.py` (constant-time `X-API-Key`/Bearer checks, health-only public paths, 401 envelope with `WWW-Authenticate`), `api/rate_limit.py` (thread-safe fixed-window limiter keyed by peer IP, injectable monotonic clock, pruning, 429 envelope with `Retry-After`/`X-RateLimit-*`), `api/upload_validation.py` (PDF `%PDF-`, DOCX ZIP + `[Content_Types].xml`, plain-text BOM/binary sniffing), middleware ordering (correlation ID -> rate limit -> auth), startup key requirements (`API_KEY` required and 16+ chars in production, format-validated everywhere), rate-limit settings, failed-upload cleanup, pre-delete path containment, Compose fail-fast `API_KEY`, `VITE_API_KEY` client support and deployment/README security docs; 109 new Python tests (1965 total, 1 skipped) and 4 new frontend tests (105 total). Next: Stage G / 11.4 reliability.
34. **Done -> Stage G / 11.4 reliability:** added configurable embedding retry caps (`embedding_max_retries`, `embedding_retry_backoff`, `embedding_max_retry_backoff`) with `.env.example`/sample-YAML wiring and capped exponential sleeps; extended `IngestionPipeline.retry_dlq(sources)` to replay a validated, deduplicated subset and added `POST /documents/dlq/retry` with aggregate/per-file results and 409 when the queue is unconfigured; added `src/airag/reliability/` (versioned SHA-256 manifest, structural inspection, full verification, atomic create, preflight/staged/rollback restore, safe CLI) and `docs/DEPLOYMENT.md#backup-and-restore-114`; 90 new Python tests (2055 total, 3 skipped), reliability package 100% coverage, restore-drill integration test. Next: Stage G / 11.5 performance.
35. **Done -> Stage G / 11.5 performance:** added `EMBEDDING_CACHE_SIZE` (default 1024) and wired it with `EMBEDDING_BATCH_SIZE` through `Settings` -> `IngestionConfig` -> `create_components()`/`create_retriever()`; made `EmbeddingService` LRU cache/dimension/lazy-model init thread-safe; offloaded synchronous `GenerationService._prepare()` via `asyncio.to_thread` in `answer()`/`answer_stream()` while preserving zero-LLM refusals; added a shared app-wide `MetricsRegistry`, authenticated/rate-limited `GET /metrics` (files/chunks counters + load/chunk/embed/store/query p50/p95), `/query` latency instrumentation, schemas/OpenAPI/frontend types; added `src/airag/performance.py` measurement helpers/targets and `docs/PERFORMANCE.md` with a clearly separated local model-free baseline; 75 new Python tests (2130 total, 3 skipped), `performance.py`/API metrics/embedding/service coverage 100%, scoped ruff and mypy clean. Next: Stage G / 11.6 CI/CD.
36. **Done -> Stage G / 11.6 CI/CD:** added `.github/workflows/ci.yml` (Python 3.12 CPU-torch install, `ruff check src/airag tests`, `mypy airag`, full model-free pytest with `--cov=src.airag --cov-fail-under=85` and coverage artifact; Node 22 frontend `npm ci`/test/build/lint), `.github/workflows/release.yml` (`v*.*.*` tags: validate tag against `pyproject.toml` and extract `CHANGELOG.md` notes via stdlib `src/airag/release.py`, build wheel/sdist, publish `linux/amd64` runtime image to GHCR, create/update GitHub Release with assets), `CHANGELOG.md` and `tests/unit/test_release.py`/`tests/unit/test_ci_config.py`; also removed duplicated PDF test methods and cleaned whole-tree ruff/mypy debt so CI runs the real gates; 63 new Python tests (2193 total, 3 skipped), `release.py` 100% coverage, whole-tree ruff/mypy clean. Next: Stage G / 11.7 documentation.
37. **Done -> Stage G / 11.7 documentation:** added `docs/INGESTION.md` (loaders, chunkers, embeddings, vector storage, config/CLI reference, checkpoints, DLQ, tuning and troubleshooting), `docs/API.md` (auth, rate limits, error envelope, all routes and schemas), `docs/RUNBOOK.md` (daily checks, incident playbooks, DLQ replay, key rotation, backup/restore drill, rollback, disaster recovery), `docs/DEVELOPMENT_LOG.md` (step ledger and baselines), an MIT `LICENSE`, refreshed `docs/DEPLOYMENT.md` and ADRs 004-013, and `tests/unit/test_docs_contracts.py` (static contracts for files, links, routes, CLI options, config fields, ADR index and README/roadmap status); 30 new tests (2223 total, 3 skipped), full suite green. Next: Phase 12 post-readiness hardening.

> **Sequencing rule:** Stage F advanced RAG only after the Stage B evaluation harness exists; Stage G production readiness alongside D/E and before any real deployment.


## Appendix A: Step Decision Log

Chronological record of the resolved design decisions for each implemented step.

#### Step 2.3.1 decisions (resolved)

1. `Chunk` lives in `chunking/base.py` — the only output file named by 2.3.1; `models.py` stays the extracted-document model.
2. `Chunker.chunk(document: ExtractedDocument) -> list[Chunk]` so source/page/hash/timestamps propagate.
3. `ChunkConfig` = frozen/slotted `chunk_size`, `overlap`, `length_unit` (`char`|`token`); invalid values raise `ChunkError`.
4. `Chunk` = frozen/slotted `text`, `metadata`, `chunk_index`, `start_char`, `end_char`; no new dependencies.
5. `Chunker` is a `@runtime_checkable` `typing.Protocol`, not an ABC.

#### Step 2.3.2 decisions (resolved)

1. Both length units implemented now: character windows and token windows via tiktoken (`cl100k_base`).
2. `tiktoken>=0.14.0` declared in `pyproject.toml`; the existing `tiktoken==0.14.0` pin in `requirements.txt` retained (comment updated).
3. Page boundaries respected: each `ExtractedDocument.pages` entry is chunked independently, with a 1-based `page` metadata key and offsets into the full document text.
4. Chunk metadata carries inherited `source`/`format` plus `hash`, `ingested_at`, `chunk_index`, `page`, `start_char`, `end_char`.
5. Token offsets reconstructed from `decode_tokens_bytes`, so `text[start_char:end_char]` always matches the chunk text. Tokenizer is injectable for deterministic tests.

#### Step 2.3.3 decisions (resolved)

1. **Deviation from plan wording:** the plan says "spaCy / NLTK boundaries", but neither library is installed or declared and both require model downloads. The default splitter is a dependency-free regex that handles `.`, `!`, `?`, ellipses and CJK/Arabic end punctuation, with abbreviation and initial merging.
2. An NLTK/spaCy-style `Callable[[str], list[str]]` can be injected via `sentence_splitter`; sentence strings are mapped back to offsets in the source text.
3. `chunk_size`/`overlap` count characters by default, or tokens with `length_unit="token"` (tiktoken, injectable). Overlap re-includes trailing whole sentences, never cutting one in half.
4. Page boundaries, offsets and metadata use the shared helpers added to `chunking/base.py`, so fixed and sentence chunkers produce identical metadata shapes.

#### Step 2.3.4 decisions (resolved)

1. Since 2.4.1's `EmbeddingService` is not implemented, the embedder is injectable; the default lazily loads `SentenceTransformer("all-MiniLM-L6-v2")` on first use (may download weights if not cached). Tests inject deterministic embeddings, so no model download occurs.
2. Boundary policy: cosine similarity between adjacent sentence embeddings below `threshold` (default `0.75`) starts a new chunk; `chunk_size` is a hard cap and can force an earlier boundary.
3. `ChunkConfig.overlap` is deliberately ignored here — re-including tail sentences would blur the semantic boundary just detected.
4. Sentence spans and page/metadata helpers are shared with the sentence chunker; all three strategies emit the identical `Chunk` shape.

#### Step 2.4.1 decisions (resolved)

1. `EmbeddingService` owns the lazy `SentenceTransformer` loading; `SemanticChunker` was left unchanged. Its `embedder` parameter accepts the service directly via `EmbeddingService.__call__`, so no duplicate model loading or code churn.
2. Batching deduplicates texts per call (`batch_size` default 32). Caching is an LRU keyed by exact text (`cache_size` default 1024, `0` disables), with `clear_cache()` for lifecycle control.
3. Retry: `max_retries` retries after the first failure (default 3), exponential backoff `retry_backoff * 2**attempt` (base 0.5s), with an injectable sleep function. Validation errors are not retried.
4. All failures use `EmbeddingError`; vector count, numeric validity and consistent dimension are enforced.

#### Step 2.4.2 decisions (resolved)

1. Collection `airag_chunks` by default; ChromaDB client/collection are injectable. Default uses `EphemeralClient()` unless `persist_directory` is given, then `PersistentClient(path=...)` — no server required.
2. Upsert ID is `<document hash>:<chunk_index>` (document hash comes from chunk metadata, auto-computed by `models.py` otherwise). A `chunk_hash` (SHA-256 of chunk text) is stored in metadata: unchanged chunks are skipped, changed text is updated. This covers 2.4.4's idempotency primitive.
3. Batch writes with per-batch existence lookup; metadata is sanitized for ChromaDB (drop `None`, JSON-stringify nested values), keeping all chunk fields as payload (no filter schema yet).
4. All store failures use `IngestionError`; `WriteResult` reports `written`/`updated`/`skipped` and the affected IDs.

#### Step 2.4.3 decisions (resolved)

1. `pipeline.py` hosts the narrow `EmbeddingPipeline`; step 2.5.1's broader `IngestionPipeline` will be added alongside it and call it, avoiding a name collision.
2. Chunks are grouped by stable document ID (`VectorStoreWriter.document_id`), embedded once per document via `EmbeddingService.embed`, then stored via `VectorStoreWriter.write` — no duplicated batching/caching.
3. `PipelineResult` reports `processed/written/updated/skipped`, `document_ids` and every assigned `chunk_id`; domain errors propagate unchanged.

#### Step 2.5.1 decisions (resolved)

1. `IngestionPipeline` lives in `pipeline.py` beside `EmbeddingPipeline` and owns chunking; it composes `DocumentIngestionService`, a `Chunker`, `EmbeddingPipeline` and `VectorStoreWriter` via constructor injection (no hidden global defaults except an optional service).
2. Directory walking stays in `service.py` as a delegate: file paths route to `ingest_files([path])`, directories to `ingest_directory(path)`.
3. Per-file failure isolation records an error in `FileResult` and continues; a real dead letter queue remains 2.6.4, progress/resume remains 2.5.4.
4. `PipelineRunResult` aggregates files/succeeded/failed/chunks/written/updated/skipped; domain errors from stages are captured per file rather than aborting the run.

#### Step 2.5.2 decisions (resolved)

1. `ingest` was added to the existing `ingestion/cli.py` (not a new `src/airag/cli/ingest.py`) to preserve all existing subcommands; documented deviation from the plan's output path.
2. `IngestionConfig` in `ingestion/config.py` validates chunker/size/overlap/length unit, embedding batch/cache, vector collection/persistence and generic `loader_options`. YAML and JSON are supported, with a ruamel-shim fallback; sample at `config/ingestion.yaml`.
3. CLI flags (`--config`, `--chunker`, `--chunk-size`, `--overlap`, `--no-recursive`) override file values. Exit code is 0 only when at least one file succeeded or was resumed and none failed.
4. `loader_options` are forwarded from the service to `get_loader(path, **options)`; config building is lazy so no model weights load at parse time.

#### Step 2.5.4 decisions (resolved)

1. Checkpoints are a separate JSON file (opt-in via CLI `--checkpoint`), keyed by document `content_hash` so renames do not invalidate them; writes are atomic via a temp file and `replace`.
2. `NullProgress` is the default (keeps JSON output clean); `TqdmProgress` is opt-in via `--progress` and writes to stderr. Both use `start`/`advance`/`finish`, with `finish` in a `finally` block.
3. Resume skips documents already marked complete at the file level; unchanged chunks are still skipped by `chunk_hash` in the vector store, so both layers compose.
4. `PipelineRunResult.resumed` and `FileResult.resumed` report skips; CLI exit code counts resumed as success when no file failed.

#### Step 2.6.1 decisions (resolved)

1. `UnsupportedFormatError` stays under `LoadError` — the factory raises it and `DocumentIngestionService` catches it as a load failure; changing that would break existing behaviour.
2. Added `VectorStoreError` and `PipelineError` as siblings under `IngestionError`; vector-store and service raises now use them instead of the generic base.
3. Factory registration errors remain `TypeError`/`ValueError` (programming errors). Chunkers keep raising `ChunkError` for tokenization/embedding failures inside their stage; standalone `EmbeddingService` keeps `EmbeddingError`.
4. HTTP status mapping is deferred to Phase 8, where endpoint semantics can be decided; no speculative status codes were added.

#### Step 2.6.2 decisions (resolved)

1. Used `python-json-logger` (already declared) instead of a custom stdlib formatter; all modules keep `logging.getLogger(__name__)`.
2. Correlation IDs live in a `ContextVar`, generated once per CLI invocation and attached by a handler filter; they are not added to `LoadResult`/`FileResult` output.
3. `--log-level` is a global CLI argument; `Settings.log_level` stays in `src/airag/config.py` for now. The duplicate-settings question remains tracked but is not blocking this step.
4. Logs go to stderr only; sensitive `extra` fields are masked. A live `directory` smoke produced JSON records with a shared correlation ID and clean human-readable stdout.

#### Step 2.6.3 decisions (resolved)

1. Used a dependency-free in-process `MetricsRegistry` rather than `prometheus-client` (no new dependency).
2. Counters: files processed/succeeded/failed/skipped and chunks created/written/updated/skipped; histograms: load/chunk/embed/store latency in seconds.
3. Each pipeline owns a registry; `EmbeddingPipeline` and `IngestionPipeline` share one instance, so CLI runs start clean. `snapshot()` returns a stable JSON shape for the future FastAPI endpoint.
4. No global metrics endpoint yet; the FastAPI stage will expose the registry held by the app.

#### Step 2.6.4 decisions (resolved)

1. DLQ is opt-in via `dlq_path` in config or `--dlq FILE`, so ordinary test runs never create a file; the sample `config/ingestion.yaml` enables `.airag_dlq.jsonl`.
2. Each JSONL record stores source, error message, derived error type, UTC timestamp, content hash and chunk count. Identical failures are deduplicated by source/type/hash/message.
3. `pending_sources()` gives an operator review list; `retry_dlq()` re-ingests those sources and clears successful ones. Failed retries stay queued without duplicates (retry isolation).
4. HTTP-level DLQ endpoints and API-boundary logging/metrics configuration remain deferred to the FastAPI stage.

#### Step 6.1 decisions (resolved)

1. Created `src/airag/retrieval/base.py` as the canonical home; future Chroma/preprocessing/evaluation modules live in the same package.
2. `RetrievalResult` is frozen and carries chunk ID, text, score, source, format, page, section and the full metadata dict; `from_chunk()` deep-copies metadata and tolerates missing/invalid page values.
3. `Retriever` is a `runtime_checkable` Protocol with `retrieve(query, top_k, *, score_threshold, where)`; no results returns an empty list, never an exception.
4. Shared `validate_top_k()` / `validate_score_threshold()` helpers give later implementations consistent input validation. No new dependency.

#### Step 6.2 decisions (resolved)

1. `ChromaRetriever` accepts an injected embedder plus an optional collection/client; without them it lazily creates a persistent or ephemeral Chroma client. `from_config()` reads `collection_name` / `persist_directory` from `IngestionConfig`.
2. Chroma's column-wise `query()` response is mapped into `RetrievalResult` via `from_chunk()`; `where` filters are passed straight to Chroma.
3. Scores are `1 - distance` (cosine similarity when the collection uses cosine distance). With L2 distance the score can be negative, so `score_threshold` means minimum similarity, not a normalized 0–1 value.
4. Embedding failures raise `EmbeddingError`; collection failures raise `VectorStoreError`; invalid arguments raise `ValidationError`. Collection/persist settings come from `IngestionConfig`; retrieval defaults were added in 6.5.

#### Step 6.3 decisions (resolved)

1. `QueryPreprocessor` is an injectable object consumed by `ChromaRetriever`, not a rewrite of the `Retriever` protocol. The default normalizer collapses whitespace and is used when none is supplied.
2. Lowercase and term expansion are opt-in; expansion uses word-boundary regexes, longest term first, so it is deterministic and model-free.
3. Token limiting is opt-in via `max_tokens`; when set, it uses an injected tokenizer or lazily loads `tiktoken`'s `cl100k_base`. Short/default queries never load tiktoken.
4. `ChromaRetriever` embeds the preprocessed query; raw query text is not stored in `RetrievalResult` (provenance comes from document metadata). 6.5 wires `max_query_tokens` / `expansion_map` through `create_preprocessor()`.

#### Step 6.4 decisions (resolved)

1. Fixtures are JSONL (`tests/fixtures/queries.jsonl`) with `query`, `relevant_ids` and optional recorded `candidates`; `EvalCase`/`load_cases()` validate every record.
2. Metrics are recall@k, precision@k and MRR; duplicates in a ranking are counted once so they cannot inflate recall/precision. nDCG is deferred.
3. A deterministic `FixtureRetriever` replays recorded rankings, so the CLI and unit tests need no model download or populated ChromaDB. `evaluate()` accepts any `Retriever`, including the real `ChromaRetriever`.
4. The CLI prints a human or JSON report; `--baseline` compares MRR and exits 1 on a configurable regression. Tests assert exact metrics; no suite-wide quality gate.

#### Step 6.5 decisions (resolved)

1. `IngestionConfig` remains the single pipeline configuration shape; retrieval fields were added there instead of a second settings dataclass. `Settings` (environment/`.env`) is the outer default layer and `IngestionConfig.from_settings()` is the only bridge; precedence is env defaults → YAML/JSON config → CLI flags. This resolves the duplicate-settings issue without removing the existing env contract.
2. Added `retrieval_top_k`, `score_threshold`, `max_query_tokens` and `expansion_map`. Collection reuse needs no override: `create_retriever()` reads the existing `collection_name` / `persist_directory` fields used by ingestion.
3. `src/airag/retrieval/factory.py` exposes `create_retriever(config, ...)` and `create_preprocessor(config)`. The factory injects an `EmbeddingService` lazily unless an embedder/collection/client is supplied, so tests and the future API need no model download.
4. `ChromaRetriever` now stores config defaults (`default_top_k`, `default_score_threshold`); `retrieve()` uses them when arguments are omitted and still accepts per-call overrides. `from_config()` reads the same fields.
5. The evaluation CLI accepts `--config`; its default `k` comes from that config (or application settings), and `--k` always wins. Query token limits intentionally stay on `create_retriever()` because the fixture retriever replays exact query keys and does not embed.

#### Step 7.1 decisions (resolved)

1. `OllamaConfig` owns client validation (model, URL, sampling, timeout, retries, mode, `keep_alive`). `Settings` remains the outer environment layer and `OllamaConfig.from_settings()` is the only bridge, so precedence is env/`.env` defaults → YAML/JSON config → explicit arguments. A file may use a nested `generation:` section or flat `ollama_*` keys; unknown nested keys fail loudly.
2. `OllamaClient` wraps `ollama.AsyncClient.chat` behind an injectable callable and sleep function, so tests and later API integration run with no Ollama process, network access or model download. The real HTTP client is created lazily on first use.
3. Requests are retried with bounded exponential backoff (`retry_backoff` doubled, capped by `max_retry_backoff`). Only connection errors, timeouts and HTTP 5xx/408/429 are retried; 4xx and unusable payloads fail immediately. Streaming retries only until the first chunk, so partial answers are never replayed.
4. The client exposes `generate`, `chat`, `chat_stream` and `complete` (mode dispatch), returning `GenerationResult` or incremental `StreamChunk` objects. Token counts, model, stop reason and latency are recorded for the future API layer.
5. Failures map onto `GenerationError` and children (`LLMConnectionError`, `LLMTimeoutError`, `LLMResponseError`) under `IngestionError`; unsupported modes raise `UnsupportedModeError`. `read_config_file()` was extracted so ingestion and generation share the same YAML/JSON reader and error messages.

#### Step 7.2 decisions (resolved)

1. `generation/prompts.py` centralizes the grounding system prompt, user/context template and refusal string in `PromptTemplates`. The system instruction forbids outside knowledge, names the exact refusal, and requires citations; `Settings.system_prompt` now carries the same default so the environment bridge cannot silently fall back to a non-citing prompt.
2. Templates are validated eagerly: the user template must contain named `{context}` and `{question}` placeholders exactly as a set, unknown/missing/positional/malformed placeholders raise `ValidationError`, and empty system/user/refusal templates are rejected.
3. Rendering uses `str.format` only on the template. Retrieved context and questions are inserted afterwards and never re-parsed, so braces and prompt-injection text such as “ignore previous instructions” stay literal.
4. Citations use one canonical shape: `[source, page]`, or `[source]` when the page is unknown. `Citation`, `format_citation()` and `parse_citations()` validate sources/pages and give later answer validation and the API a single parser; sources containing commas are supported.
5. `render_user()` rejects empty context so a caller cannot accidentally prompt the model with no grounding. The refusal constant is ready for the 7.4 gate; prompt rendering stays independent of context assembly (7.3) and the client (7.1).

#### Step 7.3 decisions (resolved)

1. `generation/context.py` adds `ContextAssembler.assemble(results)` returning an immutable `AssembledContext`. It consumes ranked `RetrievalResult` objects and knows nothing about prompts or the LLM client; `PromptTemplates.render_user(question, assembled.text)` is the only hand-off point.
2. Deduplication uses both the stable chunk ID and normalized text (whitespace-collapsed, casefolded), keeping the highest-ranked occurrence. Rank order is otherwise preserved, so the model sees the retriever's ranking rather than config order.
3. Each entry is rendered as its canonical citation line, a newline, then the chunk text. The assembler reuses the 7.2 `Citation` type, so headers match prompt instructions and `parse_citations()` exactly: `[source, page]` when paginated, `[source]` otherwise. A missing source becomes `unknown`, brackets are replaced with parentheses and whitespace/newlines are collapsed so a citation can never break the format; invalid page values are omitted.
4. The hard token budget defaults to `Settings.max_context_tokens` (`4000`) through `ContextAssembler.from_settings()`, completing the env/`.env` → YAML/JSON → explicit-argument bridge used by the rest of the project. The tokenizer is injectable and `tiktoken`'s `cl100k_base` is loaded lazily, so empty input and unit tests never download or load an encoder.
5. Assembly is greedy in rank order: entries are added while they fit, and the first entry that overflows is truncated to the remaining budget (using `encode`/`decode`) rather than silently dropping the best-ranked chunk; lower-ranked results after that point are counted as dropped. `token_count`, `duplicate_count`, `dropped_count`, `truncated` and `to_dict()` give the 7.4 gate, 7.5 generation service and Stage D API the statistics they need without re-parsing the block.

#### Step 7.4 decisions (resolved)

1. `generation/grounding.py` adds a pure `GroundingGate.evaluate(results, *, context=None)` that returns an immutable `GroundingDecision`. It has no client dependency, so the “zero LLM calls on refusal” requirement is structural rather than a convention. `GroundingReason` names every outcome: `grounded`, `no_results`, `below_threshold`, `empty_context`.
2. The gate refuses on an empty result list or `best_score < threshold` using `max(result.score)` across the ranked results. A score exactly equal to the threshold is grounded; `threshold=None` disables score gating for callers that only want context checks. The default threshold is `0.7`, reusing `Settings.similarity_threshold` through `GroundingGate.from_settings()` so there is no second, divergent knob.
3. The optional `context` argument accepts the 7.3 `AssembledContext`. When supplied, `context.is_empty` also refuses even if raw results exist, covering whitespace-only chunks and budget-dropped entries; reason precedence is `no_results` → `below_threshold` → `empty_context` → `grounded` so the most fundamental cause is reported.
4. Refusals always carry `DEFAULT_REFUSAL_MESSAGE` (overridable via settings `refusal_message` or an explicit argument) and the decision's `to_dict()` exposes `allowed`, `reason`, `refusal`, `best_score`, `result_count` and `threshold` for the future API. The 7.5 service calls `decision.refused` first and returns `decision.refusal` without building a prompt.
5. Threshold, scores, refusal and result counts are validated eagerly (`ValidationError`), including NaN/inf rejection and the invariant that `allowed` is true exactly when `reason` is `grounded`. `evaluate_grounding()` is a thin convenience wrapper; unit tests inject a fake LLM and assert it is never called on refusal.

#### Step 7.5 decisions (resolved)

1. `generation/service.py` adds `GenerationService` as a thin orchestration layer over existing components: `retrieve (6.x) → assemble (7.3) → gate (7.4) → prompt (7.2) → client (7.1)`. It owns no provider/model resources and accepts injected components for tests and the Stage D API.
2. `answer()` returns a frozen `GenerationAnswer` containing `question`, `text`, parsed `citations`, the `GroundingDecision`, assembled `context`, retrieval `results`, and the raw `GenerationResult` (or `None` on refusal). `to_dict()` exposes the full provenance for the future `/query` endpoint.
3. The grounding gate runs before any prompt rendering or LLM call. On refusal (`no_results` / `below_threshold` / `empty_context`) the service returns `decision.refusal` immediately with zero client calls; citations are parsed from the refusal text (normally empty).
4. `answer_stream()` applies the same gate-first rule: refusals yield exactly one done `StreamChunk` carrying the refusal text and `model=None`, with no prompt/client work. Grounded requests stream `StreamChunk` objects from `OllamaClient.chat_stream()` after building role messages.
5. Provider failures are not remapped in the service; typed `GenerationError`/`LLM*Error` exceptions from the client propagate unchanged (Stage A hierarchy). Retrieval arguments (`top_k`, `score_threshold`, `where`) and LLM `options` are passed through; when `top_k` is omitted the service does not override the retriever's configured default.

#### Step 8.1 decisions (resolved)

1. `api/main.py` exposes `create_app(settings: Settings | None = None, ...) -> FastAPI` and validates runtime settings at app creation (`app_name`/`host`/`port`/paths/`ollama_base_url`), failing fast with `ValidationError` (Stage A exception family) rather than starting with an unusable config.
2. The app stores the resolved `Settings` on `app.state.settings` and registers a lightweight HTTP correlation-id middleware that honors `X-Correlation-ID` or generates one via the existing ingestion logging contextvars; the id is returned on responses and included in mapped error payloads.
3. `api/errors.py` centralizes domain-to-HTTP mapping for `IngestionError` subclasses (422 validation/unsupported format, 400 load/unsupported mode, 503 generation/vector/embedding/timeout/connection, 502 LLM response, 500 pipeline/chunk/generic) and normalizes FastAPI `RequestValidationError` into the same `{error:{type,message,status_code,...}}` envelope.
4. `api/routers/health.py` provides `GET /healthz` (liveness) and `GET /readyz` (cheap config/readiness checks; no model download/network probe). Readiness reports per-check details and returns 503 when not ready.
5. Integration tests use `fastapi.testclient.TestClient` (no model downloads, no real Chroma/Ollama network calls) and cover app wiring, settings validation, health/readiness behavior, correlation IDs, OpenAPI exposure, and error-envelope mapping.

#### Step 8.2 decisions (resolved)

1. `POST /documents` accepts one multipart `file`, validates its extension against `Settings.allowed_extensions` (422 `UnsupportedFormatError`), and streams it to `Settings.upload_dir` in 1 MiB chunks while enforcing `Settings.max_file_size_mb`. Oversized, empty or failed uploads are removed, so no partial file remains.
2. Filenames are reduced to their basename with both separators normalized (`../../evil.txt` and `..\..\evil.txt` -> `evil.txt`), control characters are rejected, and the on-disk name is `<uuid4-hex>_<stem capped with suffix at 200 chars>`, so concurrent uploads of the same name never collide or escape `upload_dir`.
3. Accepted uploads create a thread-safe in-memory `JobStore` record (`api/jobs.py`) and enqueue `IngestionPipeline.ingest(path)` as a Starlette background task; the endpoint returns `202` with `job_id`, `status=queued`, filename, size and timestamps (`JobResponse`). The pipeline is resolved before the file is written, so a configuration failure cannot leave an orphaned upload.
4. The app factory accepts optional `ingestion_pipeline` and `job_store` injections stored on `app.state`; without them the real pipeline is built lazily on first upload (`api/deps.py`) and a fresh `JobStore` is used. Tests inject a fake pipeline, so no embedding model, ChromaDB collection or Ollama call is touched.
5. Background failures never escape after the response: exceptions and per-file pipeline failures mark the job `failed` with the error message and a compact result summary (`files/succeeded/failed/chunks/written/updated/skipped/resumed`); successful runs mark it `succeeded`. Stored uploads are kept on failure for retry/review. Jobs are process-local, and the store is bounded by evicting the oldest terminal jobs.
6. `create_app` now also validates `allowed_extensions` (non-empty strings) and `max_file_size_mb` (positive integer), and the 8.1 request-validation handler was made JSON-safe when FastAPI puts exception objects in `details[].ctx` (found by an empty-filename upload test).

#### Step 8.3 decisions (resolved)

1. `GET /documents` lists the upload/job records (newest first) with optional `status` and `limit` (1-1000) filters, and `GET /jobs/{job_id}` returns one record. Unknown IDs raise `ResourceNotFoundError` -> 404; invalid filters raise `ValidationError` or request validation -> 422, all in the existing `{error:{type,message,status_code,correlation_id}}` envelope. `api/exceptions.py` adds `APIError`/`ResourceNotFoundError`/`ConflictError` under `IngestionError`, and `api/errors.py` owns the 404/409 mapping.
2. `GET /documents/dlq` exposes the shared JSONL dead letter queue when `DLQ_PATH` is configured (`configured: false` with empty lists otherwise), returning entries plus pending sources. `Settings.dlq_path` is the new environment bridge, and the lazily built ingestion pipeline now receives a `DeadLetterQueue` so API ingestion failures are recorded there too.
3. `DELETE /documents/{job_id}` treats the job ID as the document handle for this stage. It returns 404 for unknown IDs and 409 `ConflictError` while a job is queued/running, so a background task can never re-create vectors after cleanup.
4. Vector-store cleanup decision: **implemented, not deferred**. `VectorStoreWriter.delete_by_source()` looks up chunk IDs by the `source` metadata (the stored upload path) and deletes them by ID, returning the count. `DELETE` removes vectors first, then the stored file (refusing paths outside `upload_dir`), then matching DLQ entries, then the job record; a vector failure returns 503 and leaves job/file retryable. The response is `{job_id, deleted, file_removed, vectors_deleted, dlq_entries_removed}`.
5. `create_app(..., vector_store=None)` accepts the same injection pattern as the pipeline/job store; the real `VectorStoreWriter` is built lazily from settings on first delete (`api/deps.py`). Tests use a fake vector store, so no ChromaDB collection is opened and no model is loaded.

#### Step 8.4 decisions (resolved)

1. `POST /query` accepts `question` plus optional retrieval/LLM overrides (`top_k` >= 1, `score_threshold`, `where` metadata filter, `options` sampling overrides) and returns the grounded `answer`, parsed `citations`, the gate `reason`/`best_score`, compact `results` (chunk_id/source/page/score) and the provider `model`. The question is stripped; blank questions are rejected as request validation errors (422).
2. `QueryResponse` is a projection of `GenerationAnswer`, not raw LLM output: refusals are a normal `200` with `refused: true`, the gate `reason` (`no_results`/`below_threshold`/`empty_context`), empty citations/results and `model: null`, preserving the 7.5 zero-LLM-call behavior.
3. `api/deps.py` adds `build_generation_service()` (`IngestionConfig` -> `create_retriever()`, `OllamaConfig` -> `create_ollama_client()`, `GenerationService.from_settings()`) and `get_generation_service()` caches it on `app.state`. Construction is offline: no embedding model, Chroma client or Ollama HTTP client is created until first use.
4. `create_app(..., generation_service=None)` follows the 8.2/8.3 injection pattern: an injected service must expose async `answer()`, so tests run with a fake and never touch models, ChromaDB or Ollama. Domain errors keep the 8.1 mapping: `LLMConnectionError`/`LLMTimeoutError`/`GenerationError` -> 503, `LLMResponseError` -> 502, `ValidationError` -> 422.
5. `tests/integration/test_api_query.py` covers grounded payload mapping, override forwarding, question stripping, refusals, request validation (missing/blank question, bad `top_k`, bad `where`) and error envelopes; `tests/unit/test_api_deps.py` covers the lazy builder/cache. Full suite at the time: 1188 passing, 1 skipped; ruff clean; mypy clean on `airag/api` (12 files).

#### Step 8.5 decisions (resolved)

1. `_STATUS_BY_TYPE` in `api/errors.py` is the single ordered source of truth and now includes an explicit `APIError -> 500` fallback. The first `isinstance()` match wins, so specific subclasses sit above their parents: `UnsupportedFormatError` 422 before `LoadError` 400, `LLMResponseError` 502 before `GenerationError` 503, and `ResourceNotFoundError` 404 / `ConflictError` 409 before `APIError` 500.
2. Framework `HTTPException`s (unknown route 404, method not allowed 405, ...) are normalized into the same `{error: {type, message, status_code, correlation_id}}` envelope instead of FastAPI's bare `{detail: ...}`, and their original headers are preserved (e.g. `Allow` on 405).
3. Unexpected non-domain exceptions return a generic 500 envelope (`type` name, `"Internal server error"`, never the exception message) while the traceback is logged. It is registered via `app.add_exception_handler(Exception, ...)`.
4. Correlation IDs stay in the `X-Correlation-ID` response header on every path (middleware for normal responses; handler header merge for error responses) and inside the error envelope whenever one is known.
5. Tests: an exhaustive hierarchy-to-status matrix (every exception class), explicit precedence assertions, and 404/405/500 envelope integration tests alongside the existing 400/422/502/503 domain mappings. Full suite at the time: 1208 passing, 1 skipped; ruff clean; mypy clean on `airag/api` (12 files).

#### Step 8.6 decisions (resolved)

1. New `tests/integration/test_api_asgi.py` drives the app through an explicit `httpx.ASGITransport` + `AsyncClient` (async tests via pytest's asyncio auto mode) instead of `TestClient`, exercising the same contract from the async deployment path. The lifespan is not run by `ASGITransport`; it only emits startup/shutdown logs, so nothing is lost.
2. OpenAPI contract tests assert every Stage D route/method is documented (`/healthz`, `/readyz`, `/documents` GET/POST, `/documents/dlq`, `/documents/{job_id}` DELETE, `/jobs/{job_id}`, `/query`), that `POST /query` references `QueryRequest`/`QueryResponse` with the documented fields, and that `/docs` serves the Swagger UI pointing at `/openapi.json`.
3. End-to-end Stage D flow over ASGI: upload -> background ingestion succeeds -> `GET /jobs/{id}` -> grounded `POST /query` (citation/score payload, override forwarding) -> `DELETE /documents/{id}` (vector cleanup + file removal) -> empty listing; plus refusal, unsupported-upload (422 before any storage) and blank-question (422, service untouched) paths.
4. Fakes stay at the boundary (pipeline, vector store, generation service), so no embedding model, ChromaDB collection or Ollama call is touched. The 404 envelope is also verified through the transport with a correlation ID.
5. Full suite: 1216 passing, 1 skipped; ruff clean; mypy clean on `airag/api` (12 files). Stage D (Phase 8) is complete.

---

#### Step 9.1 decisions (resolved)

1. `frontend/` is a Vite 8 + React 19 + TypeScript 7 app (official `react-ts` template), linted with oxlint and tested with Vitest 5 + jsdom + Testing Library. No routing or state library yet - 9.1 is a scaffold, not a screen.
2. `src/api/types.ts` mirrors the Stage D Pydantic schemas (health/readiness, jobs, DLQ, delete, query request/response, error envelope); `src/api/client.ts` exposes `ApiClient`, `ApiError` and a default `apiClient` singleton with one method per endpoint.
3. The API base URL comes from `VITE_API_BASE_URL` (`.env.example`, typed in `vite-env.d.ts`) with `http://127.0.0.1:8000` as fallback; an explicit constructor value wins and trailing slashes are trimmed. `fetch` is injectable, so client tests need no network or backend.
4. Non-2xx responses raise `ApiError` parsed from the shared error envelope (type/message/status/correlation ID/details), falling back to the HTTP status and the `x-correlation-id` header for non-JSON bodies.
5. The app shell renders the configured base URL and a health-check button. Gates: `npm test` (17 tests: 14 client + 3 app), `npm run build` (`tsc -b` + vite build) and `npm run lint` (oxlint) all pass.

#### Step 9.2 decisions (resolved)

1. `hooks/useIngestionJobs.ts` owns the dashboard state: initial load, manual refresh, upload, delete, and polling. Polling refreshes `GET /documents` every `pollIntervalMs` (default 1500 ms) while any job is `queued`/`running` and stops automatically at a terminal state; each update reschedules the timer and unmount cleanup clears it.
2. Upload progress is byte-level and uses `XMLHttpRequest` only when an `onProgress` callback is supplied (fetch cannot report upload progress); otherwise the existing fetch path is unchanged. The progress bar shows a 0-100 percentage and disappears when the upload finishes.
3. `components/UploadForm.tsx` keeps the selected file local, disables submission while uploading and resets the input after submit; `components/DocumentList.tsx` renders one row per job (filename, status badge, error, formatted size/UTC timestamp) and offers delete only for terminal jobs.
4. The app shell now composes the hook and the two components (replacing the 9.1 health-check demo); errors are shown in an alert with a dismiss action. `lib/format.ts` provides deterministic `formatBytes`/`formatTimestamp`.
5. Tests stay model-free and network-free: the client's XHR path is tested with a fake `XMLHttpRequest`, the hook with a fake `ApiClient` (including polling start/stop), and the components/app with Testing Library. Gates: 48 vitest tests pass, `npm run build` and `npm run lint` (oxlint) are clean.

#### Step 9.3 decisions (resolved)

1. `hooks/useChat.ts` owns the grounded-Q&A state (`response`, `loading`, `error`) and exposes `ask`/`reset`/`clearError`. Blank questions are ignored, a second ask is ignored while one is in flight, the previous answer is cleared when a new ask starts, and unmount guards prevent stray state updates.
2. `components/ChatPanel.tsx` renders the question form, loading status, error alert, refusal state (answer + gate reason), grounded answer (answer, best score, model) and a Sources list. Every parsed citation is a toggle button; selecting one opens an `aside` source preview, and selecting it again (or Close) dismisses it. The form is disabled while asking and trims input before calling `onAsk`.
3. Citation previews match `QueryResponse.results` by `source`/`page` and show the exact passage text plus chunk ID and score. When the model returns no citations, a collapsible "Retrieved passages" list opens the same preview from retrieval results, so source text remains reachable. Missing matches or passage text degrade to explicit empty-state copy.
4. The Stage D `/query` contract gained an additive `text` field on `RetrievalScoreResponse` (default `""`), and the router maps `RetrievalResult.text` into it so citations open the actual cited source text rather than metadata alone. This is backward-compatible with pre-9.3 payloads; `types.ts` mirrors `text?: string | null` defensively, and the integration payload/round-trip expectations were updated.
5. Tests remain model-free and network-free: 18 new vitest tests cover the hook (ask/trim/error/concurrency/reset) and ChatPanel (form, loading, answer, citations/preview, refusal, passage fallback, error dismissal, selection reset), with the app-shell mocks updated. Gates: 66 vitest tests pass, `npm run build` and `npm run lint` (oxlint) are clean; Python 1216 passed, 1 skipped; scoped ruff and mypy clean.

#### Step 9.4 decisions (resolved)

1. `lib/chatHistory.ts` owns browser persistence under the versioned key `airag.chat.history.v1`. Stored JSON is treated as untrusted: each entry and response is normalized field by field, malformed records and duplicate IDs are dropped, page numbers must be positive integers, and the list is capped at 20 entries (newest first). Missing, disabled, private-mode or quota-limited storage degrades to an in-memory session instead of failing the UI.
2. `hooks/useChat.ts` owns both the live Q&A state and the persisted history. Successful answers are prepended with an injectable ID/clock, every history change is written to storage, and `restore` replays a stored response without another API call. `removeHistory` clears the displayed answer only when the active entry is removed; `clearHistory` empties both the list and the current answer. Failed requests never enter history, and the in-flight/unmount guards from 9.3 remain.
3. `components/ConversationHistory.tsx` is presentational and rendered beside the chat panel: newest-first entries show question, Grounded/Refused state and a formatted UTC timestamp, the active entry uses `aria-pressed`, and remove/clear controls have explicit accessible names. An empty-history message is shown when there is nothing stored.
4. Persistence is browser-local and additive: no backend or `/query` contract change was needed, history survives reloads (not tab sessions via `sessionStorage`), and `storage: null` disables persistence for tests or constrained environments. Tests inject an in-memory `Storage`, deterministic IDs and a fixed clock, so no real browser state or network is touched.
5. Tests remain model-free and network-free: 27 new vitest tests cover the storage/normalization layer (11), the expanded chat hook (9) and the history panel (6), plus an app-shell integration test. Gates: 93 vitest tests pass, `npm run build` and `npm run lint` (oxlint) are clean; Python 1216 passed, 1 skipped; scoped ruff and mypy clean.

#### Step 9.5 decisions (resolved)

1. Error and empty states are now distinct. `DocumentList` separates initial loading (`role="status"`), load failure (actionable "Use Refresh" copy) and a genuinely empty list; `ChatPanel` shows its prompt only when idle with no response or error; the history panel explains that answers will appear there. `UploadForm` validates the API's extension allowlist client-side (case-insensitive, mirroring the existing `accept` attribute) and blocks unsupported files before any request, using `role="alert"`, `aria-invalid` and `aria-describedby`.
2. Accessibility basics were added across the shell: a skip link to `#main-content`, named forms/landmarks, a captioned table, uniquely named Delete/Clear/Close actions, help-text associations, `aria-busy` on the upload form/document list/chat panel, native `progress`/`status` semantics and polite live regions for document counts and completed answers. Visible `:focus-visible` styles and responsive table scrolling were added; dark-mode status colors were adjusted for contrast.
3. Source previews are keyboard-friendly: opening focuses the `aside` (`tabIndex={-1}`), and Escape or the explicitly named Close button dismisses it and returns focus to the originating citation/result button. The active preview is derived from the current response object, so replacing or restoring an answer closes it without an effect or stale selection.
4. No new dependencies or backend changes: all work is presentational/state polish in existing components and CSS. Tests stay model-free and network-free and assert roles, accessible names/descriptions, busy states, focus movement, live text and validation behavior rather than markup details.
5. 8 new vitest tests (2 upload, 2 document list, 2 chat, 2 app shell) bring the frontend to 101 passing tests in 11 files; `npm run build` and `npm run lint` (oxlint) are clean. Python is unchanged at 1216 passed, 1 skipped; scoped ruff and mypy clean.

#### Step 10.1 decisions (resolved)

1. Hybrid retrieval is **opt-in** (`retrieval_strategy: dense` remains the default). Dense cosine scores feed `GroundingGate.similarity_threshold` (default 0.7), while fused scores are query-relative; switching the default would silently change refusal behavior without calibration. Step 10.5 kept the default unchanged and recorded a +0.167 MRR Stage B gain; real-corpus threshold calibration is still required before switching.
2. The sparse side is `BM25Retriever` over an in-memory corpus, with `ChromaBM25Retriever` loading the corpus from the same Chroma collection on every query (`collection.get(where=..., include=["documents", "metadatas"])`). This avoids a second persisted index and keeps newly ingested/deleted documents visible immediately. `retrieval/filters.py` mirrors Chroma's metadata operators (`$eq/$ne/$in/$nin/$gt/$gte/$lt/$lte/$exists`, `$and/$or`) for in-memory filtering; malformed filters raise `ValidationError` and missing keys never match comparisons.
3. Fusion normalizes each side by its best score in that query (non-positive scores clamp to 0), turns weights into shares (defaults 0.7 dense / 0.3 sparse) and pulls `top_k * candidate_multiplier` (default 3) candidates per side. A result found by one side contributes zero for the missing side; duplicate IDs keep dense provenance and deep-copied metadata. BM25 documents with score 0 (no shared query terms) are not matches, so they cannot fill the candidate pool.
4. Configuration is wired through `Settings` → `IngestionConfig` → `create_retriever()` (with `strategy` and `sparse_retriever` injection points for tests). Validation rejects unknown strategies, negative/non-finite weights, both weights zero and non-positive/non-integer multipliers. The sample YAML and `.env.example` document the new fields; `pyproject.toml` now declares `rank-bm25` (it was already pinned in `requirements.txt`).
5. Tests are deterministic and model-free: 44 metadata-filter tests, 61 BM25/Chroma-BM25 tests, 45 hybrid/fusion tests and 13 config/factory tests (163 new; 1379 total, 1 skipped). The Stage B check replays recorded dense candidates against a small in-memory BM25 corpus and improves MRR from 0.833 to 1.0, verifying the fusion wiring; real-corpus quality is measured with the documented benchmark CLI. Retrieval and ingestion-config modules are at 100% coverage; scoped ruff and mypy are clean.

#### Step 10.2 decisions (resolved)

1. Reranking is **opt-in** (`enable_reranking: false` by default). Cross-encoder outputs are sigmoid relevance probabilities, not dense cosine similarities, so enabling it changes the score scale that `score_threshold` and `GroundingGate.similarity_threshold` compare against. Step 10.5 kept the default unchanged and recorded a +0.167 MRR Stage B gain; real-corpus threshold calibration is still required before switching. Reranking composes with either dense or hybrid retrieval.
2. The default model is `cross-encoder/ms-marco-MiniLM-L-6-v2`: a 6-layer MiniLM trained for MS MARCO passage ranking, small enough for CPU inference. `sentence-transformers`/`torch` are already project dependencies, so no new package is required. The model loads lazily on the first rerank call (keeping tests and the default configuration model-free) and single-label logits are passed through `torch.nn.Sigmoid` so scores stay in `[0, 1]`.
3. `RerankingRetriever` wraps any `Retriever`: it requests `top_k * reranker_candidate_multiplier` (default 3) candidates, forwards `where` filters, reranks them, applies an optional threshold to rerank scores and truncates to `top_k`. `CrossEncoderReranker` accepts an injected `scorer` callable for deterministic tests; invalid inputs and malformed scorer output raise `ValidationError`. Reranked results keep the original score in `metadata["retrieval_score"]` and deep-copy metadata so callers cannot mutate shared state.
4. Configuration follows the established bridge `Settings` → `IngestionConfig` → `create_retriever()`, with `reranker` and `enable_reranking` injection points for tests. Validation rejects non-boolean flags, empty model names and non-positive/non-integer multipliers or batch sizes. The sample YAML and `.env.example` document the new fields.
5. Tests are deterministic and model-free: 82 reranking tests, 8 factory tests and 9 config-validation cases (99 new; 1478 total, 1 skipped). The Stage B check replays fixture-recorded dense candidates and a fake relevance scorer, improving MRR from 0.833 to 1.0; this verifies wiring, while real cross-encoder quality is measured with the documented benchmark CLI. Retrieval and ingestion-config modules are at 100% coverage (954 statements); scoped ruff and mypy are clean on 12 files.

#### Step 10.3 decisions (resolved)

1. Multi-query is **opt-in** (`enable_multi_query: false` by default). An empty `query_rewrites` map makes the rewriter return the original query, so enabling the flag without rules is a no-op. Step 10.5 kept the default unchanged and recorded a +0.167 MRR Stage B gain with configured rewrites; real-corpus gains still require corpus-specific rules and the benchmark CLI.
2. `RuleBasedQueryRewriter` applies configured phrase alternatives independently to the original query, case-insensitively and with word boundaries. This is deterministic, local and model-free; an injected `QueryRewriter` can later generate rewrites with an LLM without changing the retriever wrapper.
3. `QueryRewriteCache` is a bounded LRU (`OrderedDict`, default 256 entries; `0` disables storage) keyed by whitespace-normalized query plus `max_variants`. `CachedQueryRewriter` wraps the default rewriter, returns copies so callers cannot mutate entries, validates rewriter output and exposes hit/miss/eviction counters. Injected rewriters are used as-is, so callers control caching.
4. `MultiQueryRetriever` retrieves `top_k * candidate_multiplier` (default 2) candidates per variant, forwards metadata filters, deduplicates chunk IDs and fuses by **maximum** original score. Max-score fusion preserves the base retriever's scale (dense cosine, hybrid fused or reranker probability), so thresholds remain meaningful; ties use best rank then first appearance, and `metadata["multi_query_hits"]` records how many variants found the chunk. The factory composes base retrieval → multi-query → reranking.
5. Tests are deterministic and model-free: 126 rewriting/cache/fusion tests, 10 factory tests and 17 config-validation cases (153 new; 1631 total, 1 skipped). The Stage B check scripts a distractor-first original ranking and a relevant-first expanded ranking, improving MRR from 0.833 to 1.0; this verifies fusion wiring, while real rewrite quality is measured with the documented benchmark CLI. Retrieval and ingestion-config modules are at 100% coverage (1184 statements); scoped ruff and mypy are clean on 13 files.

#### Step 10.4 decisions (resolved)

1. **Only child chunks are emitted.** `ParentChildChunker` implements the existing `Chunker` protocol unchanged, so ingestion, embedding, idempotent vector writes and the API need no parent-specific path. Parent text and span are copied into every child's metadata (`parent_id`, `parent_index`, `parent_text`, `parent_start_char`, `parent_end_char`) plus `child_index` and `chunk_level`; this duplicates parent text in storage but keeps retrieval and generation untouched. Parent IDs are deterministic (`<content_hash>:parent:<index>`), so re-ingestion remains idempotent.
2. Both levels are sentence-aware and reuse `SentenceAwareChunker`. Parent chunks are non-overlapping; `overlap` applies to children inside each parent. Parent boundaries never cross pages, parent size must exceed child size, and a single sentence longer than either limit is kept intact (matching the sentence chunker). Parent and child offsets are absolute document offsets, so `text[start_char:end_char]` still holds and citations remain accurate.
3. `ParentExpandingRetriever` wraps any retriever and fetches `top_k * parent_candidate_multiplier` (default 2) child candidates, deduplicates by `parent_id` keeping the best-scoring child, replaces the result text with `parent_text` and records `parent_expanded`, `child_chunk_id` and `child_score`. Scores stay child-level, so ordering, `score_threshold` and grounding thresholds keep their existing meaning. Results without parent metadata pass through unchanged.
4. Configuration follows the established bridge `Settings` → `IngestionConfig` → `create_components()`/`create_retriever()`, with `parent_chunk_size` (default 2000), `parent_candidate_multiplier` (default 2) and validation, plus the CLI `--chunker parent_child` choice and sample YAML/`.env.example` entries. The factory composes parent expansion after reranking, so cross-encoders score the child passages that were actually retrieved; parent-child mode stays opt-in and 10.5 records its neutral ranking result and context-quality rationale.
5. Tests are deterministic and model-free (injected splitter/tokenizer/retriever, ephemeral fakes): 24 chunker tests and 36 retrieval-wrapper tests, plus config/factory cases (80 new; 1711 total, 1 skipped). The parent-child chunker, parent expansion, retrieval and config modules are at 100% coverage; scoped ruff and mypy are clean on 14 files.

#### Step 10.5 decisions (resolved)

1. The report is produced by an injectable comparison API rather than hard-coded fixture numbers: `compare_retrievers` evaluates any named retrievers on shared cases, keeps the baseline first and reports per-metric deltas plus an MRR verdict; `compare_configs` builds production retrievers through `create_retriever()` for live runs. Inputs are validated up front (k, cases, names, baseline) so bad benchmarks fail before building models or opening ChromaDB.
2. The committed result is deterministic and model-free (`TestStageBAblation`): MRR is 0.833 for the dense baseline, 1.000 for hybrid/reranking/multi-query (+0.167) and 0.833 for parent-child (neutral). Recall@3 is 1.000 throughout; precision@3 is 0.556 for baseline/reranking/multi-query/parent-child and 0.500 for hybrid because fusion fills top-k while the fixture records only two candidates for two queries. MRR is therefore the primary comparison metric.
3. Defaults are unchanged: hybrid and reranking still need threshold recalibration because their score scales differ from dense cosine; multi-query needs corpus-specific `query_rewrites`; parent-child requires re-ingestion and improves answer context, not ranking. This satisfies Stage F acceptance (measured gain or disabled with rationale).
4. The live CLI (`python -m src.airag.retrieval.benchmark`) accepts one config per strategy, emits text/JSON/Markdown and uses the same `load_config`/`create_retriever` bridge as the API. Each strategy overlay is layered over the baseline config (which is itself layered over `Settings`), so collection/persist settings are shared. `config/benchmark/*.yaml` are minimal overlays; the real-corpus run is documented but was not executed in the model-free validation environment.
5. Tests are deterministic: 61 benchmark tests (comparison/validation/rendering/CLI/Stage B ablation) plus 5 sample-config checks (66 new; 1777 total, 1 skipped); `retrieval/benchmark.py` is at 100% coverage, and scoped ruff and mypy are clean.

#### Step 11.1 decisions (resolved)

1. The image uses three named stages: `builder` installs the pinned runtime dependencies into `/opt/venv`, `test` extends it with `requirements-dev.txt` and runs the full model-free pytest suite, and `runtime` starts from a fresh `python:${PYTHON_VERSION}-slim` so compilers (`build-essential`) and test tooling never reach the deployable image. The default build target is `runtime`; `docker build --target test` runs the containerized test gate.
2. The base is pinned to **Python 3.12** (`ARG PYTHON_VERSION=3.12`) even though development runs 3.15: the pinned ML stack has stable manylinux wheels for 3.12, while Python 3.15 still lacks an `onnxruntime` wheel (ADR-003). `torch` is installed first from the PyTorch CPU index (version kept in sync with `requirements.txt`), then the rest of the pinned requirements are installed; only `libgomp1` is kept in the runtime stage.
3. The runtime creates UID/GID 10001 (`airag`), owns `/app`, `/data/chroma`, `/data/uploads`, `/data/dlq` and the HuggingFace cache, runs `USER airag`, exposes port 8000 and uses a stdlib `urllib` healthcheck against `/healthz` (no curl dependency). Uvicorn runs with one worker because the ingestion job registry is process-local; this is documented rather than hidden.
4. `docker-compose.yml` runs `airag` plus `ollama`. Compose fixes container paths and the internal `http://ollama:11434` URL, reads any other setting from an optional `.env` (`required: false`), and gives `environment` precedence over the file. Chroma, uploads, DLQ, HuggingFace cache and Ollama models are named volumes. Both host ports bind to `127.0.0.1` because the API still has no authentication/CORS/rate limiting; the app waits for a healthy Ollama and both services carry healthchecks and `no-new-privileges`.
5. Tests are static and deterministic: 27 checks parse the Dockerfile stages, Compose YAML, `.dockerignore`, `.env.example`, `requirements-dev.txt`, README and deployment guide via the shared `read_config_file()` YAML loader (the environment's PyYAML shim has no `safe_load`). They run on the host and in the image's `test` stage. A live `docker build`/`docker compose up` was **not** executed in this environment because no Docker daemon is installed; the Compose file and image syntax still need a local smoke test before release.

#### Step 11.4 decisions (resolved)

1. **Retries stay typed and bounded.** `EmbeddingService` gains `max_retry_backoff` (default 8 s) so exponential delays cannot grow without limit; `max_retries`/`retry_backoff`/`max_retry_backoff` are exposed as `EMBEDDING_MAX_RETRIES`/`EMBEDDING_RETRY_BACKOFF`/`EMBEDDING_MAX_RETRY_BACKOFF`, validated in `Settings` and `IngestionConfig`, and passed by both `create_components()` and `create_retriever()`. The existing `OllamaClient` policy is unchanged, and tests inject the sleep function so no wall-clock waiting occurs.
2. **Replay is queue-driven, never caller-path-driven.** `retry_dlq(sources=None)` replays all pending sources or a validated subset; each requested source must still be pending, duplicates are collapsed and unknown/malformed selections raise `ValidationError`. Successful sources are removed from the JSONL queue, failures remain for a later attempt. `POST /documents/dlq/retry` inherits API-key auth and rate limiting, returns aggregate and per-file results plus remaining pending sources, and returns 409 when `DLQ_PATH` is unset instead of silently doing nothing.
3. **Backups are portable zips, not Chroma-internal copies.** The bundle records a versioned `manifest.json` with each source's kind, relative and archive paths, byte size and SHA-256. `create_backup()` streams files into a sibling temporary archive and atomically replaces the destination, rejecting missing/symlink sources, duplicate names, unsafe paths and a destination inside a backed-up directory. This keeps the format dependency-free and usable while the API is stopped, without coupling to ChromaDB's SQLite schema.
4. **Restore verifies before it mutates.** `inspect_backup()` checks the manifest, zip membership, duplicates, directory/symlink entries and declared sizes; `verify_backup()` re-hashes every file. `restore_backup()` requires every source to have an explicit target (no silent partial restores), preflights target kinds/symlinks/parents and overwrite policy, stages and re-verifies all files, then commits each target. Directory targets are replaced by sibling rename with rollback if the install fails; file targets use `os.replace`. Existing targets require `--force`.
5. **Tests are deterministic and model-free.** 90 new Python tests (2055 total, 3 skipped) cover retry caps, targeted/deduplicated replay/API contracts, config wiring, manifest validation, corrupted/duplicate/symlink archives, path traversal, overwrite protection, rollback and CLI text/JSON modes; `tests/integration/test_restore_drill.py` deletes and rebuilds a live-style Chroma directory, checkpoint and DLQ. The reliability package is at 100% coverage (552 statements); live backup/restore inside Docker was not executed because no Docker daemon is available.

#### Step 11.6 decisions (resolved)

1. **CI mirrors the container's supported toolchain.** The backend job runs on Python 3.12 (the Dockerfile base and the pinned ML stack with stable wheels), installs the CPU-only PyTorch wheel first from `https://download.pytorch.org/whl/cpu` with the version kept in sync with `requirements.txt`/`Dockerfile`, and runs the full model-free suite rather than split phases. The frontend job runs on Node 22 with `npm ci` against the committed lockfile. `PYTHONPATH=src` is set at workflow level.
2. **Quality gates are whole-tree and enforceable.** Because CI runs `ruff check src/airag tests` and `mypy airag` from `src/`, the pre-existing 20 ruff findings (duplicated PDF test methods, trailing newlines, import order, one `B904`) and one mypy finding in `generation/client.py` were fixed; 12 duplicate PDF test definitions were removed (pytest only collected the final definitions, so the test count is unchanged). The test step enforces `--cov=src.airag --cov-fail-under=85` on the complete suite (unit + integration) and uploads `coverage.xml` even on failure. Workflows use read-only top-level permissions, concurrency cancellation and pinned action majors (`checkout@v4`, `setup-python@v5`, `setup-node@v4`, artifact actions `@v4`, Docker actions `@v3/v5/v6`).
3. **Releases are tag-driven and validated before publishing.** `.github/workflows/release.yml` triggers on `v*.*.*` tags (or manual dispatch of an existing tag). The stdlib-only `src/airag/release.py` runs directly with `python src/airag/release.py` (before installing dependencies), requires the tag to equal `v` + `[project].version` from `pyproject.toml`, and extracts the non-empty `## [version]` section from the Keep-a-Changelog `CHANGELOG.md` (`0.1.0`, dated 2026-12-17) into `release-notes.md`. Release tags carry no user-controlled shell interpolation: the tag is passed through the `RELEASE_TAG` environment variable.
4. **Publishing is scoped and rerunnable.** A `build` job installs the pinned `build==1.6.1` tool and produces the wheel/sdist; `publish-image` logs in with the job-scoped `GITHUB_TOKEN`, tags the runtime Docker target for `ghcr.io/<owner>/airag` with semver/SHA metadata and pushes `linux/amd64`; `release` uses `gh release create --verify-tag`, or `gh release edit` + `gh release upload --clobber` on reruns, attaching `dist/*` and the generated notes. No repository secrets beyond the automatic token are required. The only CI coverage gap is a live GitHub-hosted run: workflows are validated by static YAML/command tests and the same gates pass locally.
5. **Tests are deterministic and model-free.** 31 release-metadata tests cover pyproject parsing, prerelease versions, tag mismatch, changelog section boundaries/empty sections, file/CLI errors and real repository metadata; 32 CI-contract tests parse both workflows, assert gates, action pins, permissions, safe env interpolation, release validation/build/image/release steps and documentation/CHANGELOG consistency. The new suites add 63 tests (2193 total, 3 skipped); `release.py` is at 100% coverage and whole-tree ruff/mypy are clean.

#### Step 11.7 decisions (resolved)

1. **The documentation set is linked and layered, not duplicated.** `README.md` remains the status/quick start, `ROADMAP.md` owns step IDs and decision history, `DEPLOYMENT.md` owns container operations, and the new `INGESTION.md`/`API.md`/`RUNBOOK.md`/`DEVELOPMENT_LOG.md` cover their own concerns. Cross-links point to the owning page instead of repeating long procedures; the ADR index records durable rationale.
2. **The runbook is written for an on-call reader.** It starts with a service map and quick reference, then daily checks, health semantics, log/correlation guidance, metrics interpretation, incident playbooks (startup, 401/429, 502/503, ingestion/DLQ, latency, disk/corruption, data loss), backup/restore drills, key rotation, release/rollback and disaster recovery. Every command uses the real CLI/API/Compose syntax and is cross-checked by static tests where possible.
3. **ADRs were refreshed instead of rewritten.** ADR-001-003 keep their original dates and content; ADR-004-013 record the implemented Phase 10/11 decisions (chunking, grounded Ollama generation, hybrid retrieval, reranking/multi-query, containers, API security, reliability, performance/metrics, CI/CD and documentation). A deferred-decision table keeps Qdrant migration, JWT/users, Prometheus/Grafana, TLS/CORS, E2E and scheduled backups visible without pretending they are done.
4. **Documentation drift is tested.** `tests/unit/test_docs_contracts.py` parses the real `create_parser()` and `IngestionConfig` fields, reads router decorators and the ADR index, resolves local Markdown links and checks README/roadmap status. The tests are model-free, need no network or Docker daemon, and fail when a route, option, field or required section disappears.
5. **Scope stayed documentation-focused.** No runtime behavior changed except adding `LICENSE`; the only code-adjacent change is the static contract test module. The MIT license matches the existing `pyproject.toml` metadata and the Docker image label. Live Docker/GitHub runs remain release smoke tests, as recorded in the limitations.

## Appendix B: Phase Completion Summaries

### Phase 0 Completion Summary

| Deliverable | Status |
|-------------|--------|
| Git repository with remote | ✅ |
| Python 3.15 virtual environment | ✅ |
| pyproject.toml (build config, deps, tooling) | ✅ |
| requirements.txt (pinned actual versions) | ✅ |
| .gitignore (comprehensive) | ✅ |
| .env.example (all config options) | ✅ |
| src/airag/ package scaffold | ✅ |
| config.py (Pydantic Settings) | ✅ |
| __init__.py (exports settings) | ✅ |
| core/ directory (empty scaffold; decide remove or use) | ⚠️ |
| tests/ directory (ready for test suite) | ✅ |
| All 70+ dependencies installed & verified | ✅ |
| README.md updated with actual status | ✅ |

---

### Phase 1 Completion Summary

| Deliverable | Status |
|-------------|--------|
| Session 1.1: Tokens & Tokenizers | ✅ |
| Session 1.2: Embeddings & Vector Space | ✅ |
| Session 1.3: Semantic vs Keyword Search | ✅ |
| Session 1.4: Vector Databases & ANN | ✅ |
| Session 1.5: Complete RAG Pipeline | ✅ |
| All demo scripts (`demo/session_1_*.py`) | ✅ |
| Guides (`demo/SESSION_1_*_GUIDE.md`) | ✅ |

---

### Phase 2 Deliverables Summary

Status snapshot only — see **Phase 2 – Detailed Implementation Plan (authoritative)** in the main body for step IDs, output files and coverage targets. Stages B–F are complete; Stage G / 11.1 (container baseline), 11.2 (configuration/secrets), 11.3 (security), 11.4 (reliability), 11.5 (performance), 11.6 (CI/CD) and 11.7 (documentation/runbooks) are complete. Phase 12 post-readiness hardening is next.

| Deliverable | Status |
|-------------|--------|
| 2.1.1: DocumentLoader abstract base class | ✅ |
| 2.1.2: PDFLoader (PyMuPDF) | ✅ |
| 2.1.3: DocxLoader / MarkdownLoader / TextLoader | ✅ |
| 2.1.4: LoaderFactory (extension → loader) | ✅ |
| 2.2.1: ExtractedDocument / LoadResult models | ✅ |
| 2.2.2: PDF metadata extraction | ✅ |
| 2.2.3: DOCX metadata extraction | ✅ |
| 2.2.4: Markdown metadata extraction | ✅ |
| 2.2.5: Text metadata extraction | ✅ |
| 2.3.1: Chunking contract (`Chunker` / `ChunkConfig` / `Chunk`) | ✅ |
| 2.3.2: FixedSizeChunker (char/token, page-preserving) | ✅ |
| 2.3.3: SentenceAwareChunker (boundaries, abbreviations, overlap) | ✅ |
| 2.3.4: SemanticChunker (embedding-similarity boundaries) | ✅ |
| 2.4.1: EmbeddingService (batch/cache/retry) | ✅ |
| 2.4.2: VectorStoreWriter (batched idempotent upserts) | ✅ |
| 2.4.4: Idempotent skip-if-unchanged | ✅ |
| 2.4.3: EmbeddingPipeline (chunk → embed → IDs) | ✅ |
| 2.5.1-style: recursive directory ingestion service + deduplication | ✅ |
| 2.5.1: full `IngestionPipeline` orchestrator | ✅ |
| 2.5.2-style: ingestion CLI (`extensions`, `directory`, `files`, `ingest`) | ✅ |
| 2.5.2: YAML/JSON config + `config/ingestion.yaml` | ✅ |
| 2.5.4: progress / resume checkpoint | ✅ |
| 2.6.1: finalized exception hierarchy | ✅ |
| 2.6.2: structured JSON logging | ✅ |
| 2.6.3: in-process metrics registry | ✅ |
| 2.6.4: JSONL dead letter queue | ✅ |
| 6.1: retrieval protocol and result contract | ✅ |
| 6.2: Chroma retriever | ✅ |
| 6.3: query preprocessing | ✅ |
| 6.4: retrieval evaluation harness | ✅ |
| 6.5: retrieval config wiring + `create_retriever()` factory | ✅ |
| 7.1: async retrying Ollama client + config/env wiring + `create_ollama_client()` | ✅ |
| 7.2: grounded prompt/citation templates + injection-safe rendering | ✅ |
| 7.3: deduplicated, token-budgeted context assembler | ✅ |
| 7.4: zero-LLM-call grounding gate (no results / low score / empty context) | ✅ |
| 7.5: grounded generation service (streaming/non-streaming) | ✅ |
| 8.1: FastAPI app factory, health/readiness, error envelopes | ✅ |
| 8.2: document upload + background ingestion jobs | ✅ |
| 8.3: document/job/DLQ listing + delete with vector cleanup | ✅ |
| 8.4: grounded `POST /query` endpoint over `GenerationService` | ✅ |
| 8.5: finalized error-status mapping + correlation headers | ✅ |
| 8.6: ASGI transport integration tests + OpenAPI/Swagger verification | ✅ |
| 10.1: BM25 + dense hybrid retrieval with weighted fusion and metadata filters | ✅ |
| 10.2: cross-encoder reranking behind an opt-in flag with lazy model loading | ✅ |
| 10.3: cached rule-based query rewriting and max-score multi-query fusion behind an opt-in flag | ✅ |
| 10.4: parent-child chunking with parent metadata and automatic parent expansion behind an opt-in flag | ✅ |
| 10.5: baseline vs. hybrid/reranking/multi-query/parent-child A/B report and config-driven benchmark CLI | ✅ |
| 11.4: configurable embedding retries, DLQ replay endpoint, checksummed backup/restore CLI and restore drill | ✅ |
| 11.5: embedding batch/cache verification, async query offload, `/metrics` endpoint, performance helpers and `docs/PERFORMANCE.md` | ✅ |
| 11.6: CI workflow gates, tag-driven releases, release metadata helper, wheel/sdist + GHCR image publishing and `CHANGELOG.md` | ✅ |
| 11.7: ingestion/API guides, operations runbook, development log, refreshed ADRs, MIT `LICENSE` and docs-contract tests | ✅ |
| Unit tests (2223 passing, 3 skipped; 99% ingestion and 100% API incl. auth/rate limit/upload validation/metrics, reliability, performance, release, vector store, retrieval, generation, prompts, context, grounding, service & config coverage, plus 30 docs contracts) | ✅ |

> Note: the written plan contains no step "2.5.5". The service and CLI were
> implemented against the closest real plan items (2.5.1 / 2.5.2) and are
> documented here under those names.
---

## Appendix C: Known Issues, Risks and Technical Debt


- ✅ Whole-tree `ruff check src/airag tests` and `mypy airag` (from `src/`) are clean as of 11.7; previously duplicated PDF test methods were removed and the remaining format/exception/typing debt was fixed so CI enforces the full gates.
- ⚠️ `section` metadata is undefined for non-markdown formats — DoD item deliberately unchecked.
- ✅ Settings layering is resolved for pipelines and generation: env `Settings` → `IngestionConfig.from_settings()` / `OllamaConfig.from_settings()` / `PromptTemplates.from_settings()` / `ContextAssembler.from_settings()` → YAML/JSON config → explicit arguments/CLI flags. Keep future API settings on the same bridge rather than reading env directly.
- ⚠️ The default `SentenceTransformer` embedder loads model weights lazily and may download them on first real use; no offline strategy is defined yet.
- ⚠️ Section 2.3.3 deviates from the plan by using a regex splitter instead of spaCy/NLTK (documented in decisions).
- 🚫 Missing: a separate E2E suite (planned for Phase 12). `LICENSE`, the 11.7 documentation set, `.github/` CI and `CHANGELOG.md` now exist.
- ⚠️ Documentation contracts are static: they validate routes, CLI options, config fields, links, ADRs and status, but the commands themselves still need a live Docker/GitHub run at release time. See `tests/unit/test_docs_contracts.py` and `docs/RUNBOOK.md`.
- ⚠️ CI workflows are statically tested and their commands pass locally, but a GitHub-hosted CI/release run was not executed in this environment. The release workflow publishes only `linux/amd64` images and needs a `vX.Y.Z` tag matching `pyproject.toml` plus a `CHANGELOG.md` section.
- ⚠️ `src/airag/core/` is empty; `pyproject.toml.bak` and `demo/output/**` generated databases should be reviewed for removal/gitignore.
- 📋 Open decisions needing clarification: retrieval/generation library choices, frontend stack confirmation, whether a JWT/user-session model is needed beyond the 11.3 API key, deployment target, and whether to keep the learning-journey phase numbering or renumber around the implementation plan.
- ⚠️ The 8.2 job registry (`api/jobs.py`) is process-local: upload/job status is lost on restart and is not shared across workers. The container intentionally runs a single uvicorn worker until it is persisted or backed by an external store.
- ⚠️ The 11.1 container baseline is statically validated but has not been built or started here (no Docker daemon in the validation environment). Run `docker build --target test .`, `docker compose config` and `docker compose up -d` before release; Docker Compose 2.24+ is required for optional `env_file` support.
- ⚠️ The image pins Python 3.12 while development runs 3.15 (ML wheel compatibility, ADR-003). Keep `requirements.txt`, `requirements-dev.txt` and the Dockerfile's `TORCH_VERSION` in sync when upgrading the stack.
- ⚠️ Uploads that fail ingestion are intentionally kept on disk for retry/review; there is no cleanup/retention policy yet. Uploads that fail 11.3 content validation are removed immediately.
- ⚠️ Backups are manual and require a quiet data directory: stop the API (or at least ingestion/queries) before archiving ChromaDB. The restore CLI verifies checksums and supports rollback of directory swaps, but there is no scheduler, encryption, retention policy or offsite replication. Live Docker backup/restore has not been executed in this environment (no Docker daemon).
- ⚠️ Embedding retry state is in-process and is not persisted across crashes; retries cover transient encoder failures only, not corrupt input or configuration errors. Ollama retries remain connection/timeout/5xx/408/429-scoped in `OllamaClient`.
- ⚠️ DLQ replay is synchronous and processes pending sources in first-seen order; a large queue can make the HTTP request long-running. Failed retries stay queued, and `DELETE /documents/{id}` remains the only path-based cleanup action.
- ⚠️ Authentication is a single static `API_KEY` (no user accounts, JWT sessions or overlapping keys during rotation), and the fixed-window limiter is process-local and keyed by peer IP. Public or multi-worker deployments still need TLS, a CORS policy, a shared limiter and a trusted reverse proxy.
- ⚠️ Upload content validation checks PDF/DOCX signatures and plain-text binary heuristics; it is not malware scanning and does not validate the internal structure of every PDF.
- ⚠️ DELETE cleanup is source-path based: vectors are matched by chunk metadata `source`. Duplicate uploads of identical content share content-hash chunk IDs, so deleting one duplicate may leave vectors attributed to the other upload's source.
