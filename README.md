# AIRAG - Learning-Driven RAG Application

[![CI](https://github.com/alireza15bagheri/AIRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/alireza15bagheri/AIRAG/actions/workflows/ci.yml)

> **A Retrieval-Augmented Generation application built as a structured learning journey.**
> A portfolio-quality RAG system and a comprehensive educational resource for understanding modern RAG pipelines.

**Status:** Stage D / Phase 8 (FastAPI RAG API) ✅ **Complete** · Stage E / Phase 9 (Frontend) ✅ **Complete** · Stage F / Phase 10 (Advanced RAG, 10.1-10.5) ✅ **Complete** · Stage G / Phase 11 (Production readiness, 11.1-11.7) ✅ **Complete** - 11.1 multi-stage Dockerfile + Compose · 11.2 secrets/config + startup validation · 11.3 upload validation + API-key auth + rate limiting · 11.4 bounded retries + DLQ replay + backup/restore drill · 11.5 performance + metrics endpoint · 11.6 CI/CD + tagged releases · 11.7 ingestion/API guides, runbook, development log, ADRs and MIT `LICENSE`. **Next:** Phase 12 post-readiness hardening (E2E CI suite, Prometheus/Grafana, external job store/shared limiter, TLS/CORS, scheduled encrypted backups).

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [API Endpoints](#api-endpoints)
- [Usage Examples](#usage-examples)
- [Project Structure](#project-structure)
- [Roadmap](#roadmap)
- [Documentation](#documentation)
- [Testing](#testing)
- [CI/CD](#cicd)
- [Known Limitations](#known-limitations)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

AIRAG (AI Retrieval-Augmented Generation) is a personal knowledge base and document question-answering system. It uploads documents (PDF, Markdown, TXT, DOCX), processes them into searchable chunks, and answers natural-language questions using only the information contained in those documents.

Key principle - **grounding**: the LLM never uses parametric knowledge. Answers come exclusively from retrieved context, and the system explicitly refuses when context is insufficient or scores are too low.

---

## Features

| Feature | Status | Description |
|---------|--------|-------------|
| Document ingestion (PDF, MD, TXT, DOCX) | ✅ | Loaders + factory + recursive service + CLI pipeline |
| Text extraction & normalization | ✅ | Metadata preserved, encoding/whitespace normalized, errors wrapped |
| Configurable text chunking | ✅ | Fixed-size, sentence-aware, semantic and parent-child strategies |
| Embeddings & vector store | ✅ | Sentence Transformers + ChromaDB (idempotent upserts, delete by source) with configurable batch size and a thread-safe LRU cache (11.5) |
| Semantic retrieval | ✅ | Top-k/thresholds/filters + evaluation harness (recall, precision, MRR) + strategy A/B benchmark |
| Hybrid retrieval | ✅ | BM25 + dense candidates fused with configurable normalized weights; opt-in via `retrieval_strategy: hybrid` (10.1) |
| Cross-encoder reranking | ✅ | Lazily loaded cross-encoder reranks a deeper candidate pool into sigmoid relevance scores; opt-in via `enable_reranking: true` (10.2) |
| Query rewriting / multi-query | ✅ | Cached rule-based phrase rewriting retrieves multiple query variants and fuses by max score; opt-in via `enable_multi_query: true` (10.3) |
| Parent-child chunking | ✅ | Small child chunks are indexed for retrieval and expanded to larger sentence-aware parent chunks before prompting; opt-in via `chunker: parent_child` (10.4) |
| Grounded generation | ✅ | Ollama client, prompt templates, context assembly, refusal gate, citations |
| FastAPI REST API | ✅ | Upload, jobs, DLQ, documents, delete, query and metrics endpoints; HTTP streaming remains a future enhancement |
| Conversation history | ✅ | Browser-persisted Q&A history with restore/remove/clear (9.4); backend multi-turn dialogue remains planned |
| React frontend | ✅ | Vite + React + TypeScript, typed client, upload progress, job polling, grounded chat with clickable citations and source previews, persisted conversation history and accessible error/empty states (9.1-9.5) |
| Accessibility | ✅ | Skip link, labelled controls, live regions, busy states, upload validation, focus-managed source previews and responsive table layout (9.5) |
| Advanced RAG | ✅ | Hybrid retrieval (10.1), cross-encoder reranking (10.2), multi-query rewriting (10.3), parent-child chunking (10.4) and the Stage B A/B evaluation report (10.5) |
| Production readiness | ✅ | Multi-stage Docker image, Compose stack (API + Ollama + persistent volumes), non-root runtime and healthchecks (11.1); startup-validated config/secrets (11.2); upload validation, API-key auth and rate limiting (11.3); configurable embedding retries with capped backoff, authenticated DLQ replay and a checksummed Chroma/checkpoint/DLQ backup-restore CLI with a restore drill (11.4); verified embedding batch/cache settings, async query offload, authenticated `/metrics` exposed files/chunks/latency histograms, and measured/documented performance targets in `docs/PERFORMANCE.md` (11.5); GitHub Actions CI gates, tag-driven GitHub releases with wheel/sdist artifacts and GHCR image publishing (11.6); ingestion/API guides, operations runbook, development log, refreshed ADRs, MIT `LICENSE` and docs-contract tests (11.7) |
| CI/CD | ✅ | `.github/workflows/ci.yml` runs ruff, mypy and the model-free Python suite with an 85% coverage gate plus frontend tests/build/lint; `.github/workflows/release.yml` validates `vX.Y.Z` tags against `pyproject.toml` and `CHANGELOG.md`, builds distributions, publishes the runtime image to GHCR and creates a GitHub Release (11.6) |

---

## Tech Stack

| Area | Technology |
|------|------------|
| API | FastAPI, Pydantic, Uvicorn |
| Ingestion | PyMuPDF, python-docx, markdown |
| RAG | Sentence Transformers (`all-MiniLM-L6-v2`), ChromaDB, BM25 (`rank-bm25`), Ollama |
| Config | pydantic-settings, python-dotenv |
| Deployment | Docker multi-stage build, Docker Compose, non-root runtime |
| CI/CD | GitHub Actions, GHCR, `python -m build` |
| Tooling | pytest, ruff, mypy |

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Document Ingestion Pipeline"]
        A[Upload Document] --> B[Text Extraction]
        B --> C[Normalization]
        C --> D[Chunking]
        D --> E[Embedding Generation]
        E --> F[(Vector Database)]
    end

    subgraph Query["Query Pipeline"]
        G[User Question] --> H[Query Embedding]
        H --> I[Similarity Search]
        I --> J[Retrieve Top-K Chunks]
        J --> K[Prompt Construction]
        K --> L[LLM Generation]
        L --> M[Answer + Citations]
    end

    F -.-> I
    style Ingestion fill:#e8f5e9,stroke:#2e7d32
    style Query fill:#e3f2fd,stroke:#1565c0
```

- **Ingestion:** `Document → Extract → Normalize → Chunk → Embed → Store`
- **Query:** `Question → Embed → Vector Search → Retrieve Top-K → Build Prompt → Generate Answer`
- **Attribution:** answers carry `[source, page]` citations parsed from the generated text.

---

## Quick Start

### Prerequisites

- Python 3.10+ (tested on 3.15)
- Git
- [Ollama](https://ollama.ai) (only for real LLM answers)
- Docker & Docker Compose v2.24+ (optional; see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md))

### Installation

```bash
git clone https://github.com/alireza15bagheri/AIRAG.git
cd AIRAG

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env            # then edit .env
```

> `.env.example` is complete and tested to load as-is. `.env` is gitignored; invalid values stop startup with a field-specific error, complex values use JSON syntax, and `APP_ENV=production` requires `DEBUG=false` plus an `API_KEY` of at least 16 characters. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#startup-validation) and [secrets and rotation](docs/DEPLOYMENT.md#secrets-and-rotation).
>
> `PYTHONPATH=src` is required when running from the repo root unless the package is installed with `pip install -e .`.

### Run the API

```bash
PYTHONPATH=src python -m uvicorn "src.airag.api.main:app" --host 127.0.0.1 --port 8000 --reload
```

Swagger UI: <http://127.0.0.1:8000/docs> · OpenAPI: <http://127.0.0.1:8000/openapi.json>

When `API_KEY` is set, every route except `/healthz` and `/readyz` requires the
key, including Swagger UI and OpenAPI. Send `X-API-Key: <key>` (or
`Authorization: Bearer <key>`):

```bash
curl -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/documents
```

### Run the Tests

```bash
PYTHONPATH=src python -m pytest
```

### Run the Frontend

```bash
cd frontend
npm install
cp .env.example .env       # set VITE_API_BASE_URL and VITE_API_KEY if the API requires one
npm run dev                # http://localhost:5173
npm test                   # vitest
```

### Run with Docker Compose

The container baseline runs the API and Ollama locally; ports bind to
`127.0.0.1`, and Chroma, uploads, the JSONL DLQ and model caches live in named
volumes.

```bash
cp .env.example .env
# Generate a key and set API_KEY in .env; production Compose requires it:
python -c "import secrets; print(secrets.token_urlsafe(32))"
docker compose up -d --build
docker compose exec ollama ollama pull llama3.2:3b

curl http://127.0.0.1:8000/healthz
curl http://127.0.0.1:8000/readyz
curl -H "X-API-Key: <your-key>" http://127.0.0.1:8000/documents
```

Build the model-free test stage or the runtime image directly:

```bash
docker build --target test -t airag:test .
docker build --target runtime -t airag:runtime .
```

The image pins Python 3.12 for ML wheel availability, runs as UID/GID 10001 and
uses `/healthz` for its container healthcheck. See
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for configuration, volumes, security
notes and troubleshooting. The API enforces an API key (required by Compose)
and a per-process rate limit, but there is no TLS or CORS policy yet, so keep
the Compose ports bound to localhost.

---

## API Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/healthz` | Liveness probe |
| GET | `/readyz` | Readiness probe (config checks only) |
| GET | `/docs` | Swagger UI |
| GET | `/openapi.json` | OpenAPI schema |
| POST | `/documents` | Upload a document (multipart `file`) for background ingestion |
| GET | `/documents` | List uploads/jobs (`status`, `limit` filters) |
| GET | `/documents/dlq` | Dead letter queue contents |
| POST | `/documents/dlq/retry` | Replay pending DLQ sources (409 when the queue is unconfigured) |
| DELETE | `/documents/{job_id}` | Delete a terminal upload + vectors + DLQ entries |
| GET | `/jobs/{job_id}` | One ingestion job status |
| POST | `/query` | Grounded Q&A: answer + citations + cited passages and scores |
| GET | `/metrics` | JSON snapshot of files/chunks counters and latency histograms (p50/p95) |

When `API_KEY` is configured, all endpoints except `/healthz` and `/readyz`
require `X-API-Key` or a Bearer token. Production startup refuses to run
without a key. Failed auth returns 401, content/extension failures 422 and an
exhausted request quota 429, all in the shared error envelope.

---

## Usage Examples

```bash
# Ingest documents (full pipeline: load -> chunk -> embed -> store)
PYTHONPATH=src python -m src.airag.ingestion.cli \
  ingest path/to/docs --config config/ingestion.yaml -o results.json

# Ask a grounded question (API must be running, documents ingested)
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"question": "What is retrieval-augmented generation?", "top_k": 5}'

# Inspect in-process files/chunks counters and latency histograms
curl -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/metrics

# Back up ChromaDB, a checkpoint and the DLQ, then verify every checksum
PYTHONPATH=src python -m src.airag.reliability backup \
  -o backups/airag-backup.zip \
  --chroma-dir my_chroma_db --checkpoint .airag-checkpoint.json --dlq .airag-dlq.jsonl
PYTHONPATH=src python -m src.airag.reliability inspect backups/airag-backup.zip
```

---

## Project Structure

```
airag/
├── .github/workflows/      # ci.yml (CI gates) + release.yml (tagged releases, GHCR) (11.6)
├── config/                 # ingestion.yaml sample (pipeline + retrieval)
├── demo/                   # Phase 1 learning scripts
├── docs/                   # roadmap, ingestion/API guides, runbook, deployment, performance, ADRs, dev log
├── frontend/               # React + TypeScript (Vite) frontend (Stage E)
├── src/airag/
│   ├── api/                # FastAPI app, routers, schemas (Stage D)
│   ├── generation/         # Ollama client, prompts, context, grounding (Stage C)
│   ├── ingestion/          # loaders, fixed/sentence/semantic/parent-child chunking, embeddings, pipeline, CLI
│   ├── performance.py      # Query-latency/ingestion-throughput measurement helpers + targets (11.5)
│   ├── release.py          # Stdlib release tag/CHANGELOG validation CLI (11.6)
│   ├── reliability/        # Checksummed backup/restore bundle + CLI (11.4)
│   ├── retrieval/          # Dense + BM25/hybrid + multi-query + reranking + parent expansion, evaluation + A/B benchmark (Stages B/F)
│   └── config.py           # Pydantic settings
├── tests/                  # unit/ + integration/
├── CHANGELOG.md            # Keep-a-Changelog release history (11.6)
├── Dockerfile              # builder -> test -> runtime (non-root, healthcheck)
├── docker-compose.yml      # API + Ollama + persistent Chroma/uploads/cache volumes
├── .dockerignore
├── requirements.txt
├── requirements-dev.txt    # pinned pytest tooling for the container test stage
├── pyproject.toml
└── README.md
```

---

## Roadmap

| Phase | Focus | Status |
|-------|-------|--------|
| 0 | Project foundation | ✅ Complete |
| 1 | RAG concepts (learning sessions) | ✅ Complete |
| 2 | Document ingestion (2.1-2.6) | ✅ Complete |
| 3 | Text chunking (tracked as 2.3) | ✅ Complete |
| 4 | Embeddings (tracked as 2.4.1) | ✅ Complete |
| 5 | Vector database (2.4.2-2.4.4) | ✅ Complete |
| 6 | Retrieval pipeline (6.1-6.5) | ✅ Complete |
| 7 | LLM integration & generation (7.1-7.5) | ✅ Complete |
| 8 | FastAPI RAG API (8.1-8.6) | ✅ Complete |
| 9 | React frontend (9.1-9.5) | ✅ Complete |
| 10 | Advanced RAG (10.1-10.5) | ✅ Complete |
| 11 | Production readiness (11.1-11.7) | ✅ Complete |
| 12 | Post-readiness hardening (planned) | 📋 Planned |

**Next step:** Phase 12 - post-readiness hardening: a separate E2E suite in CI, Prometheus/Grafana and multi-worker metrics, an external job store/shared rate limiter, TLS/CORS for non-localhost deployments and scheduled/encrypted backups.

The full step-by-step plan, stage execution status and design decisions live in [docs/ROADMAP.md](docs/ROADMAP.md).

---

## Documentation

| Document | Purpose |
|----------|---------|
| [ROADMAP.md](docs/ROADMAP.md) | Detailed phase roadmap, stage status, decision log |
| [INGESTION.md](docs/INGESTION.md) | Loaders, chunking, embeddings, vector storage, configuration, CLI, checkpoints, DLQ and troubleshooting (11.7) |
| [API.md](docs/API.md) | HTTP endpoints, auth/rate limits, error envelope, request/response schemas and operational limits (11.7) |
| [RUNBOOK.md](docs/RUNBOOK.md) | Daily checks, incident playbooks, DLQ replay, key rotation, backup/restore drills, rollback and disaster recovery (11.7) |
| [DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) | Chronological step ledger, test/coverage baselines and release history (11.7) |
| [DEPLOYMENT.md](docs/DEPLOYMENT.md) | Docker image stages, Compose stack, configuration, secrets/rotation, volumes and troubleshooting |
| [PERFORMANCE.md](docs/PERFORMANCE.md) | Performance budgets, embedding batch/cache verification, async API paths, `/metrics` and local baseline (11.5) |
| [CHANGELOG.md](CHANGELOG.md) | Versioned release history consumed by the tag-driven release workflow (11.6) |
| [EVALUATION.md](docs/EVALUATION.md) | Stage B baseline vs. advanced-strategy A/B report |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design, data flows, component diagrams |
| [LEARNING_ROADMAP.md](docs/LEARNING_ROADMAP.md) | Step-by-step learning path with exercises |
| [RAG_CONCEPTS.md](docs/RAG_CONCEPTS.md) | Deep dive into RAG theory and components |
| [DECISIONS.md](docs/DECISIONS.md) | Architectural Decision Records (ADRs) |

---

## Testing

| Level | Scope | Tools |
|-------|-------|-------|
| Unit | Individual functions/classes | `pytest`, `pytest-mock` |
| Integration | Service interactions, API endpoints (TestClient + `httpx.ASGITransport`) | `pytest`, `httpx` |
| E2E | Full pipeline (planned) | `pytest`, fixtures |

Current snapshot: **2223 passing, 3 skipped** on the Python side (unit + API integration, model-free - no Ollama, no model download; reranker/rewriter/parent-child/benchmark tests inject fakes and never load models; security tests use fake clocks and upload fixtures; deployment tests parse the Dockerfile, Compose stack and `.dockerignore` without a Docker daemon; CI tests parse the GitHub Actions workflows, CHANGELOG and docs without a GitHub runner; docs-contract tests parse the real CLI parser, config fields, routes and ADR index without starting a server; config tests load `.env.example` and validate startup failures without touching secrets; backup tests use temporary directories and corrupted archives without opening ChromaDB; performance tests inject scripted clocks/fakes and embedding concurrency tests use barriers; the two live-symlink cases skip when the OS does not grant symlink creation) and **105 passing** in `frontend/` (vitest: typed client, upload progress and API-key headers, ingestion/chat hooks, conversation-history storage and panel, accessible dashboard/chat components and app shell). Retrieval modules (BM25, hybrid fusion, metadata filters, cross-encoder reranking, multi-query rewriting/cache, parent expansion, evaluation, strategy benchmark, config wiring), the parent-child chunker, the API auth/rate-limit/upload-validation and metrics modules, `performance.py`, `release.py` and the reliability backup/restore package are at 100% coverage.

```bash
# Full suite
PYTHONPATH=src python -m pytest

# Ingestion coverage
PYTHONPATH=src python -m pytest tests/unit -q --cov=src.airag.ingestion --cov-report=term-missing

# API coverage
PYTHONPATH=src python -m pytest tests/integration -q --cov=src.airag.api --cov-report=term-missing

# Lint and type-check (the same gates CI runs)
python -m ruff check src/airag tests
cd src && python -m mypy airag

# Full suite with the CI coverage gate
PYTHONPATH=src python -m pytest -q --cov=src.airag --cov-report=term-missing --cov-fail-under=85

# Frontend checks
cd frontend && npm ci && npm test && npm run build && npm run lint
```

The Stage B A/B report (baseline vs. hybrid, reranking, multi-query and parent-child)
is documented in [docs/EVALUATION.md](docs/EVALUATION.md); repeat it with
`PYTHONPATH=src python -m src.airag.retrieval.benchmark --help`.

---

## CI/CD

- **Continuous integration (`.github/workflows/ci.yml`)** runs on pushes to
  `master`, pull requests and manual dispatch with read-only permissions and
  concurrency cancellation. It has two jobs on Ubuntu:
  - **Backend (Python 3.12):** installs pinned dependencies with the CPU-only
    PyTorch index and runs `ruff check src/airag tests`, `mypy airag` from
    `src/`, and the full model-free suite with
    `pytest --cov=src.airag --cov-report=term-missing --cov-report=xml --cov-fail-under=85`.
    The coverage XML is uploaded as an artifact even when the job fails.
  - **Frontend (Node 22):** runs `npm ci`, `npm test`, `npm run build` and
    `npm run lint` in `frontend/`.
- **Tagged releases (`.github/workflows/release.yml`)** trigger on `v*.*.*`
  tags or a manual dispatch of an existing tag. Release metadata is validated
  by the stdlib-only `src/airag/release.py` CLI: the tag must equal
  `v` + `pyproject.toml` `[project].version`, and `CHANGELOG.md` must contain a
  non-empty `## [version]` section, which becomes the GitHub Release notes.
  The workflow builds the wheel and source distribution with `python -m build`,
  publishes the runtime image to `ghcr.io/<owner>/airag` (semver + SHA tags),
  and creates or updates the GitHub Release with the distributions attached.
- **Local release check:** validate a tag before pushing it:
  ```bash
  PYTHONPATH=src python src/airag/release.py --tag v0.1.0 \
    --pyproject pyproject.toml --changelog CHANGELOG.md \
    --notes-file release-notes.md
  ```

The workflows are covered by static, model-free tests in
`tests/unit/test_ci_config.py`; the release metadata helper is tested directly
in `tests/unit/test_release.py`.

---

## Known Limitations

- The ingestion job registry is process-local: job state is lost on restart and not shared across workers.
- Failed uploads are kept on disk for review; there is no retention/cleanup policy yet.
- `DELETE /documents/{id}` matches vectors by the `source` metadata path - duplicate uploads of identical content can share chunk IDs.
- `section` metadata is not yet defined for non-markdown formats.
- Hybrid retrieval (10.1) and cross-encoder reranking (10.2) are opt-in and use different score scales than dense cosine; recalibrate retrieval/grounding thresholds before enabling either. Reranking also downloads the cross-encoder model on first use. The Stage B A/B report is in [docs/EVALUATION.md](docs/EVALUATION.md).
- Multi-query rewriting (10.3) is opt-in and does nothing until `query_rewrites` contains phrase alternatives. Fusion keeps the base retriever's max score, so thresholds stay meaningful. The committed Stage B comparison shows an MRR gain; real-corpus numbers require the benchmark CLI in [docs/EVALUATION.md](docs/EVALUATION.md).
- Parent-child chunking (10.4) is opt-in via `chunker: parent_child`; automatic parent expansion is wired only for that strategy. Parent text is duplicated in each child's metadata, parents are sentence-aligned and non-overlapping, and a single sentence longer than the parent/child limit is kept intact. Parent expansion improves answer context but not ranking MRR, so it stays disabled by default. See [docs/EVALUATION.md](docs/EVALUATION.md).
- The container stack (11.1) runs one API worker because the ingestion job registry is process-local; Chroma/upload/model-cache volumes are persistent. Tagged releases (11.6) publish a single-architecture (`linux/amd64`) runtime image to GHCR; multi-arch manifests are not implemented. Ports bind to localhost because there is no TLS or CORS policy yet.
- CI/CD workflows (11.6) are validated statically and by running the same commands locally; the GitHub-hosted jobs, tag release and GHCR push require a push/tag run on GitHub. The release workflow expects a `vX.Y.Z` tag matching `pyproject.toml` and a `CHANGELOG.md` section, and uses `GITHUB_TOKEN` only (no repository secrets).
- Documentation (11.7) is verified by static contract tests for routes, CLI options, configuration fields, ADR index, local links and status; the commands in the guides are the same ones exercised by the suite, but a live Docker/GitHub run is still a manual release step. A separate browser/API E2E suite is planned for Phase 12.
- Backups (11.4) are manual and offline-consistent: stop the API (or at least ingestion) before archiving so ChromaDB files are stable. The CLI verifies every SHA-256 checksum before restoring and refuses existing targets unless `--force` is given; scheduled backups, encryption, retention and offsite replication are not included. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#backup-and-restore-114).
- Embedding retries are bounded and configurable (`EMBEDDING_MAX_RETRIES`, `EMBEDDING_RETRY_BACKOFF`, `EMBEDDING_MAX_RETRY_BACKOFF`); retry state is in-process, so a process crash during backoff is not resumed. Ollama generation keeps its own retry policy (11.4).
- Embedding batch/cache defaults are `EMBEDDING_BATCH_SIZE=32` and `EMBEDDING_CACHE_SIZE=1024` (`0` disables caching); both are shared by ingestion and retrieval, validated at startup, and the LRU cache is thread-safe and process-local. `POST /query` offloads blocking retrieval/context preparation with `asyncio.to_thread` while preserving the zero-LLM-call refusal gate (11.5).
- Performance budgets (grounded query p95 <= 5000 ms, refusal p95 <= 500 ms, ingestion >= 10 chunks/s) and the local model-free baseline are in [docs/PERFORMANCE.md](docs/PERFORMANCE.md); validate them on deployment hardware with the real embedding model and Ollama. `GET /metrics` is an authenticated, rate-limited, process-local JSON snapshot with in-memory histogram samples; Prometheus/Grafana integration and multi-worker aggregation are not implemented yet.
- Configuration is validated at startup (11.2), and `.env`/`.env.*` files are excluded from Git and the image build context. `API_KEY` is active (required in production); `SECRET_KEY` remains reserved. Rotation guidance is in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#secrets-and-rotation).
- Authentication is a static API key, not user accounts or JWT sessions, and the fixed-window rate limiter is per process and keyed by peer IP. A reverse proxy must normalize client headers; multi-worker or horizontally scaled deployments need a shared limiter. Neither auth nor upload checks replace TLS, CORS or antivirus scanning.
- API streaming responses are not exposed yet (`answer_stream()` exists in the service).

---

## Contributing

This is a personal learning project, but suggestions are welcome via GitHub Issues.

1. Create a feature branch: `feature/descriptive-name`
2. Implement with tests
3. Update documentation
4. Conventional commit (e.g. `feat: add document chunking`)
5. Open a PR for review

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Acknowledgments

Built as a structured learning journey. Thanks to the open-source communities behind FastAPI, ChromaDB, Sentence Transformers, Ollama, PyMuPDF, python-docx, HuggingFace Transformers and PyTorch.
