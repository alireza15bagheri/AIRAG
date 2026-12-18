# Development Log

> Chronological record of the AIRAG build, kept alongside the detailed
> [ROADMAP](ROADMAP.md) and the release history in [CHANGELOG](../CHANGELOG.md).
> The roadmap owns step IDs, acceptance criteria and the full decision log;
> this page is the human-readable narrative of what shipped, in what order and
> how it was verified.

---

## 1. How to read this log

- **Step** is the roadmap ID (for example `11.6`).
- **Delivered** is the user-visible or architectural outcome, not a file list.
- **Verification** records the deterministic test/coverage evidence available
  at that point. Counts are Python tests unless marked frontend.
- Decisions and trade-offs live in [ROADMAP Appendix A](ROADMAP.md#appendix-a-step-decision-log)
  and the [ADRs](DECISIONS.md).

The project is deliberately model-free in tests: fake encoders, retrievers,
LLM clients and ephemeral Chroma collections keep CI fast and deterministic.

---

## 2. Earlier phases (summary)

| Phase | Outcome |
|-------|---------|
| 0 | Repository, Python environment, dependency pins, `.env.example`, configuration foundation |
| 1 | RAG learning sessions: embeddings, semantic search, vector databases, end-to-end pipeline concepts |
| 2 | Loaders, metadata, chunking (fixed/sentence/semantic/parent-child), embeddings, vector writes, pipeline, CLI, errors, logging, metrics and DLQ |
| 3-5 | Tracked inside Phase 2 as steps 2.3 (chunking) and 2.4 (embeddings/vector store) |
| 6 | Retrieval: protocol/results, Chroma retriever, preprocessing, evaluation harness and config-driven factory |
| 7 | Generation: Ollama client, prompts/citations, context assembly, grounding gate and generation service |
| 8 | FastAPI API: app factory, upload/jobs/documents/DLQ/query/metrics, error mapping and ASGI tests |
| 9 | React frontend: typed client, upload/progress, job polling, grounded chat, citations and history |
| 10 | Advanced RAG: hybrid retrieval, reranking, multi-query, parent-child and the A/B evaluation report |
| 11 | Production readiness: containers, config/secrets, security, reliability, performance, CI/CD and docs |

---

## 3. Step ledger

| Step | Delivered | Verification |
|------|-----------|--------------|
| 2.6.1 | Final exception hierarchy (`IngestionError` family, `VectorStoreError`, `PipelineError`) | Unit tests, no TODOs |
| 2.6.2 | Structured JSON logging, correlation IDs, redaction and CLI `--log-level` | 12 new tests |
| 2.6.3 | In-process metrics registry and pipeline instrumentation | 13 new tests |
| 2.6.4 | JSONL dead-letter queue with deduplication and retry | 18 new tests |
| 6.1 | `RetrievalResult`, `Retriever` protocol and validation helpers | 35 new tests |
| 6.2 | `ChromaRetriever` with thresholds, filters and lazy client | 24 new tests |
| 6.3 | Query preprocessing (normalize, expand, token cap) | 25 new tests |
| 6.4 | Retrieval evaluation harness and labelled JSONL fixture | 35 new tests |
| 6.5 | Config-driven retriever factory and environment wiring | 34 new tests (599 total) |
| 7.1 | Typed, retrying Ollama client with generate/chat/stream modes | 160 new tests (759 total) |
| 7.2 | Injection-safe grounded prompt and citation templates | 76 new tests (835 total) |
| 7.3 | Deduplicated, token-budgeted context assembler | 66 new tests (901 total) |
| 7.4 | Zero-LLM-call grounding gate | 79 new tests (980 total) |
| 7.5 | `GenerationService` with non-streaming and streaming paths | 31 new tests (1011 total) |
| 8.1 | FastAPI app factory, health/readiness and correlation middleware | 35 new tests (1046 total, 1 skipped) |
| 8.2 | `POST /documents` upload, streaming and background job registry | 83 new tests (1129 total) |
| 8.3 | Document/job/DLQ listing and delete with vector cleanup | 40 new tests (1169 total) |
| 8.4 | `POST /query` grounded answer, citations and scores | 19 new tests (1188 total) |
| 8.5 | Ordered error-status mapping and shared envelope | 20 new tests (1208 total) |
| 8.6 | ASGI/OpenAPI integration suite | 8 new tests (1216 total) |
| 9.1 | Vite/React/TypeScript scaffold and typed API client | 17 frontend tests |
| 9.2 | Upload form, progress, job polling and document table | 31 new frontend tests (48 total) |
| 9.3 | Grounded chat, citations and source previews | 18 new frontend tests (66 total) |
| 9.4 | Persisted conversation history with normalization | 27 new frontend tests (93 total) |
| 9.5 | Error/empty states and accessibility pass | 8 new frontend tests (101 total) |
| 10.1 | Opt-in BM25 + dense hybrid retrieval with normalized fusion | 163 new tests (1379 total) |
| 10.2 | Opt-in cross-encoder reranking with injectable scorer | 99 new tests (1478 total) |
| 10.3 | Opt-in cached multi-query rewriting with max-score fusion | 153 new tests (1631 total) |
| 10.4 | Opt-in parent-child chunking and parent expansion | 80 new tests (1711 total) |
| 10.5 | Strategy benchmark CLI and deterministic A/B report | 66 new tests (1777 total) |
| 11.1 | Three-stage Dockerfile, Compose stack, non-root runtime and healthchecks | 27 new tests (1804 total) |
| 11.2 | Startup-validated settings, complete `.env.example`, secret hygiene and rotation docs | 52 new tests (1856 total) |
| 11.3 | Upload content validation, path containment, API-key auth and rate limiting | 109 new tests (1965 total) + 4 frontend (105) |
| 11.4 | Capped embedding retries, targeted DLQ replay, checksummed backup/restore and drill | 90 new tests (2055 total, 3 skipped) |
| 11.5 | Batch/cache verification, async query offload, `/metrics`, performance budgets | 75 new tests (2130 total) |
| 11.6 | GitHub Actions CI, tag-driven releases, GHCR image, `CHANGELOG.md` | 63 new tests (2193 total) |
| 11.7 | `INGESTION.md`, `API.md`, `RUNBOOK.md`, this log, ADRs, `LICENSE` and docs contract tests | 30 new tests (2223 total, 3 skipped) |

---

## 4. Test and coverage baselines

| Milestone | Python | Frontend | Coverage notes |
|-----------|--------|----------|----------------|
| Stage D complete (8.6) | 1216 passed, 1 skipped | 101 passed | API/generation/retrieval/vector store/config 100%, ingestion 99% |
| Stage E complete (9.5) | 1216 passed, 1 skipped | 101 passed | Frontend build/lint clean |
| Stage F complete (10.5) | 1777 passed, 1 skipped | 105 passed | Retrieval/config/benchmark 100% |
| 11.1 container baseline | 1804 passed, 1 skipped | 105 passed | Deployment contracts parse Docker/Compose without a daemon |
| 11.2 config/secrets | 1856 passed, 1 skipped | 105 passed | Startup validation and `.env.example` contracts |
| 11.3 security | 1965 passed, 1 skipped | 105 passed | Auth, rate limit, upload validation and path containment |
| 11.4 reliability | 2055 passed, 3 skipped | 105 passed | Reliability package 100%; restore drill |
| 11.5 performance | 2130 passed, 3 skipped | 105 passed | `performance.py`, metrics, embedding and service 100% |
| 11.6 CI/CD | 2193 passed, 3 skipped | 105 passed | 95.56% overall; `release.py` 100%; whole-tree ruff/mypy clean |
| 11.7 documentation | 2223 passed, 3 skipped | 105 passed | Docs contracts validate CLI/API/config/ADR/License cross-links; 95.56% overall |

The two additional skips since 11.1 are live-symlink cases that only run when
the OS grants symlink creation.

---

## 5. Release history

| Version | Date | Notes |
|---------|------|-------|
| `0.1.0` | 2026-12-17 | First tagged baseline: full RAG pipeline, API, frontend, advanced retrieval, containers, security, reliability, performance and CI/CD |
| `Unreleased` | 2026-12-18 | Step 11.7 documentation, runbooks, ADRs, `LICENSE` and docs contract tests |

The release workflow requires a `vX.Y.Z` tag equal to `pyproject.toml`
`[project].version` and a non-empty `## [version]` section in `CHANGELOG.md`.

---

## 6. Verification commands used throughout

```bash
# Full deterministic suite
PYTHONPATH=src python -m pytest -q

# CI-equivalent coverage gate
PYTHONPATH=src python -m pytest -q \
  --cov=src.airag --cov-report=term-missing --cov-fail-under=85

# Lint and types (whole tree)
python -m ruff check src/airag tests
cd src && python -m mypy airag

# Frontend
cd frontend && npm ci && npm test && npm run build && npm run lint
```

---

## 7. Maintaining this log

1. Add one row per completed roadmap step, with the outcome and the test
   evidence.
2. Keep exact counts only in the baseline table and the README snapshot; update
   both after a full run.
3. Put design rationale in the roadmap decision log and a durable ADR, not
   here.
4. Update [CHANGELOG](../CHANGELOG.md) for user-visible changes and
   [ROADMAP](ROADMAP.md) for status/next step.
5. When a procedure or contract changes, update the relevant doc and its static
   test in `tests/unit/test_docs_contracts.py`.

---

## 8. Next development step

Phase 11 planned steps (11.1-11.7) are complete. The next planned work is
**Phase 12 - post-readiness hardening**:

- a separate E2E suite (upload -> ingest -> query -> delete) in CI;
- Prometheus/Grafana hooks and multi-worker metric aggregation;
- an external job store and shared rate limiter for horizontal scaling;
- TLS and a CORS policy for non-localhost deployments;
- scheduled, encrypted and offsite backups.

See the Phase 12 next-step section in [ROADMAP](ROADMAP.md).
