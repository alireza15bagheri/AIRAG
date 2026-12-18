# Changelog

All notable changes to AIRAG are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and releases use
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Step 11.7 documentation and runbooks: `docs/INGESTION.md`, `docs/API.md`,
  `docs/RUNBOOK.md`, `docs/DEVELOPMENT_LOG.md`, a refreshed
  `docs/DEPLOYMENT.md`, accepted ADRs 004-013 with a deferred-decision table,
  an MIT `LICENSE` and deterministic documentation-contract tests.

### Changed

- `README.md` and `docs/ROADMAP.md` now mark Phase 11 (11.1-11.7) complete and
  point to Phase 12 post-readiness hardening as the next step.

## [0.1.0] - 2026-12-17

### Added

- Local-first RAG pipeline with PDF, DOCX, Markdown and plain-text loaders,
  fixed/sentence/semantic/parent-child chunking, batched cached embeddings,
  idempotent ChromaDB writes, checkpoint/resume and a dead letter queue.
- Dense retrieval plus opt-in hybrid BM25 fusion, metadata filters,
  cross-encoder reranking, cached multi-query rewriting, parent expansion and a
  deterministic Stage B A/B evaluation report.
- Grounded generation with Ollama, injection-safe prompt templates, token-budgeted
  context assembly, a zero-LLM-call refusal gate, citations and streaming support.
- FastAPI REST API with health/readiness probes, upload and document management,
  background ingestion jobs, DLQ replay, grounded query responses, API-key
  authentication, fixed-window rate limiting and an authenticated `/metrics`
  endpoint exposing files/chunks counters and latency histograms.
- React + TypeScript dashboard and grounded chat with upload progress, job
  polling, clickable citations, source previews, persisted conversation history
  and accessible loading/error/empty states.
- Production deployment baseline: three-stage Dockerfile, Docker Compose stack
  with persistent volumes, startup-validated configuration and secrets guidance,
  upload content validation, path containment, checksummed backup/restore CLI
  with a restore drill, performance measurement helpers and documented targets.
- Initial CI/CD pipeline (11.6): GitHub Actions for backend lint, type checks and
  the full model-free test suite with an 85% coverage gate, frontend tests/build/
  lint, tag-driven GitHub releases with wheel/sdist artifacts and GHCR container
  image publishing.
