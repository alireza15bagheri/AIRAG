# Architectural Decision Records (ADRs)

## Overview

This document records significant architectural decisions made during the AIRAG project. Each ADR follows a lightweight format capturing context, decision, alternatives, and consequences.

**Format:** Based on [Michael Nygard's ADR template](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions)

---

## ADR Index

| ID | Title | Status | Date |
|----|-------|--------|------|
| 001 | Use SentenceTransformerEmbeddingFunction for ChromaDB | Accepted | 2026-11-09 |
| 002 | ChromaDB as Vector Database | Accepted | 2026-11-09 |
| 003 | Python 3.15 with onnxruntime Workaround | Accepted | 2026-11-09 |
| 004 | Chunking strategies: fixed, sentence, semantic and parent-child | Accepted | 2026-12-18 |
| 005 | Grounded generation with Ollama and a zero-LLM-call gate | Accepted | 2026-12-18 |
| 006 | Opt-in hybrid retrieval (BM25 + dense fusion) | Accepted | 2026-12-18 |
| 007 | Opt-in cross-encoder reranking and multi-query rewriting | Accepted | 2026-12-18 |
| 008 | Three-stage container build and single-worker Compose stack | Accepted | 2026-12-18 |
| 009 | Static API-key authentication and per-process rate limiting | Accepted | 2026-12-18 |
| 010 | Reliability: bounded retries, DLQ replay and checksummed backups | Accepted | 2026-12-18 |
| 011 | In-process metrics and documented performance budgets | Accepted | 2026-12-18 |
| 012 | GitHub Actions CI gates and tag-driven releases | Accepted | 2026-12-18 |
| 013 | Documentation set, runbooks and contract tests | Accepted | 2026-12-18 |

---

## ADR-001: Use SentenceTransformerEmbeddingFunction for ChromaDB

### Status
**Accepted**

### Date
2026-11-09

### Context
ChromaDB provides a default embedding function (`ONNXMiniLM_L6_V2`) that uses ONNX Runtime to run a quantized version of `all-MiniLM-L6-v2`. However, `onnxruntime` does not publish wheels for Python 3.15 (released October 2026), making it impossible to install via pip on our target Python version.

We need an embedding solution that:
1. Works on Python 3.15+
2. Allows model flexibility (not locked to one model)
3. Uses our existing `sentence-transformers` dependency
4. Integrates cleanly with ChromaDB's embedding function interface

### Decision
Use ChromaDB's `SentenceTransformerEmbeddingFunction` with `all-MiniLM-L6-v2` as our primary embedding function instead of the default ONNX-based one.

**Implementation:**
```python
from chromadb.utils import embedding_functions

embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2",
    device="cpu",  # configurable via settings
    normalize_embeddings=True
)

collection = client.create_collection(
    name="documents",
    embedding_function=embedding_function
)
```

### Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| **Wait for onnxruntime 3.15 wheel** | Use ChromaDB default | Unknown timeline; blocks development | ❌ Rejected |
| **Build onnxruntime from source** | Use default embedder | Requires C++ toolchain; complex CI | ❌ Rejected |
| **Downgrade to Python 3.12** | onnxruntime works | Lose Python 3.15 features/performance | ❌ Rejected |
| **Use OpenAI Embeddings API** | No local dependency | Cost, latency, privacy, offline unavailable | ❌ Rejected |
| **SentenceTransformerEmbeddingFunction** | Pure Python/PyTorch; model-flexible; works on 3.15 | Slightly slower than ONNX | ✅ Accepted |

### Consequences

**Positive:**
- ✅ Works on Python 3.15+ immediately
- ✅ Model-agnostic: can swap to `bge-base`, `e5-base`, `mpnet`, etc.
- ✅ Uses existing `sentence-transformers` dependency (already installed for other purposes)
- ✅ Pure PyTorch backend; supports CPU/MPS/CUDA
- ✅ Aligns with our learning objective: understand the embedding pipeline

**Negative:**
- ⚠️ ~2-3x slower than ONNX Runtime for batch embedding
- ⚠️ Higher memory usage (PyTorch vs quantized ONNX)
- ⚠️ Requires `sentence-transformers` as hard dependency

**Mitigation:**
- Batch embedding (configurable `embedding_batch_size=32`) for throughput
- CPU inference sufficient for our scale (thousands, not millions of docs)
- Can optimize later with ONNX when 3.15 wheel available

### Related Decisions
- ADR-002: ChromaDB as Vector Database
- ADR-003: Python 3.15 with onnxruntime Workaround

---

## ADR-002: ChromaDB as Vector Database

### Status
**Accepted**

### Date
2026-11-09

### Context
We need a vector database for storing document embeddings and performing similarity search. Requirements:
- Local-first (no external service dependency for development)
- Python-native API
- Persistent storage
- Metadata filtering support
- Free/open-source
- Good documentation and community

### Decision
Use **ChromaDB 1.5.9** as the initial vector database.

### Alternatives Considered

| Option | Pros | Cons | Verdict |
|--------|------|------|---------|
| **ChromaDB** | Local, Python-native, persistent, metadata filtering, HNSW, simple API | Single-node; scaling limits | ✅ Accepted |
| **Qdrant** | High performance, Rust-based, clustering, rich filtering | Requires separate server/container; more complex | 🔄 Future consideration |
| **FAISS** | Very fast, Facebook Research, GPU support | No built-in persistence/metadata; lower-level API | 🔄 Future consideration |
| **Milvus** | Enterprise-grade, distributed, multi-tenancy | Overkill for local dev; complex setup | ❌ Rejected |
| **pgvector** | PostgreSQL extension, ACID, SQL queries | Requires Postgres; less optimized for ANN | 🔄 Future consideration |
| **Weaviate** | GraphQL API, modules, hybrid search | Separate service; Go-based; resource heavy | ❌ Rejected |

### Consequences

**Positive:**
- ✅ Zero-infrastructure local development
- ✅ Simple Python API: `client.create_collection()`, `collection.add()`, `collection.query()`
- ✅ Built-in HNSW index with configurable parameters
- ✅ Metadata filtering with `where` clauses
- ✅ Persistence to local filesystem (`./chroma_db/`)
- ✅ Supports custom embedding functions (critical for ADR-001)
- ✅ Active development and community

**Negative:**
- ⚠️ Single-node architecture; horizontal scaling requires migration
- ⚠️ HNSW index stored in memory + disk; memory grows with dataset
- ⚠️ No built-in replication or high availability
- ⚠️ Concurrent write performance limited

**Mitigation:**
- Design `VectorStore` interface to allow swapping backends
- Monitor dataset size; plan migration to Qdrant/Milvus at ~1M vectors
- Use metadata pre-filtering to reduce search space

### Configuration (Phase 1)

```python
# ChromaDB settings from config
chroma_persist_dir = "./chroma_db"
chroma_collection_name = "documents"
chroma_distance_function = "cosine"  # cosine, l2, ip

# HNSW parameters (defaults; tunable later)
hnsw_space = "cosine"
hnsw_m = 16
hnsw_ef_construction = 200
hnsw_ef_search = 100
```

### Related Decisions
- ADR-001: SentenceTransformerEmbeddingFunction (requires ChromaDB custom embedding function support)
- ADR-003: Python 3.15 (ChromaDB 1.5.9 compatible)

---

## ADR-003: Python 3.15 with onnxruntime Workaround

### Status
**Accepted**

### Date
2026-11-09

### Context
The project uses Python 3.15.2 (latest stable as of October 2026). Several ML ecosystem packages lag in publishing wheels for new Python versions. Specifically:

- `onnxruntime`: No wheel for Python 3.15 (latest: 3.13/3.14)
- This blocks ChromaDB's default ONNX embedding function
- Other dependencies (PyTorch, sentence-transformers, transformers) have 3.15 wheels

### Decision
Proceed with Python 3.15 and use the `SentenceTransformerEmbeddingFunction` workaround (ADR-001) instead of waiting for `onnxruntime` 3.15 support.

### Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| **Downgrade to Python 3.12** | Full ecosystem compatibility | Miss 3.15 performance/features; future migration needed | ❌ Rejected |
| **Wait for onnxruntime 3.15** | Use ChromaDB default | Indefinite timeline; blocks all progress | ❌ Rejected |
| **Build onnxruntime from source** | Use default embedder | Complex; requires MSVC; CI/CD burden | ❌ Rejected |
| **Use Python 3.15 + workaround** | Latest Python; unblocked development | Slightly slower embeddings | ✅ Accepted |

### Consequences

**Positive:**
- ✅ Access to Python 3.15 features (faster startup, better error messages, JIT improvements)
- ✅ Unblocked development; no dependency on external package maintainers
- ✅ Forces better architecture: abstract embedding interface from Day 1
- ✅ Learning opportunity: understand embedding pipeline internals

**Negative:**
- ⚠️ Embedding throughput ~2-3x slower than ONNX Runtime
- ⚠️ Higher memory usage for embedding model
- ⚠️ Technical debt: will want to switch back when onnxruntime 3.15 available

**Mitigation:**
- Document workaround clearly (this ADR + README note)
- Monitor `onnxruntime` releases; plan migration when 3.15 wheel appears
- Keep embedding interface abstract for zero-code swap

### Monitoring
- Watch: https://github.com/microsoft/onnxruntime/releases
- Target: Switch back when `onnxruntime>=1.18.0` publishes 3.15 wheels

### Related Decisions
- ADR-001: SentenceTransformerEmbeddingFunction (the workaround)
- ADR-002: ChromaDB (must support custom embedding functions)

---

## ADR-004: Chunking strategies: fixed, sentence, semantic and parent-child

### Status
**Accepted**

### Date
2026-12-18

### Context
Chunking determines retrieval quality and prompt size. The project needed a
predictable baseline, a sentence-aware default for prose, an experimental
semantic strategy, and a way to return surrounding context without indexing
large passages directly. Every strategy must preserve source/page/offset
metadata so citations stay accurate.

### Decision
Keep four strategies behind the `Chunker` protocol: `fixed` (deterministic
overlapping windows), `sentence` (sentence-aligned packing), `semantic`
(embedding-similarity boundaries) and `parent_child` (small indexed children
with larger parent text in metadata). `IngestionConfig` validates sizes and
`Settings` maps `sentence_aware` to `sentence`. Token-aware chunking injects a
tiktoken-compatible tokenizer; tests inject a character tokenizer instead of
downloading encodings. `parent_child` requires `parent_chunk_size >
chunk_size` and emits only child chunks, so ingestion, storage and retrieval
need no parallel path.

### Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| Single fixed-size chunker | Simplest, fastest | Cuts sentences and topics | ✅ Baseline only |
| spaCy/NLTK sentence splitting | Linguistically stronger | Heavy dependency and model download | ❌ Rejected (regex splitter) |
| Index parent passages directly | Fewer chunks | Larger prompts, diluted similarity | ❌ Rejected |
| Parent-child metadata expansion | Context on demand, unchanged retrieval API | Duplicated parent text | ✅ Accepted, opt-in |

### Consequences

**Positive:** predictable defaults, deterministic tests, accurate offsets, and
a documented A/B path for tuning. Parent expansion improves answer context
without changing ranking semantics.

**Negative:** semantic chunking costs extra embedding calls; parent text
duplicates storage; `parent_child` requires re-ingestion. Mitigation: keep both
advanced strategies opt-in and record their evaluation in
[EVALUATION.md](EVALUATION.md).

### Related Decisions
- ADR-001: SentenceTransformer embeddings
- ADR-006/007: retrieval strategies that consume chunks

---

## ADR-005: Grounded generation with Ollama and a zero-LLM-call gate

### Status
**Accepted**

### Date
2026-12-18

### Context
The product promise is that answers come only from ingested documents. A
generic chat call would happily answer from parametric knowledge, and prompt
injection through retrieved text is a real risk. The system also needs
citations and a clear refusal path.

### Decision
Use a local Ollama model through a typed, retrying async client. The flow is
retrieve -> assemble a token-budgeted context -> run the `GroundingGate` ->
render an injection-safe prompt -> call the LLM. The gate runs before prompt
rendering or any client call; when it refuses, the refusal is returned with
`refused=true` and **zero** LLM calls. Templates format only the template and
insert context/question text afterwards without re-parsing. Answers are parsed
for `[source, page]` citations, and streaming is supported by the service but
not yet exposed over HTTP.

### Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| Hosted LLM API | Strong models, no local runtime | Cost, privacy, offline failure | ❌ Rejected |
| Answer without a gate | Fewer refusals | Violates the grounding promise | ❌ Rejected |
| Gate after prompt rendering | Simpler flow | Wasted work and injection surface | ❌ Rejected |
| Ollama + gate before prompt | Local, private, auditable refusals | CPU latency; model management | ✅ Accepted |

### Consequences

**Positive:** local-first privacy, deterministic refusals, citation provenance
and a small, injectable client surface for tests.

**Negative:** answer quality depends on the local model and context budget;
first calls are slow while the model loads. Mitigation: configurable timeout,
retries and `keep_alive`; document latency targets in
[PERFORMANCE.md](PERFORMANCE.md).

### Related Decisions
- ADR-004: chunking feeds context assembly
- ADR-006/007: retrieval quality determines grounding quality

---

## ADR-006: Opt-in hybrid retrieval (BM25 + dense fusion)

### Status
**Accepted**

### Date
2026-12-18

### Context
Dense embeddings handle paraphrase but can miss exact identifiers, names and
rare terms. BM25 handles those well but misses semantics. The project needed a
measurable improvement without breaking existing dense thresholds or requiring
a second datastore.

### Decision
Add an in-process BM25 index over the same Chroma collection and fuse
normalized dense and sparse scores with configurable weights
(`hybrid_dense_weight=0.7`, `hybrid_sparse_weight=0.3`). Fetch
`top_k * hybrid_candidate_multiplier` candidates from each side, normalize,
fuse, apply filters/thresholds and return `top_k`. Hybrid mode is opt-in via
`retrieval_strategy: hybrid`; dense remains the default until thresholds are
recalibrated on a real corpus.

### Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| Dense only | Simple, calibrated | Misses exact terms | ✅ Default |
| BM25 only | Exact matching | No semantics | ❌ Rejected |
| Reciprocal-rank fusion | Scale-free | Discards score magnitude; changes thresholds | ❌ Rejected |
| Weighted normalized fusion | Tunable, keeps scores | Needs normalization and recalibration | ✅ Accepted, opt-in |

### Consequences

**Positive:** measured MRR gain on the committed fixture, no extra service, and
metadata filters continue to apply.

**Negative:** the fused score is not dense cosine, so grounding thresholds may
need tuning; BM25 memory grows with the corpus. Mitigation: keep dense as the
default and document the trade-off in [EVALUATION.md](EVALUATION.md).

### Related Decisions
- ADR-002: ChromaDB remains the single store
- ADR-007: reranking can follow fusion

---

## ADR-007: Opt-in cross-encoder reranking and multi-query rewriting

### Status
**Accepted**

### Date
2026-12-18

### Context
Bi-encoder retrieval is fast but coarse, and a single user phrasing may miss
relevant passages. Both improvements must stay optional, model-injectable and
compatible with the zero-LLM refusal gate.

### Decision
Add two opt-in stages. Cross-encoder reranking fetches
`top_k * reranker_candidate_multiplier` candidates, scores query/passage pairs
in batches and maps logits to sigmoid relevance scores; the model loads lazily
and the scorer is injectable. Multi-query rewriting expands configured phrases
into variants, retrieves each variant and fuses by max score, with an LRU cache
and the original query always included. `create_retriever()` composes
multi-query -> reranking -> parent expansion in a documented order.

### Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| Always-on reranking | Best ranking | Latency and model download for every query | ❌ Rejected |
| LLM-generated query variants | Flexible | Extra LLM calls, nondeterminism, cost | ❌ Rejected |
| Rule-based rewrites + opt-in reranker | Deterministic, cheap, tunable | Needs corpus-specific phrases | ✅ Accepted |

### Consequences

**Positive:** measurable ranking gains on the fixture, deterministic tests via
injected scorers/rewriters, and no impact when disabled.

**Negative:** reranking adds CPU latency and a model download; rewrites do
nothing until configured. Mitigation: opt-in flags, batch size, candidate
multipliers and clear documentation in [EVALUATION.md](EVALUATION.md).

### Related Decisions
- ADR-005: reranking must not bypass the grounding gate
- ADR-006: hybrid candidates can feed reranking

---

## ADR-008: Three-stage container build and single-worker Compose stack

### Status
**Accepted**

### Date
2026-12-18

### Context
The API needs a reproducible local deployment with Ollama, persistent Chroma
and uploads, and a test gate that never ships compilers or dev tools. The job
registry is process-local, so horizontal scaling would silently break job
state.

### Decision
Use a three-stage `Dockerfile` (`builder` installs pinned runtime deps into
`/opt/venv`, `test` runs the model-free suite, `runtime` starts from a clean
Python 3.12 slim image). Run as UID/GID 10001 with a stdlib healthcheck. The
Compose stack runs `airag` + `ollama`, binds host ports to `127.0.0.1`, uses
named volumes for Chroma, uploads, DLQ, HuggingFace cache and Ollama models,
and starts one Uvicorn worker intentionally. Python 3.12 is the image base
because the pinned ML stack has stable wheels there.

### Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| Single-stage image | Simple | Ships build tools, larger attack surface | ❌ Rejected |
| Python 3.15 image | Matches dev | No `onnxruntime` wheel; ML stack risk | ❌ Rejected |
| Multi-worker API | Throughput | Job/metrics state split per worker | ❌ Rejected |
| Three-stage + one worker | Small runtime, honest state model | Lower throughput | ✅ Accepted |

### Consequences

**Positive:** reproducible builds, non-root runtime, persistent data, a
containerized test gate and an explicit scaling boundary.

**Negative:** single-worker throughput and `linux/amd64`-only release images;
the stack was validated statically, not with a live Docker daemon in this
environment. Mitigation: document the limitation and require a local
`docker compose up` smoke test before release.

### Related Decisions
- ADR-009: security posture of the exposed API
- ADR-012: CI/release image publishing

---

## ADR-009: Static API-key authentication and per-process rate limiting

### Status
**Accepted**

### Date
2026-12-18

### Context
The API is a localhost development service but exposes ingestion, deletion and
LLM-backed queries. It needs a minimal access control and abuse limit without
introducing a user database or external identity provider.

### Decision
Require a static API key (`X-API-Key` or `Authorization: Bearer`) on every
route except `/healthz` and `/readyz`, compared in constant time and never
logged. Production settings require a key of at least 16 characters and reject
`DEBUG=true`. Add a fixed-window per-IP/per-process limiter (default 120
requests/60 s) with `429`, `Retry-After` and `X-RateLimit-*` headers; health
probes bypass it. Keep upload defenses: extension allowlist, size cap, content
signature checks, filename sanitization, partial-file cleanup and
`upload_dir` path containment. Keep the stack on localhost; TLS, CORS and
multi-user auth remain out of scope for v0.1.

### Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| No auth | Simplest | Anyone on the host can ingest/delete/query | ❌ Rejected |
| JWT/user accounts | Full identity | Database, sessions, UI work | 🔄 Deferred |
| Reverse-proxy auth | Centralized | Not included in the local stack | 🔄 Deployment option |
| Static key + local limiter | Small, testable, good enough for localhost | Manual rotation, per-process quota | ✅ Accepted |

### Consequences

**Positive:** deterministic security tests, constant-time comparison,
production startup refusal without a key, and documented rotation.

**Negative:** one key at a time, no user audit trail, and the limiter does not
coordinate across workers. Mitigation: keep the API local or behind a trusted
proxy; rotate keys via [RUNBOOK.md](RUNBOOK.md).

### Related Decisions
- ADR-008: localhost port binding
- ADR-013: security/runbook documentation

---

## ADR-010: Reliability: bounded retries, DLQ replay and checksummed backups

### Status
**Accepted**

### Date
2026-12-18

### Context
Local model downloads, transient encoder failures, bad files and disk problems
are expected. A failed ingestion must not silently disappear, retries must not
hang forever, and recovery must be verifiable without understanding ChromaDB's
internal files.

### Decision
Use bounded exponential retries for embeddings (configurable retries, base
delay and cap; injectable sleep) and a JSONL dead-letter queue deduplicated by
source/error type/content hash/message. Replay is queue-driven, synchronous and
never accepts caller-supplied paths; successes leave the queue and failures
stay for a later attempt. Checkpoints save completed document hashes
atomically and tolerate missing/corrupt files. Backups are portable zips with
a versioned manifest recording size and SHA-256 per member; restore verifies
the manifest, paths, sizes and checksums before mutating targets, requires an
explicit target for every source, and uses staged replacement with rollback.

### Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| Unlimited retries | Eventually succeeds | Can hang ingestion | ❌ Rejected |
| Ignore failed files | Simple | Silent data loss | ❌ Rejected |
| Copy ChromaDB internals | Fast restore | Coupled to schema; unsafe while live | ❌ Rejected |
| Checksummed zip + explicit restore | Portable, verifiable, testable | Manual and offline-consistent | ✅ Accepted |

### Consequences

**Positive:** deterministic failure tests, a restore drill, clear operator
actions and no dependency on Chroma internals.

**Negative:** backups are manual, unencrypted and not scheduled; retry state is
in-process. Mitigation: documented backup/restore procedures in
[RUNBOOK.md](RUNBOOK.md) and [DEPLOYMENT.md](DEPLOYMENT.md).

### Related Decisions
- ADR-008: persistent volumes
- ADR-011: metrics expose failure counters

---

## ADR-011: In-process metrics and documented performance budgets

### Status
**Accepted**

### Date
2026-12-18

### Context
The project needs observable ingestion/query behavior and a way to catch
regressions without adding Prometheus, Grafana or a metrics backend to a
local-first stack.

### Decision
Keep a dependency-free, thread-safe `MetricsRegistry` in the API process with
counters (files/chunks) and latency histograms (load/chunk/embed/store/query)
reported as exact nearest-rank p50/p95 values. Share one registry between the
lazily built ingestion pipeline and `/query`, expose it through authenticated
`GET /metrics`, and reset it on restart. Document budgets: grounded query p95
<= 5000 ms, refusal p95 <= 500 ms, ingestion >= 10 chunks/s with warm models.
Use batched, LRU-cached, thread-safe embeddings; offload blocking query
preparation with `asyncio.to_thread` while preserving the refusal gate.

### Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| Prometheus/Grafana | Standard, long-term | Extra services and configuration | 🔄 Deferred |
| Log-only metrics | No code | Hard to aggregate/alert | ❌ Rejected |
| In-process JSON snapshot | Zero dependencies, testable | Process-local, resets on restart | ✅ Accepted |

### Consequences

**Positive:** fast, deterministic metric tests and a visible operational
signal without infrastructure.

**Negative:** no history, alerting or multi-worker aggregation; histograms keep
in-memory samples. Mitigation: snapshot before/after changes and document the
limitation in [PERFORMANCE.md](PERFORMANCE.md).

### Related Decisions
- ADR-008: single worker keeps one registry authoritative
- ADR-010: failure counters complement the DLQ

---

## ADR-012: GitHub Actions CI gates and tag-driven releases

### Status
**Accepted**

### Date
2026-12-18

### Context
The repository needed enforceable quality gates and a repeatable release path
without adding external CI configuration or repository secrets.

### Decision
Run two GitHub Actions jobs on pushes/PRs: a Python 3.12 backend (whole-tree
ruff, mypy from `src/`, full model-free pytest with `--cov-fail-under=85` and a
coverage artifact) and a Node 22 frontend (`npm ci`, test, build, lint). Use
read-only permissions and concurrency cancellation. Release on `v*.*.*` tags:
a stdlib-only `src/airag/release.py` validates the tag against
`pyproject.toml` and extracts a non-empty `CHANGELOG.md` section, then the
workflow builds wheel/sdist, publishes a `linux/amd64` runtime image to GHCR
and creates/updates a GitHub Release with assets. Use `GITHUB_TOKEN` only.

### Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| Manual local checks | No config | Easy to skip; no release artifacts | ❌ Rejected |
| Third-party CI | Features | External account/secrets | ❌ Rejected |
| GitHub Actions + tag release | Native, reproducible, no extra secrets | Live run requires GitHub | ✅ Accepted |

### Consequences

**Positive:** one source of truth for gates, automated artifacts, safe tag
validation and rerunnable releases.

**Negative:** workflows are statically tested but a live GitHub run was not
executed here; release images are single-architecture. Mitigation: run the same
commands locally and validate the first tag manually.

### Related Decisions
- ADR-008: container runtime image
- ADR-013: documentation checks run in CI

---

## ADR-013: Documentation set, runbooks and contract tests

### Status
**Accepted**

### Date
2026-12-18

### Context
The implementation had outgrown the README and the ADRs stopped at Phase 1.
Operators needed an API reference, an ingestion guide, incident procedures and
a chronological record, and documentation drift had to be caught automatically.

### Decision
Maintain a linked documentation set: `README.md` (status/quick start),
`ROADMAP.md` (plan/decisions), `INGESTION.md`, `API.md`, `DEPLOYMENT.md`,
`RUNBOOK.md`, `PERFORMANCE.md`, `EVALUATION.md`, `DEVELOPMENT_LOG.md`,
`DECISIONS.md` and `CHANGELOG.md`. Add an MIT `LICENSE`. Keep documentation
model-free and verify it with static contract tests: required files/sections,
local link resolution, every API route, every ingestion CLI command/option,
every `IngestionConfig` field, ADR index/section consistency, README status and
roadmap/checklist state. Update docs and tests together with behavior changes.

### Alternatives Considered

| Alternative | Pros | Cons | Verdict |
|-------------|------|------|---------|
| README only | Low maintenance | No runbook/API depth | ❌ Rejected |
| Generated API docs only | Always current | No operations/ingestion guidance | ❌ Rejected |
| Hand-written docs + contract tests | Complete, verifiable | Some duplication | ✅ Accepted |

### Consequences

**Positive:** an operator can follow procedures without asking the author,
contracts stay aligned with code, and onboarding is self-service.

**Negative:** docs are another surface to maintain and some content is
duplicated (for example config defaults). Mitigation: contract tests fail on
drift, and `DEVELOPMENT_LOG.md` records the update convention.

### Related Decisions
- ADR-009/010/011: the procedures documented here
- ADR-012: CI runs the same test suite

---

## Deferred Decisions

| Topic | Status | Rationale |
|-------|--------|-----------|
| Production vector DB migration (Qdrant/Milvus) | Deferred | ChromaDB is sufficient for local scale (ADR-002); revisit near ~1M vectors |
| JWT/user accounts and multi-tenant auth | Deferred | Static API key is sufficient for a localhost single-user deployment (ADR-009) |
| Prometheus/Grafana and long-term metrics | Deferred | In-process snapshots cover local observability (ADR-011) |
| TLS and CORS policy | Deferred | Ports bind to localhost; use a trusted reverse proxy for exposure (ADR-008/009) |
| Separate E2E browser/API suite | Deferred | Unit, integration and security suites cover the current contracts; see Phase 12 |
| Scheduled/encrypted/offsite backups | Deferred | Manual checksummed backups are implemented (ADR-010); scheduling needs an operator environment |

---

## ADR Process

1. **Propose:** Create draft ADR when facing significant architectural choice
2. **Discuss:** Review alternatives, consequences with team (or self-reflection)
3. **Decide:** Mark status as Accepted/Rejected/Superseded
4. **Implement:** Code follows the decision
5. **Review:** Revisit when context changes (new requirements, new versions)

**Template for New ADRs:**

```markdown
## ADR-XXX: [Title]

### Status
[Proposed | Accepted | Rejected | Superseded]

### Date
YYYY-MM-DD

### Context
[What is the problem? What are the constraints?]

### Decision
[What did we decide? Include code/config snippets.]

### Alternatives Considered
| Alternative | Pros | Cons | Verdict |

### Consequences
**Positive:** ...
**Negative:** ...
**Mitigation:** ...

### Related Decisions
- ADR-XXX: ...

### Monitoring (if applicable)
[What to watch for future changes?]
```

---

*Last Updated: 2026-12-18 | Phase: 11.7 – Documentation and runbooks*