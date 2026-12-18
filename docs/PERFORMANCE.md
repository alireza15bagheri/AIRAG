# Performance and Observability (11.5)

> Performance budgets, embedding batch/cache verification, async API behavior
> and the authenticated metrics endpoint. Targets are intentionally expressed
> as local, single-worker CPU budgets; the recorded baseline below is a
> model-free harness result, clearly separated from full end-to-end model runs.

---

## Targets

| Path | Metric | Budget | Measurement method |
|------|--------|--------|--------------------|
| Grounded query (`POST /query` / `GenerationService.answer`) | p95 latency | **<= 5000 ms** (`DEFAULT_QUERY_P95_TARGET_MS`) | Warm local Ollama model on CPU, single API worker, `top_k=5`, 4000-token context budget, 100 sequential requests after warm-up |
| Refusal query (no results, below threshold or empty context) | p95 latency | **<= 500 ms** (`DEFAULT_REFUSAL_P95_TARGET_MS`) | Same setup; the grounding gate refuses before prompt rendering and makes zero LLM calls |
| Ingestion (local text/PDF/DOCX files) | Throughput | **>= 10 chunks/s** (`DEFAULT_INGESTION_TARGET_CHUNKS_PER_SECOND`) | `IngestionPipeline.ingest()` on local CPU with the embedding model already cached, fixed 500-char chunks and a persistent local ChromaDB collection |

These are budgets for the reference local deployment, not hard SLAs. Validate
them on the target hardware with the real embedding model and Ollama; the
model-free baseline in this document only measures application overhead.

### Measurement helpers

`src/airag/performance.py` provides the same measurement logic used for the
baseline and for repeatable local runs:

- `measure_query_latency(service, questions, *, clock=time.perf_counter, target_p95_ms=5000.0)`
  awaits `service.answer(question)` for each question and returns a
  `QueryLatencyReport` with min/max/avg/p50/p95 in milliseconds and
  `met_target`.
- `measure_ingestion_throughput(pipeline, path, *, clock=time.perf_counter, target_chunks_per_second=10.0)`
  times one `pipeline.ingest(path)` run and returns an
  `IngestionThroughputReport` with the measured chunks/second and `met_target`.
- Both reports have a JSON-serializable `to_dict()` and validate their inputs
  with the project `ValidationError` hierarchy. Unit tests inject a scripted
  clock and fake services/pipelines (`tests/unit/test_performance.py`), so no
  test depends on wall-clock timing.

```python
import asyncio

from src.airag.performance import (
    measure_ingestion_throughput,
    measure_query_latency,
)

# Real services/pipelines are passed in by the caller.
query_report = asyncio.run(measure_query_latency(service, questions))
ingestion_report = measure_ingestion_throughput(pipeline, "path/to/docs")
print(query_report.to_dict())
print(ingestion_report.to_dict())
```

---

## Embedding batch and cache settings

| Setting | Default | Pipeline field | Effect |
|---------|---------|----------------|--------|
| `EMBEDDING_BATCH_SIZE` | `32` | `IngestionConfig.embedding_batch_size` -> `EmbeddingService.batch_size` | Maximum unique texts sent to the encoder per call |
| `EMBEDDING_CACHE_SIZE` | `1024` | `IngestionConfig.cache_size` -> `EmbeddingService.cache_size` | Maximum cached vectors in the LRU cache; `0` disables caching |

Both settings are validated at startup (`Settings`) and in `IngestionConfig`;
booleans and negative values are rejected. They flow through the established
bridge into both `create_components()` and `create_retriever()`, so ingestion
and query embedding share the same values.

`EmbeddingService` behavior verified in 11.5:

- Duplicate texts inside one `embed()` call are encoded once; cached texts are
  returned without an encoder call, and only uncached unique texts are batched.
- The LRU cache (`OrderedDict`) and embedding-dimension check are guarded by a
  lock, and lazy default-model loading happens once under that lock. This makes
  concurrent `embed()` calls safe now that query preparation runs in worker
  threads.
- `clear_cache()` resets both cached vectors and the known dimension. The
  existing dimension-mismatch validation is preserved.

### Local cache verification

Deterministic fake-encoder run on the baseline machine (1024 unique texts,
`batch_size=32`, `cache_size=1024`):

| Run | Encoder calls | Elapsed | Result |
|-----|---------------|---------|--------|
| Cold (`embed(1024 texts)`) | 32 | 3.12 ms | 1024 vectors |
| Warm (same 1024 texts again) | 0 additional | 0.21 ms | Identical 1024 vectors |

Verified by `tests/unit/test_embedding.py`: concurrent 4-thread embedding
with forced barriers and concurrent lazy model initialization (model factory
called exactly once). Reuse is most valuable for repeated queries and
re-ingestion; choose a smaller `EMBEDDING_CACHE_SIZE` only if memory is tight.

---

## Async API paths

- `POST /query` is an async route. `GenerationService.answer()` and
  `answer_stream()` now run the synchronous `_prepare()` step (retrieval, query
  embedding, context assembly and grounding) through `asyncio.to_thread`, so a
  blocking ChromaDB query or encoder call cannot stall the event loop for other
  requests.
- The grounding gate still runs inside `_prepare()` **before** any prompt
  rendering or LLM call. Refusals remain zero-LLM-call responses and return the
  same refusal payload.
- `tests/unit/test_generation_service.py` proves offloading deterministically:
  a retriever blocks on a thread event while the asyncio loop continues to
  tick; the retriever runs on a worker thread, not the event-loop thread, for
  both `answer()` and `answer_stream()`.
- Ingestion uploads are streamed in chunks and queued as background tasks;
  `run_ingestion_job` is a synchronous function, so Starlette executes it in
  its threadpool instead of blocking the event loop. The synchronous DLQ replay
  route is likewise run in FastAPI's threadpool.
- `EmbeddingService` locking (above) is what makes the worker-thread path safe
  when multiple queries embed concurrently.

---

## Metrics endpoint (`GET /metrics`)

`create_app()` owns one app-wide `MetricsRegistry` (`app.state.metrics`). The
lazily built ingestion pipeline receives that shared registry, and `/query`
times each call into the same registry with the `query_latency_seconds`
histogram (recorded even when the query raises). `GET /metrics` returns the
registry's JSON snapshot:

```json
{
  "counters": {
    "files_processed_total": 0,
    "files_succeeded_total": 0,
    "files_failed_total": 0,
    "files_skipped_total": 0,
    "chunks_created_total": 0,
    "chunks_written_total": 0,
    "chunks_updated_total": 0,
    "chunks_skipped_total": 0
  },
  "histograms": {
    "load_latency_seconds": {"count": 0, "total": 0.0, "min": 0.0, "max": 0.0, "avg": 0.0, "p50": 0.0, "p95": 0.0},
    "chunk_latency_seconds": {"count": 0, "total": 0.0, "min": 0.0, "max": 0.0, "avg": 0.0, "p50": 0.0, "p95": 0.0},
    "embed_latency_seconds": {"count": 0, "total": 0.0, "min": 0.0, "max": 0.0, "avg": 0.0, "p50": 0.0, "p95": 0.0},
    "store_latency_seconds": {"count": 0, "total": 0.0, "min": 0.0, "max": 0.0, "avg": 0.0, "p50": 0.0, "p95": 0.0},
    "query_latency_seconds": {"count": 0, "total": 0.0, "min": 0.0, "max": 0.0, "avg": 0.0, "p50": 0.0, "p95": 0.0}
  }
}
```

- **Counters:** files processed/succeeded/failed/skipped and chunks
  created/written/updated/skipped, recorded by `IngestionPipeline` and
  `EmbeddingPipeline`.
- **Histograms:** load, chunk, embed, store and query latencies in seconds with
  count/total/min/max/avg/p50/p95.
- **Security:** `/metrics` is not a public health route. When `API_KEY` is
  configured it requires `X-API-Key` or a Bearer token, and it consumes rate
  limit quota like every other non-health endpoint (401 without a key, 429 when
  the quota is exhausted). Swagger/OpenAPI includes `MetricsResponse` and
  `HistogramStatsResponse`.
- **Limits:** the registry is in-process and resets on restart, and the current
  deployment runs a single API worker. Histogram observations are stored in
  memory for exact percentiles; this is a local observability endpoint, not a
  long-term time-series store. Prometheus scraping/Grafana dashboards and
  multi-worker aggregation remain future operational work.

Example:

```bash
curl -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/metrics
```

---

## Local measured baseline (model-free harness, 2026-12-16)

**Environment:** Windows 11 (`Windows-11-10.0.26300-SP0`), Python 3.15.3,
Intel64 Family 6 Model 151, single local process, no Ollama/model calls.

**Method:**

- **Query overhead:** real `GenerationService` with real `ContextAssembler`
  (character tokenizer), `GroundingGate` and `PromptTemplates`, plus a fake
  retriever (five results for grounded, none for refusal) and an instant fake
  async LLM client. 100 sequential questions measured with
  `measure_query_latency(..., clock=time.perf_counter)`.
- **Ingestion overhead:** 40 generated `.txt` files (~5 KB each), real
  `DocumentIngestionService`/loader/fixed `IngestionPipeline`/metrics, a
  deterministic in-memory fake encoder and in-memory writer. Three fresh runs
  with 400 chunks each, measured with `measure_ingestion_throughput(...)`;
  median reported.

| Workload | Samples | p50 | p95 / median | Budget | Met? |
|----------|---------|-----|--------------|--------|------|
| Grounded query orchestration (no model/LLM) | 100 | 0.15 ms | p95 0.27 ms | 5000 ms | Yes |
| Refusal query orchestration (zero LLM calls) | 100 | 0.06 ms | p95 0.17 ms | 500 ms | Yes |
| Ingestion pipeline (fake encoder/writer) | 3 x 400 chunks | - | median 10,739 chunks/s (range 8,041-11,420) | 10 chunks/s | Yes |

These numbers isolate application/offload/pipeline overhead and deliberately
exclude embedding-model inference, ChromaDB persistence and Ollama generation,
which dominate real query and ingestion latency. They do **not** replace a
full run on deployment hardware; use the helpers above with the real services
and pipeline to verify the production budgets.

---

## Verification

- **75 new Python tests** since 11.4: performance helpers and validation,
  embedding cache concurrency and single lazy model initialization, config
  mapping (`EMBEDDING_CACHE_SIZE`/`batch_size`/retries/metrics), async query
  offload, `/metrics` shape/sharing/auth/rate-limit/OpenAPI contracts, and query
  latency instrumentation on success and failure.
- Full Python suite: **2223 passed, 3 skipped** (including 30 docs-contract tests); frontend: **105 passed**.
- Scoped coverage: `performance.py`, `embedding.py`, `metrics.py`,
  `generation/service.py`, and API modules touched in 11.5 are at 100%
  (including `api/routers/metrics.py`); scoped `ruff` and `mypy` pass on touched
  files.
