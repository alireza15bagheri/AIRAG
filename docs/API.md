# HTTP API Reference

> AIRAG REST API (Stage D / Phase 8, hardened in Phase 11). The FastAPI app
> exposes ingestion, document/job management, grounded question answering and
> operational metrics. This page is the human-readable contract; the generated
> OpenAPI schema at `/openapi.json` and Swagger UI at `/docs` are authoritative
> for exact field types.

---

## Base URL and content types

| Item | Value |
|------|-------|
| Default local URL | `http://127.0.0.1:8000` |
| JSON content type | `application/json` |
| Upload content type | `multipart/form-data` with one `file` field |
| OpenAPI | `/openapi.json` |
| Swagger UI | `/docs` |
| API version | `0.1.0` (from the app factory) |

Start the API locally:

```bash
PYTHONPATH=src python -m uvicorn "src.airag.api.main:app" \
  --host 127.0.0.1 --port 8000 --reload
```

The container stack listens on port `8000` inside the network and binds to
`127.0.0.1` on the host by default; see [DEPLOYMENT.md](DEPLOYMENT.md).

---

## Authentication

When `API_KEY` is set, every route except `GET /healthz` and `GET /readyz`
requires the key, including `/docs`, `/openapi.json` and `/metrics`.

```http
X-API-Key: <key>
```

or

```http
Authorization: Bearer <key>
```

- Keys are compared in constant time and never logged.
- Missing/invalid credentials return `401` with a `WWW-Authenticate:
  ApiKey realm="airag"` header and the shared error envelope.
- `APP_ENV=production` refuses to start without a key of at least 16
  characters. Development and test may leave it unset to disable auth.
- The React frontend reads `VITE_API_KEY` and sends `X-API-Key`.

```bash
curl -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/documents
```

---

## Rate limiting

A fixed-window limiter caps requests per client IP **per process**. Defaults are
120 requests per 60 seconds (`RATE_LIMIT_REQUESTS`,
`RATE_LIMIT_WINDOW_SECONDS`).

- Every non-health request consumes quota, including failed authentication.
- Health probes bypass the limiter.
- Responses include `X-RateLimit-Limit` and `X-RateLimit-Remaining`.
- An exhausted quota returns `429` with `Retry-After` and the error envelope.
- The limiter is process-local; multi-worker deployments need a shared counter
  or a reverse proxy.

---

## Correlation IDs

Every response carries `X-Correlation-ID`. If the client sends one, it is
preserved; otherwise the server generates one. Domain and unexpected errors
include the same value in `error.correlation_id`, which makes log correlation
possible without exposing internal details.

---

## Error envelope

All failures use one JSON shape:

```json
{
  "error": {
    "type": "UnsupportedFormatError",
    "message": "Unsupported file type 'exe'; allowed: docx, md, pdf, txt",
    "status_code": 422,
    "correlation_id": "4f2c1d9e8a7b4c3d9e2f1a0b7c6d5e4f"
  }
}
```

| Status | Typical cause |
|--------|---------------|
| `400` | Unsupported mode or a load error that is not a format rejection |
| `401` | Missing or invalid API key |
| `404` | Unknown job ID or resource |
| `409` | Deleting an active job, or DLQ replay without a configured queue |
| `422` | Request validation, upload extension/content/size rejection |
| `429` | Rate limit exhausted |
| `500` | Chunking, pipeline, backup or unexpected server error |
| `502` | Ollama returned an invalid response |
| `503` | Ollama unavailable/timeout, generation, embedding or vector-store failure |

FastAPI request-validation errors are normalized into the same envelope with
`type: "RequestValidationError"`; framework HTTP errors use
`type: "HTTPException"`.

Exception-to-status mapping (most specific first):

| Exception | Status |
|-----------|--------|
| `ResourceNotFoundError` | `404` |
| `AuthenticationError` | `401` |
| `ConflictError` | `409` |
| `RateLimitExceededError` | `429` |
| `ValidationError`, `UnsupportedFormatError` | `422` |
| `UnsupportedModeError`, `LoadError` | `400` |
| `LLMTimeoutError`, `LLMConnectionError`, `GenerationError`, `VectorStoreError`, `EmbeddingError` | `503` |
| `LLMResponseError` | `502` |
| `ChunkError`, `PipelineError`, `BackupError`, `APIError`, `IngestionError` | `500` |

---

## Route index

| Method | Path | Auth | Purpose |
|--------|------|------|---------|
| GET | `/healthz` | Public | Liveness probe |
| GET | `/readyz` | Public | Readiness probe (configuration checks, `503` when not ready) |
| POST | `/documents` | Required | Upload one document for background ingestion (`202`) |
| GET | `/documents` | Required | List upload jobs, newest first |
| GET | `/documents/dlq` | Required | Inspect the JSONL dead-letter queue |
| POST | `/documents/dlq/retry` | Required | Replay pending dead-letter sources |
| DELETE | `/documents/{job_id}` | Required | Delete a terminal upload, vectors and DLQ entries |
| GET | `/jobs/{job_id}` | Required | Read one ingestion job |
| POST | `/query` | Required | Ask a grounded question |
| GET | `/metrics` | Required | Read in-process counters and latency histograms |

`/docs`, `/docs/oauth2-redirect`, `/redoc` and `/openapi.json` are generated by
FastAPI and are also protected when a key is configured.

---

## Health and readiness

### `GET /healthz`

Liveness only: the process is running and can serve HTTP.

```json
{
  "status": "ok",
  "app": "AIRAG",
  "version": "0.1.0"
}
```

### `GET /readyz`

Cheap configuration checks, no model or network calls. Returns `200` when all
checks pass and `503` with `status: "not_ready"` otherwise.

```json
{
  "status": "ready",
  "checks": [
    {"name": "settings", "ok": true, "detail": null},
    {"name": "chroma_persist_dir", "ok": true, "detail": null},
    {"name": "upload_dir", "ok": true, "detail": null},
    {"name": "ollama_base_url", "ok": true, "detail": null}
  ]
}
```

---

## Documents

### `POST /documents`

Upload one file as `multipart/form-data` with the field name `file`. The API
streams it to `UPLOAD_DIR`, validates the extension, size and content
signature, creates a job and returns `202 Accepted` immediately. Ingestion runs
as a background task.

```bash
curl -X POST http://127.0.0.1:8000/documents \
  -H "X-API-Key: $API_KEY" \
  -F "file=@docs/handbook.pdf"
```

```json
{
  "job_id": "8f14e45fceea167a5a36dedd4bea2543",
  "status": "queued",
  "filename": "handbook.pdf",
  "content_type": "application/pdf",
  "size_bytes": 184320,
  "created_at": "2026-12-18T09:00:00+00:00",
  "started_at": null,
  "finished_at": null,
  "error": null,
  "result": null
}
```

Upload rules:

- Extension must be in `ALLOWED_EXTENSIONS` (default `pdf`, `docx`, `md`, `txt`).
- Size must not exceed `MAX_FILE_SIZE_MB` (default 50 MiB).
- Content must match the format signature: PDF `%PDF-`, DOCX ZIP with
  `[Content_Types].xml`, or text that is not binary.
- Filenames are stripped of directories/control characters and stored under a
  collision-free generated name; failed validation removes the partial file.
- `422` is returned for an unsupported extension, oversized upload or failed
  content check.

### `GET /documents`

List upload jobs, newest first. The registry is process-local and resets when
the API restarts.

| Query parameter | Type | Meaning |
|-----------------|------|---------|
| `status` | string | One of `queued`, `running`, `succeeded`, `failed` |
| `limit` | integer | 1-1000, applied after filtering |

```json
{
  "documents": [
    {
      "job_id": "8f14e45fceea167a5a36dedd4bea2543",
      "status": "succeeded",
      "filename": "handbook.pdf",
      "content_type": "application/pdf",
      "size_bytes": 184320,
      "created_at": "2026-12-18T09:00:00+00:00",
      "started_at": "2026-12-18T09:00:01+00:00",
      "finished_at": "2026-12-18T09:00:08+00:00",
      "error": null,
      "result": {
        "files": 1,
        "succeeded": 1,
        "failed": 0,
        "chunks": 42,
        "written": 42,
        "updated": 0,
        "skipped": 0,
        "resumed": 0,
        "errors": []
      }
    }
  ],
  "total": 1
}
```

### `GET /jobs/{job_id}`

Return one job in the same shape. Unknown IDs return `404`.

Job lifecycle: `queued` -> `running` -> `succeeded` or `failed`. Terminal jobs
are the only ones that can be deleted. A failed job records an `error` string
and may still include a partial `result` summary.

### `DELETE /documents/{job_id}`

Delete a terminal upload. The API removes vectors by the stored `source`
metadata first, then the file, DLQ entries and job record. Active jobs return
`409` so a background task cannot recreate vectors after cleanup.

```json
{
  "job_id": "8f14e45fceea167a5a36dedd4bea2543",
  "deleted": true,
  "file_removed": true,
  "vectors_deleted": 42,
  "dlq_entries_removed": 0
}
```

Deletion refuses stored paths outside `UPLOAD_DIR`. If vector deletion fails,
the job and file stay in place so the request can be retried.

---

## Dead-letter queue

### `GET /documents/dlq`

Inspect the shared JSONL queue. `configured` is `false` when `DLQ_PATH` is
unset; the other fields are then empty.

```json
{
  "configured": true,
  "entries": [
    {
      "source": "data/uploads/8f14e45f_broken.pdf",
      "error": "LoadError: Failed to extract text",
      "error_type": "LoadError",
      "timestamp": "2026-12-18T09:01:00+00:00",
      "content_hash": "",
      "chunks": 0
    }
  ],
  "total": 1,
  "pending_sources": ["data/uploads/8f14e45f_broken.pdf"]
}
```

### `POST /documents/dlq/retry`

Re-ingest every pending source. This is a synchronous operator action, so the
response contains per-file outcomes. Only paths already recorded in the queue
are replayed; failed retries stay queued. Returns `409` when `DLQ_PATH` is not
configured.

```json
{
  "replayed": 1,
  "succeeded": 1,
  "failed": 0,
  "resumed": 0,
  "pending_sources": [],
  "results": [
    {
      "source": "data/uploads/8f14e45f_broken.pdf",
      "success": true,
      "chunks": 12,
      "written": 12,
      "updated": 0,
      "skipped": 0,
      "resumed": false,
      "error": null
    }
  ]
}
```

---

## Grounded query

### `POST /query`

Retrieve, assemble a token-budgeted context, run the grounding gate, and call
Ollama only when the context is sufficient. Refusals are a normal `200` response
with `refused: true` and make **zero LLM calls**.

Request fields:

| Field | Type | Required | Meaning |
|-------|------|----------|---------|
| `question` | string | Yes | Natural-language question; blank values are rejected |
| `top_k` | integer >= 1 | No | Retrieval cap; defaults to the retriever setting |
| `score_threshold` | number | No | Minimum similarity score |
| `where` | object | No | ChromaDB metadata filter |
| `options` | object | No | Ollama sampling overrides (for example `temperature`) |

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"question": "What chunking strategies are available?", "top_k": 5}'
```

Grounded response:

```json
{
  "question": "What chunking strategies are available?",
  "answer": "AIRAG supports fixed, sentence-aware, semantic and parent-child chunking [handbook.pdf, 3].",
  "citations": [
    {"source": "handbook.pdf", "page": 3}
  ],
  "refused": false,
  "reason": "grounded",
  "best_score": 0.82,
  "results": [
    {
      "chunk_id": "4b2a...:7",
      "source": "handbook.pdf",
      "page": 3,
      "score": 0.82,
      "text": "Chunking strategies include ..."
    }
  ],
  "model": "llama3.2:3b"
}
```

Refusal response:

```json
{
  "question": "What is the airspeed velocity of an unladen swallow?",
  "answer": "I don't know based on the provided context.",
  "citations": [],
  "refused": true,
  "reason": "no_results",
  "best_score": null,
  "results": [],
  "model": null
}
```

`reason` is one of:

| Reason | Meaning |
|--------|---------|
| `grounded` | Context passed the gate and the LLM was called |
| `no_results` | Retrieval returned nothing |
| `below_threshold` | Best score was below the grounding threshold |
| `empty_context` | The assembled context was empty after deduplication/budgeting |

Citations are parsed from `[source, page]` markers in the answer. The `results`
array is additive provenance for the UI; it is not a substitute for citations.

---

## Metrics

### `GET /metrics`

Return the app-wide in-process snapshot. Protected by the API key and rate
limiter like every non-health route.

```json
{
  "counters": {
    "files_processed_total": 12,
    "files_succeeded_total": 11,
    "files_failed_total": 1,
    "files_skipped_total": 0,
    "chunks_created_total": 840,
    "chunks_written_total": 700,
    "chunks_updated_total": 100,
    "chunks_skipped_total": 40
  },
  "histograms": {
    "load_latency_seconds": {"count": 12, "total": 1.2, "min": 0.01, "max": 0.4, "avg": 0.1, "p50": 0.08, "p95": 0.35},
    "chunk_latency_seconds": {"count": 12, "total": 0.6, "min": 0.01, "max": 0.2, "avg": 0.05, "p50": 0.04, "p95": 0.18},
    "embed_latency_seconds": {"count": 12, "total": 9.6, "min": 0.2, "max": 2.1, "avg": 0.8, "p50": 0.7, "p95": 1.9},
    "store_latency_seconds": {"count": 12, "total": 1.8, "min": 0.05, "max": 0.3, "avg": 0.15, "p50": 0.12, "p95": 0.28},
    "query_latency_seconds": {"count": 8, "total": 4.0, "min": 0.3, "max": 0.9, "avg": 0.5, "p50": 0.45, "p95": 0.85}
  }
}
```

- Latencies are seconds; percentiles are exact nearest-rank values over
  in-memory samples.
- The registry resets on restart and is shared by the single API worker.
- Prometheus/Grafana scraping and multi-worker aggregation are not implemented;
  see [PERFORMANCE.md](PERFORMANCE.md) for budgets and the baseline.

---

## OpenAPI and Swagger

- `GET /openapi.json` returns the schema used by clients and tests.
- `GET /docs` renders Swagger UI; `GET /redoc` renders ReDoc.
- When `API_KEY` is set, these routes require the same credentials. Open them
  with a browser extension or fetch the schema with `curl` first.
- The frontend contract mirrors `src/airag/api/schemas.py` in
  `frontend/src/api/types.ts`; update both when a field changes.

```bash
curl -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/openapi.json > openapi.json
```

---

## Operational notes and limits

- The job registry is process-local: jobs disappear on restart and are not
  shared across workers. The deployment intentionally runs one API worker.
- Uploads are kept on disk until deleted; there is no retention policy.
- `DELETE /documents/{job_id}` matches vectors by `source`; duplicate uploads of
  identical content can share chunk IDs.
- Authentication is a static API key (no users/JWT), and the rate limiter is
  per process. There is no TLS or CORS policy yet; keep the API on localhost or
  behind a trusted reverse proxy.
- API streaming responses are not exposed yet; `GenerationService.answer_stream()`
  exists for future use.
- API tests are deterministic and model-free: they inject fake pipelines,
  vector stores and generation services, and use `TestClient`/`httpx.ASGITransport`.
