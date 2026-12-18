# Deployment Guide

> Container baseline for AIRAG (Stage G / steps 11.1-11.7). The compose stack
> is a local, production-like deployment with API-key authentication, a
> per-process rate limit, upload content validation, operational metrics, a
> manual backup/restore procedure and tag-driven CI releases. It is **not**
> hardened for public exposure yet because there is no TLS or CORS policy.

---

## Artifacts

| File | Purpose |
|------|---------|
| `Dockerfile` | Three-stage build: `builder` → `test` → `runtime` |
| `docker-compose.yml` | API + Ollama + persistent Chroma/uploads/model-cache volumes |
| `.dockerignore` | Keeps secrets, local data, caches and frontend build output out of the image |
| `requirements-dev.txt` | Pinned pytest tooling used by the `test` stage |
| `.github/workflows/ci.yml` | Push/PR CI: ruff, mypy, full pytest + 85% coverage gate, frontend test/build/lint |
| `.github/workflows/release.yml` | Tag-driven release: metadata validation, wheel/sdist, GHCR image and GitHub Release |
| `CHANGELOG.md` | Versioned release notes validated by the release workflow |
| `src/airag/release.py` | Stdlib-only tag/version/changelog validation CLI used by the release workflow |

### Image stages

1. **builder** - `python:3.12-slim`, creates `/opt/venv`, installs the CPU-only
   PyTorch wheel first, then the pinned `requirements.txt`. Build compilers stay
   in this stage.
2. **test** - extends `builder`, installs `requirements-dev.txt`, copies the
   repository, sets `PYTHONPATH=/app/src` and runs `python -m pytest -q`. The
   suite is model-free (no Ollama, no model downloads).
3. **runtime** - fresh `python:3.12-slim` with `libgomp1`, only the virtualenv
   and application sources. Runs as the non-root `airag` user (UID/GID 10001),
   exposes port 8000 and has a `/healthz` `HEALTHCHECK`.

The image pins **Python 3.12** although the development environment runs 3.15:
the pinned ML stack has stable manylinux wheels for 3.12, while 3.15 has no
`onnxruntime` wheel (see ADR-003). The application itself supports Python 3.10+.

---

## Prerequisites

- Docker Engine 24+ (Docker Desktop on Windows/macOS)
- Docker Compose v2.24+ (for optional `env_file` support)
- About 6 GB of free disk space for the image and model caches
- Internet access for the first build (PyPI/CPU PyTorch wheels) and first
  embedding-model download

---

## Quick start

```bash
cp .env.example .env
# Generate an API key and set API_KEY in .env; Compose refuses to start without it
python -c "import secrets; print(secrets.token_urlsafe(32))"
docker compose up -d --build

# Pull the generation model into the Ollama volume (first run only)
docker compose exec ollama ollama pull llama3.2:3b

# Health checks are public; other routes require the key
curl http://127.0.0.1:8000/healthz
curl http://127.0.0.1:8000/readyz
curl -H "X-API-Key: <your-key>" http://127.0.0.1:8000/documents
```

Swagger UI: <http://127.0.0.1:8000/docs>

The first ingestion also downloads the embedding model into the `hf-cache`
volume; later restarts reuse it.

### Build only

```bash
# Run the complete model-free test suite inside the image
docker build --target test -t airag:test .

# Build the deployable image
docker build --target runtime -t airag:runtime .
```

### Useful commands

```bash
docker compose ps
docker compose logs -f airag
docker compose logs -f ollama
docker compose restart airag
docker compose down                 # keeps named volumes
docker compose down -v              # deletes all named volumes (Chroma, uploads, DLQ, model caches)
```

---

## Configuration

Compose layers configuration in this order (highest priority first):

1. `environment:` entries in `docker-compose.yml` - container paths, the
   internal `http://ollama:11434` URL and production flags.
2. Optional `.env` file - any other setting from `.env.example` (retrieval
   strategy, chunking, thresholds, model names, ...).
3. `Settings` defaults inside the application.

`OLLAMA_BASE_URL` is intentionally fixed to the compose service DNS name; do
not point it at `localhost` from inside the API container. Set
`AIRAG_HOST_PORT` or `OLLAMA_HOST_PORT` in `.env` to change the host ports.

### Startup validation

`Settings` is a `pydantic-settings` model, and every setting is validated when
the process starts. A bad `.env` or process variable stops the API with a
field-specific error instead of failing on the first request:

- ports must be in `1..65535`; upload and chunk sizes must be positive;
- `chunk_overlap` must be smaller than `chunk_size`;
- `parent_chunk_size` must exceed `chunk_size` for `parent_child` chunking;
- retrieval, chunking, distance and Ollama mode values must be supported;
- hybrid weights cannot both be zero; similarity and sampling values are
  range-checked;
- `ollama_base_url` must be an `http://` or `https://` URL;
- rate-limit requests and window values must be positive;
- embedding retries must be a non-negative integer and both backoff delays
  must be finite and non-negative (`EMBEDDING_MAX_RETRIES`,
  `EMBEDDING_RETRY_BACKOFF`, `EMBEDDING_MAX_RETRY_BACKOFF`);
- `APP_ENV=production` requires `DEBUG=false` and a non-empty `API_KEY` of at
  least 16 characters; keys cannot contain whitespace or control characters.

Complex `.env` values use JSON syntax, for example
`ALLOWED_EXTENSIONS=["pdf", "docx", "md", "txt"]` and
`QUERY_EXPANSION={"faq": "frequently asked questions"}`.
`ALLOWED_EXTENSIONS` also accepts a comma-separated list
(`pdf,docx,md,txt`). The committed `.env.example` is tested to load as-is;
copy it and edit locally.

### Secrets and rotation

AIRAG needs an **API key in production**: it is compared in constant time,
never logged, and required on every route except `/healthz` and `/readyz`.
Development and test may leave `API_KEY` unset to disable authentication.
Clients send `X-API-Key: <key>` (or `Authorization: Bearer <key>`), and the
frontend can read the same value from `VITE_API_KEY`. Ollama is reached on the
private Compose network or localhost, and ChromaDB is an embedded local store;
neither needs credentials. `SECRET_KEY` remains reserved for future token
sessions.

| Credential | Current use | Storage | Rotation |
|------------|-------------|---------|----------|
| `API_KEY` | Required for production API access; optional in development | Local `.env` or orchestrator secret store; never committed | Issue a replacement, update `.env` and clients, recreate the API, verify, then discard the old key |
| `SECRET_KEY` | Reserved for future token sessions; inactive | None committed | Not applicable yet |
| `HF_TOKEN` | Optional, only for gated Hugging Face models | Local `.env` or orchestrator secret store | Revoke the old token at Hugging Face, issue a new one, update `.env`, restart |
| Ollama / ChromaDB | No credentials | N/A | N/A |

Rules:

- Copy `.env.example` to `.env`; `.gitignore` excludes `.env` and every
  `.env.*` variant except `.env.example`, and `.dockerignore` keeps them out of
  the image build context.
- Never put credentials in `docker-compose.yml`, the `Dockerfile`, image
  layers, committed config files or shell history. Use a secret store or the
  optional local `.env` only.
- To rotate a credential: issue the replacement at the provider, update `.env`
  or the secret store, recreate the API (`docker compose up -d --force-recreate
  airag`), verify `/healthz`, `/readyz` and one authenticated request, then
  revoke the old credential. Only one `API_KEY` is accepted at a time, so
  rotating it immediately invalidates clients that still use the old value.
  Record the rotation date, never the secret value.
- If a secret is committed or logged: revoke it immediately, rotate it, purge
  it from Git history with a tool such as `git filter-repo`, force-push with
  coordination, and audit provider usage. Removing it from the latest commit
  alone is not enough.

### Volumes

| Volume | Mount | Contents |
|--------|------|----------|
| `chroma-data` | `/data/chroma` | ChromaDB collection |
| `uploads-data` | `/data/uploads` | Uploaded source documents |
| `dlq-data` | `/data/dlq` | JSONL dead letter queue |
| `hf-cache` | `/home/airag/.cache/huggingface` | Embedding model cache |
| `ollama-data` | `/root/.ollama` | Ollama models |

Volumes are populated from the image with `airag` ownership on first use. If
you replace them with bind mounts, `chown` the host directory to UID/GID 10001
first.

### Security posture (11.3)

- Both published ports bind to `127.0.0.1`, not all interfaces.
- The API drops all Linux capabilities and runs as UID 10001; both services
  enable `no-new-privileges`.
- No secrets are baked into the image; `.env` and `.env.*` are excluded by
  `.dockerignore` (only `.env.example` is kept).
- API-key authentication covers every route except the two health probes,
  including `/docs` and `/openapi.json`; rejected requests receive a 401 with
  `WWW-Authenticate`. Compose requires `API_KEY`, so a missing production key
  fails fast instead of silently exposing the API.
- A fixed-window limiter caps each client IP per process (120 requests per 60
  seconds by default) and returns 429 with `Retry-After` and
  `X-RateLimit-*` headers; health probes do not consume quota.
- Uploads are extension-allowlisted, size-capped, streamed, content-checked
  against PDF/DOCX/plain-text signatures and removed when validation fails.
  Deletion resolves stored paths and refuses anything outside `upload_dir`.
- There is still no TLS, CORS policy, shared multi-worker limiter or antivirus
  scanning. Keep the API on localhost or behind a trusted reverse proxy.

---

## Performance and metrics (11.5)

- **Embedding tuning:** `EMBEDDING_BATCH_SIZE` (default `32`) and
  `EMBEDDING_CACHE_SIZE` (default `1024`; `0` disables caching) flow from
  `.env` through `Settings` into `IngestionConfig` and both ingestion and query
  embedding services. The cache is thread-safe because query preparation runs
  in worker threads.
- **Async query path:** `POST /query` offloads synchronous retrieval, query
  embedding, context assembly and grounding to a worker thread via
  `asyncio.to_thread`, keeping the event loop responsive for concurrent
  requests. The grounding gate still runs before any prompt/LLM work, so
  refusals make zero LLM calls.
- **Metrics:** `GET /metrics` returns the app-wide JSON snapshot of ingestion
  counters (files/chunks) and latency histograms (`load`, `chunk`, `embed`,
  `store`, `query`) with p50/p95 in seconds. It is protected by `API_KEY` and
  the rate limiter like every other non-health route:

  ```bash
  curl -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/metrics
  ```

  The registry is in-process, resets on restart and is shared by the single API
  worker; histogram samples are kept in memory for exact percentiles.
- **Budgets:** grounded query p95 <= 5000 ms, refusal p95 <= 500 ms and
  ingestion >= 10 chunks/s on local CPU with warm models. Measurement helpers,
  local model-free baseline and caveats live in
  [docs/PERFORMANCE.md](PERFORMANCE.md). Validate the budgets with the real
  embedding model and Ollama on the deployment hardware.

---

## CI/CD and releases (11.6)

### Continuous integration

`.github/workflows/ci.yml` runs on pushes to `master`, pull requests and
manual dispatch with `contents: read` permissions and concurrency cancellation:

- **Backend (Python 3.12):** installs the CPU-only PyTorch wheel and pinned
  `requirements-dev.txt`, then runs `ruff check src/airag tests`,
  `mypy airag` from `src/`, and the full model-free suite with
  `--cov=src.airag --cov-fail-under=85`. The coverage XML is uploaded as an
  artifact even when the job fails.
- **Frontend (Node 22):** runs `npm ci`, `npm test`, `npm run build` and
  `npm run lint` in `frontend/`.

Python 3.12 matches the container image; the application still targets Python
3.10+ syntax via ruff/mypy configuration.

### Tagged releases

`.github/workflows/release.yml` triggers on `v*.*.*` tags (or a manual
dispatch of an existing tag):

1. `src/airag/release.py` checks that the tag is exactly `v` + the
   `[project].version` in `pyproject.toml` and extracts the non-empty
   `## [version]` section from `CHANGELOG.md` into `release-notes.md`.
2. `python -m build` produces the wheel and source distribution.
3. The runtime image is built and pushed to
   `ghcr.io/<github-owner>/airag` with semver (`X.Y.Z`, `X.Y`), SHA and
   `latest` tags where applicable. Only `linux/amd64` is published.
4. `gh release create` (or `gh release edit` plus `gh release upload` on a
   rerun) creates the GitHub Release with the changelog notes and `dist/*`
   assets.

The workflow uses the repository-scoped `GITHUB_TOKEN` only; no additional
secrets are required. To cut a release:

```bash
# 1. Update version in pyproject.toml and CHANGELOG.md, validate locally
PYTHONPATH=src python src/airag/release.py --tag v0.1.0 \
  --pyproject pyproject.toml --changelog CHANGELOG.md --notes-file release-notes.md
# 2. Commit the release metadata and push an annotated tag
git tag -a v0.1.0 -m "AIRAG v0.1.0"
git push origin master --tags
```

`docker-compose.yml` remains the local deployment path; the published GHCR
image can be used by replacing the `build:` block with `image: ghcr.io/<owner>/airag:<version>`
or pulling it directly. The release workflow is validated by static workflow
tests in this environment; the GitHub-hosted release itself runs only after a
tag is pushed to GitHub.

---

## Backup and restore (11.4)

`src/airag/reliability` creates a portable zip bundle with a versioned
`manifest.json`. Every archived file records its size and SHA-256, so a restore
can reject truncated, corrupted or structurally unsafe archives before touching
live data. The bundle can contain the ChromaDB directory, an ingestion
checkpoint file and the JSONL dead letter queue.

Create the backup while the API is stopped (or at least not ingesting or
answering queries) so ChromaDB's files are consistent. Local workflow:

```bash
# Back up ChromaDB and the DLQ; add --checkpoint when using CLI checkpoints
PYTHONPATH=src python -m src.airag.reliability backup \
  -o backups/airag-backup.zip \
  --chroma-dir my_chroma_db --dlq .airag-dlq.jsonl

# Verify the manifest, sizes and every checksum without extracting
PYTHONPATH=src python -m src.airag.reliability inspect backups/airag-backup.zip

# Restore into the live paths; --force replaces existing targets
PYTHONPATH=src python -m src.airag.reliability restore backups/airag-backup.zip \
  --chroma-dir my_chroma_db --dlq .airag-dlq.jsonl --force
```

Compose workflow with named volumes:

```bash
mkdir -p backups
docker compose stop airag
docker compose run --rm --no-deps -v "$PWD/backups:/backups" airag \
  python -m src.airag.reliability backup -o /backups/airag-backup.zip \
  --chroma-dir /data/chroma --dlq /data/dlq/dlq.jsonl
docker compose start airag

# Restore (stop the API first, then restart after a successful restore)
docker compose stop airag
docker compose run --rm --no-deps -v "$PWD/backups:/backups" airag \
  python -m src.airag.reliability restore /backups/airag-backup.zip \
  --chroma-dir /data/chroma --dlq /data/dlq/dlq.jsonl --force
docker compose start airag
```

Rules and notes:

- Restore requires a target for **every** source in the bundle; partial target
  maps are rejected so a typo cannot silently skip the checkpoint or DLQ.
- All files are staged and re-hashed before any target is replaced. Directory
  targets are swapped through a sibling rename with rollback if the install
  fails; file targets use `os.replace`. Existing targets require `--force`.
- `inspect`/`restore` exit 1 on manifest, checksum or unsafe-path errors. The
  CLI rejects duplicate, directory and symlink archive members and source
  destinations inside a backed-up directory.
- Backups are not encrypted. Protect the archive and use filesystem or object
  storage encryption for offsite copies.
- Run a restore drill by restoring to a scratch path (omit `--force`) and
  starting a disposable API instance with `CHROMA_PERSIST_DIR` and `DLQ_PATH`
  pointing at the restored copies. The automated equivalent runs in
  `tests/integration/test_restore_drill.py` on every full test suite.
- There is no scheduler, retention policy or offsite replication; schedule
  backups and test a restore on a regular cadence before relying on them.

---

## Documentation and runbooks (11.7)

The deployment procedures in this guide are complemented by:

| Document | Use it for |
|----------|------------|
| [RUNBOOK.md](RUNBOOK.md) | Daily checks, incident playbooks, DLQ replay, key rotation, backup/restore drills, rollback and disaster recovery |
| [INGESTION.md](INGESTION.md) | Loader/chunker/embedding configuration, CLI reference, checkpoints and DLQ troubleshooting |
| [API.md](API.md) | Endpoint contracts, auth/rate-limit behavior, error envelope and request/response examples |
| [PERFORMANCE.md](PERFORMANCE.md) | Latency/throughput budgets and the `/metrics` snapshot format |
| [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) | Chronological delivery record and validation baselines |
| [DECISIONS.md](DECISIONS.md) | Accepted ADRs and deferred decisions |
| [CHANGELOG.md](../CHANGELOG.md) | Release notes validated by the release workflow |

The docs are verified by `tests/unit/test_docs_contracts.py` (routes, CLI
options, configuration fields, ADR index, links and status), so update the
relevant page and its contract when a procedure or interface changes.

---

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `airag` restarts or is unhealthy | `docker compose logs airag`; verify `/healthz` and that `/data` is writable |
| Answers fail with an Ollama error | Pull the configured model: `docker compose exec ollama ollama pull llama3.2:3b` |
| `readyz` returns 503 | Check the JSON checks array; usually an empty app/chroma setting or a bad upload path |
| Port already allocated | Set `AIRAG_HOST_PORT` / `OLLAMA_HOST_PORT` in `.env` and re-run `docker compose up -d` |
| Build is slow or runs out of disk | The ML wheels are large; prune unused images/volumes and rebuild with `--no-cache` only when necessary |
| Permission denied under `/data` | Use the named volumes, or chown bind mounts to `10001:10001` |
| Model download repeats after `down -v` | `down -v` deletes the `hf-cache` and `ollama-data` volumes by design |

---

## Known deployment limitations

- The ingestion job registry is process-local, so the API intentionally runs
  with a single worker. Multi-worker support needs an external job store.
- Backups (11.4) are manual: there is no scheduler, retention policy,
  encryption or offsite replication. Stop the API (or at least ingestion and
  queries) before archiving ChromaDB, and run a restore drill periodically. The
  restore CLI replaces existing targets only with `--force`.
- Authentication is a single static API key (no user accounts, JWT sessions or
  key overlap during rotation), and the rate limiter is process-local and keyed
  by peer IP. Multi-worker or public deployments need a shared limiter and a
  trusted proxy that strips spoofed forwarding headers.
- Upload validation checks format signatures and text/binary heuristics; it is
  not a malware scanner. There is no TLS or CORS policy yet. Configuration and
  secret hygiene are handled by Phase 11.2.
- Performance targets (11.5) are local CPU budgets and the recorded baseline is
  a model-free overhead harness, not a full model/Ollama benchmark. Metrics are
  process-local JSON snapshots with in-memory histogram samples; Prometheus
  scraping/Grafana dashboards and multi-worker aggregation are not implemented
  yet. See [docs/PERFORMANCE.md](PERFORMANCE.md).
- The frontend is still run separately with Vite (`cd frontend && npm run dev`);
  the container serves the API only.
- The release workflow publishes a `linux/amd64` runtime image to GHCR only
  for `vX.Y.Z` tags that match `pyproject.toml` and `CHANGELOG.md`; multi-arch
  manifests and automated dependency updates are not implemented yet. CI/CD
  workflow behavior is covered by static tests, not by a live GitHub Actions
  run in the development environment.
