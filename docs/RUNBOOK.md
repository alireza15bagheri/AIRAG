# Operations Runbook

> On-call guide for the local-first AIRAG deployment (Stage G / Phase 11).
> It covers daily checks, incident playbooks, dead-letter replay, backup and
> restore, key rotation, releases and rollback. Commands assume the repository
> root; Docker commands assume the Compose stack from
> [DEPLOYMENT.md](DEPLOYMENT.md).

---

## 1. Service map

| Component | Where | Port | Persistent data |
|-----------|-------|------|-----------------|
| AIRAG API (FastAPI/Uvicorn) | Compose service `airag` | `127.0.0.1:8000` | `chroma-data`, `uploads-data`, `dlq-data`, `hf-cache` |
| Ollama | Compose service `ollama` | `127.0.0.1:11434` | `ollama-data` |
| ChromaDB | Embedded in the API | — | `/data/chroma` |
| Job registry | API process memory | — | Lost on restart |
| Metrics registry | API process memory | — | Lost on restart |

The API intentionally runs **one worker** because the job registry is
process-local. Do not scale it horizontally without an external job store and a
shared rate limiter.

---

## 2. Quick reference

```bash
# Stack lifecycle
docker compose ps
docker compose up -d --build
docker compose restart airag
docker compose stop airag
docker compose start airag
docker compose down                 # keeps volumes
docker compose down -v              # DESTRUCTIVE: deletes all data volumes

# Health (public)
curl -fsS http://127.0.0.1:8000/healthz
curl -fsS http://127.0.0.1:8000/readyz

# Authenticated checks
curl -fsS -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/documents
curl -fsS -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/metrics

# Logs
docker compose logs -f --tail=200 airag
docker compose logs -f --tail=200 ollama
```

Set `API_KEY` in `.env` before running authenticated commands. The Compose
stack refuses to start without it.

---

## 3. Daily checks (5 minutes)

| Check | Command / signal | Healthy result |
|-------|------------------|----------------|
| Containers | `docker compose ps` | `airag` and `ollama` are `running`/`healthy` |
| Liveness | `curl -fsS .../healthz` | `{"status":"ok",...}` |
| Readiness | `curl -fsS .../readyz` | `200`, `status: ready`, all checks `ok` |
| Error logs | `docker compose logs --since=24h airag \| grep -i error` | No repeated stack traces |
| Disk | `docker system df` and host free space | Headroom for Chroma, uploads and model caches |
| Metrics | `GET /metrics` | Counters increasing; `query_latency_seconds.p95` within budget |
| DLQ | `GET /documents/dlq` | Pending sources reviewed/replayed |
| Backup | Latest archive exists and `inspect` passes | Checksums valid |

Performance budgets: grounded query p95 <= 5000 ms, refusal p95 <= 500 ms,
ingestion >= 10 chunks/s on local CPU with warm models. See
[PERFORMANCE.md](PERFORMANCE.md).

---

## 4. Start, stop and restart

### Docker Compose (recommended)

```bash
cp .env.example .env
# Set API_KEY in .env first
docker compose up -d --build
docker compose exec ollama ollama pull llama3.2:3b   # first run only
docker compose ps
```

### Local Python process

```bash
PYTHONPATH=src python -m uvicorn "src.airag.api.main:app" \
  --host 127.0.0.1 --port 8000
```

Stop with `Ctrl+C`. Restart the API after configuration changes; settings are
validated at startup.

---

## 5. Health and readiness

### `GET /healthz`

Process liveness only. A failure means Uvicorn is not serving; check container
state and logs.

### `GET /readyz`

Configuration checks, no model or network calls. `503` returns the failing
check names:

- `settings`: empty app name.
- `chroma_persist_dir`: empty path.
- `upload_dir`: path exists but is not a directory.
- `ollama_base_url`: not an `http://`/`https://` URL.

If `readyz` is 503, fix the reported setting and recreate the API. Readiness
does **not** verify that Ollama is reachable or that the embedding model is
downloaded; use a real query for that.

---

## 6. Logs and correlation IDs

- Logs are structured JSON on stderr; Docker's `json-file` driver keeps 3 x
  10 MB files for the API service.
- Every response has `X-Correlation-ID`; error responses also include
  `error.correlation_id`. Search logs for that value when debugging a request.
- Secrets and full document contents are not logged. If you suspect a leak,
  treat it as a security incident (rotate the key, purge logs/artifacts).

```bash
docker compose logs --since=1h airag | grep '"level":"ERROR"'
docker compose logs --since=1h airag | grep '<correlation-id>'
```

---

## 7. Metrics and performance

```bash
curl -fsS -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/metrics
```

| Signal | Interpretation |
|--------|----------------|
| `files_failed_total` increasing | Ingestion failures; inspect `/documents` and the DLQ |
| `chunks_skipped_total` high | Re-ingestion is reusing unchanged chunks (expected) |
| `embed_latency_seconds.p95` high | Model cold start, CPU contention or a larger batch |
| `query_latency_seconds.p95` > 5 s | Ollama slow/unavailable, context too large or CPU saturated |
| Counters reset to zero | API restarted (in-process registry) |

The registry is process-local and has no time-series history. For a longer
investigation, capture `/metrics` snapshots before and after the change and
compare them. Prometheus/Grafana is not implemented yet.

---

## 8. Incident playbooks

### 8.1 API will not start

**Symptoms:** container restarts, `docker compose ps` shows `unhealthy`, logs
contain `Invalid settings`.

1. Read the startup error; it names the field.
2. Compare `.env` with `.env.example`; complex values need JSON syntax.
3. Remember production rules: `APP_ENV=production` requires `DEBUG=false` and a
   non-empty `API_KEY` of at least 16 characters.
4. Fix the value and recreate: `docker compose up -d --force-recreate airag`.
5. Verify `/healthz`, `/readyz` and one authenticated request.

### 8.2 `readyz` returns 503

1. Read the failing check in the response.
2. Fix the setting or make `UPLOAD_DIR` a directory.
3. Recreate the API and re-check.
4. If only Ollama is down, `readyz` may still be `200`; test a real query.

### 8.3 All requests return 401

1. Confirm `API_KEY` is set in the API environment.
2. Send the same value in `X-API-Key` or `Authorization: Bearer`.
3. Remember `/docs` and `/openapi.json` are protected too.
4. If the key was rotated, update clients before revoking the old value; only
   one key is accepted at a time.

### 8.4 Requests return 429

1. Inspect `X-RateLimit-Limit`, `X-RateLimit-Remaining` and `Retry-After`.
2. Wait for the window or raise `RATE_LIMIT_REQUESTS` for legitimate load.
3. The limiter is per process and keyed by peer IP; a reverse proxy must
   normalize client headers. Do not disable it in a shared deployment.

### 8.5 Answers fail with 502/503

| Status | Likely cause | Action |
|--------|--------------|--------|
| `503` + `LLMConnectionError` | Ollama is down or the URL is wrong | `docker compose ps ollama`; check `OLLAMA_BASE_URL`; restart Ollama |
| `503` + `LLMTimeoutError` | Model too slow or timeout too low | Warm the model, raise `OLLAMA_TIMEOUT`, reduce context/top-k |
| `502` + `LLMResponseError` | Ollama returned malformed output | Check Ollama logs; retry; inspect the model |
| `503` + `EmbeddingError` | Model download/cache or encoder failure | Pre-cache weights; check `HF_HOME` and disk |
| `503` + `VectorStoreError` | Chroma unavailable/locked/corrupt | Stop writers, check `/data/chroma`, restore a backup if needed |

Pull the configured model after a fresh Ollama volume:

```bash
docker compose exec ollama ollama pull llama3.2:3b
```

### 8.6 Ingestion failures and DLQ replay

1. List jobs: `GET /documents?status=failed`.
2. Inspect the queue: `GET /documents/dlq`.
3. Fix the cause (file format, permissions, disk, model cache).
4. Replay:

```bash
curl -X POST -H "X-API-Key: $API_KEY" \
  http://127.0.0.1:8000/documents/dlq/retry
```

or from the CLI:

```bash
PYTHONPATH=src python -m src.airag.ingestion.cli ingest --retry-dlq \
  --config config/ingestion.yaml --dlq .airag-dlq.jsonl
```

Failed retries stay queued. The API only replays paths already in the queue.
If the queue is not configured, the endpoint returns `409`.

### 8.7 High query latency

1. Check `query_latency_seconds.p95` and the Ollama logs.
2. Warm the model (`ollama pull` then one query); first calls are slow.
3. Reduce `TOP_K`, `MAX_CONTEXT_TOKENS` or `OLLAMA_NUM_PREDICT`.
4. Check CPU/memory contention; the default deployment is single-worker CPU.
5. If the model is too large for the host, switch to a smaller Ollama tag.

### 8.8 Disk full or Chroma errors

1. Check host and volume usage (`docker system df`, `df -h`).
2. Remove old backups or unused images; never delete the live Chroma volume.
3. If Chroma is corrupted, stop the API and restore the latest verified backup
   (section 10).
4. `docker compose down -v` deletes all data volumes; use it only for a
   deliberate reset.

### 8.9 Suspected data loss or corruption

1. Stop the API so Chroma is not written during recovery.
2. Preserve the current volumes/directory for forensics if possible.
3. Verify the latest archive: `python -m src.airag.reliability inspect ...`.
4. Restore with `--force` into the live paths (section 10).
5. Start the API, check `/readyz`, then run a known query and verify citations.
6. Note that `/documents` is empty after a restart because the job registry is
   in-memory; it is not a data-recovery check.

---

## 9. Backup

Backups are manual and offline-consistent: stop the API (or at least ingestion
and queries) before archiving ChromaDB.

### Local paths

```bash
mkdir -p backups
PYTHONPATH=src python -m src.airag.reliability backup \
  -o backups/airag-$(date +%Y%m%d-%H%M%S).zip \
  --chroma-dir my_chroma_db \
  --checkpoint .airag-checkpoint.json \
  --dlq .airag-dlq.jsonl
```

Omit `--checkpoint` or `--dlq` when you do not use them. Add `--force` only to
replace an existing archive.

### Compose volumes

```bash
mkdir -p backups
docker compose stop airag
docker compose run --rm --no-deps -v "$PWD/backups:/backups" airag \
  python -m src.airag.reliability backup -o /backups/airag-backup.zip \
  --chroma-dir /data/chroma --dlq /data/dlq/dlq.jsonl
docker compose start airag
```

Verify every archive before relying on it:

```bash
PYTHONPATH=src python -m src.airag.reliability inspect backups/airag-backup.zip
```

The manifest records size and SHA-256 for every member. `inspect` exits non-zero
on structural, path or checksum errors.

---

## 10. Restore and restore drill

### Restore (local paths)

```bash
# Stop the API first
PYTHONPATH=src python -m src.airag.reliability restore backups/airag-backup.zip \
  --chroma-dir my_chroma_db \
  --checkpoint .airag-checkpoint.json \
  --dlq .airag-dlq.jsonl \
  --force
```

### Restore (Compose volumes)

```bash
docker compose stop airag
docker compose run --rm --no-deps -v "$PWD/backups:/backups" airag \
  python -m src.airag.reliability restore /backups/airag-backup.zip \
  --chroma-dir /data/chroma --dlq /data/dlq/dlq.jsonl --force
docker compose start airag
```

Rules:

- Every source in the bundle needs a target; partial maps are rejected.
- Files are staged and re-hashed before any target is replaced. Directory
  targets use a sibling rename with rollback; file targets use `os.replace`.
- Existing targets require `--force`.
- Archives are not encrypted; protect them and encrypt offsite copies.

### Quarterly restore drill

1. Restore to a scratch directory **without** `--force`:
   `restore <archive> --chroma-dir /tmp/airag-restore/chroma --dlq /tmp/airag-restore/dlq.jsonl`.
   Add `--checkpoint /tmp/airag-restore/checkpoint.json` when the archive
   contains a checkpoint; every source in the bundle needs a target.
2. Start a disposable API with `CHROMA_PERSIST_DIR` and `DLQ_PATH` pointing at
   the restored copies.
3. Check `/healthz`, `/readyz` and ask a known question; confirm citations.
4. Record the date, archive name and result. The automated equivalent is
   `tests/integration/test_restore_drill.py`.

---

## 11. Key rotation

Only one `API_KEY` is accepted at a time.

1. Generate a replacement: `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
2. Update `.env` or the secret store.
3. Recreate the API: `docker compose up -d --force-recreate airag`.
4. Verify `/healthz`, `/readyz` and one authenticated request with the new key.
5. Update all clients (including `frontend/.env` `VITE_API_KEY`).
6. Revoke/discard the old key and record the rotation date, never the value.

If a key leaked, rotate immediately, purge it from logs/artifacts and audit
usage. Removing it from the latest commit alone is not sufficient; history may
still contain it.

---

## 12. Release and rollback

### Release

1. Update `version` in `pyproject.toml` and add a `## [version]` section to
   `CHANGELOG.md`.
2. Validate locally:

```bash
PYTHONPATH=src python src/airag/release.py --tag v0.1.0 \
  --pyproject pyproject.toml --changelog CHANGELOG.md \
  --notes-file release-notes.md
```

3. Commit, tag and push:

```bash
git tag -a v0.1.0 -m "AIRAG v0.1.0"
git push origin master --tags
```

The release workflow validates the tag, builds the wheel/sdist, publishes the
`linux/amd64` runtime image to GHCR and creates the GitHub Release. See
[DEPLOYMENT.md](DEPLOYMENT.md#cicd-and-releases-116).

### Rollback

Choose the smallest rollback that fixes the problem.

**Application/code rollback (Compose builds locally):**

```bash
git fetch --tags
git checkout v0.1.0          # previous known-good tag
docker compose up -d --build
```

**Image rollback (GHCR):**

```bash
docker pull ghcr.io/<owner>/airag:<previous-version>
# point the airag service at that image, then:
docker compose up -d
```

**Data rollback:** stop the API and restore the last verified backup (section
10). Data and code rollbacks are independent; restore data only when the
release changed data or corruption is suspected.

After any rollback: check `/healthz`, `/readyz`, one authenticated request and
one known grounded query.

---

## 13. Disaster recovery

1. Provision a host with Docker, the repository and the `.env` values from the
   secret store.
2. Restore the latest verified backup into fresh volumes.
3. Pull the Ollama model (`docker compose exec ollama ollama pull llama3.2:3b`).
4. Start the stack and verify health, readiness, a known query and citations.
5. Rebuild the job registry is not possible (it is in-memory); accept that
   `/documents` starts empty and use the vector store/query path to verify data.

Recovery point objective: the last manual backup. Recovery time objective:
image pull + volume restore + model pull. There is no replication, scheduler or
offsite copy by default.

---

## 14. Maintenance window checklist

- [ ] Announce the window and expected impact.
- [ ] Stop ingestion and queries (or the whole API for a data backup).
- [ ] Create and `inspect` a backup.
- [ ] Apply configuration/code/image changes.
- [ ] Run migrations (none currently; Chroma schema is embedded).
- [ ] Start the API and check `/healthz`/`/readyz`.
- [ ] Run one ingestion and one grounded query with citations.
- [ ] Check `/metrics` and logs for errors.
- [ ] Record the change, version/tag, backup name and result.

---

## 15. Post-incident review

Capture:

- timeline (UTC), affected endpoints and users;
- correlation IDs and relevant log excerpts (never secrets);
- root cause and contributing factors;
- data impact and whether a restore was needed;
- detection gap and the alert/check that would catch it earlier;
- follow-up tasks with owners and dates.

Update this runbook and the contract tests in
`tests/unit/test_docs_contracts.py` when a procedure changes.

---

## 16. Known operational limitations

- Single API worker; no external job store or shared rate limiter.
- No TLS, CORS policy or antivirus scanning; keep ports on localhost or behind a
  trusted reverse proxy.
- Metrics are process-local JSON snapshots; no Prometheus/Grafana or long-term
  storage.
- Backups are manual and unencrypted; no scheduler, retention or replication.
- Authentication is one static API key; no users, JWT sessions or key overlap.
- A separate E2E suite is not implemented; CI runs unit, integration and
  security tests with the coverage gate.
- `/documents` and `/metrics` reset on restart because both registries are
  in-memory.
