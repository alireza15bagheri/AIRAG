# Deployment Guide

> Container baseline for AIRAG (Stage G / step 11.1). The compose stack is a
> local, production-like deployment: it is **not** hardened for public exposure
> yet because the API still has no authentication, CORS policy or rate limiting.

---

## Artifacts

| File | Purpose |
|------|---------|
| `Dockerfile` | Three-stage build: `builder` → `test` → `runtime` |
| `docker-compose.yml` | API + Ollama + persistent Chroma/uploads/model-cache volumes |
| `.dockerignore` | Keeps secrets, local data, caches and frontend build output out of the image |
| `requirements-dev.txt` | Pinned pytest tooling used by the `test` stage |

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
docker compose up -d --build

# Pull the generation model into the Ollama volume (first run only)
docker compose exec ollama ollama pull llama3.2:3b

# Health checks
curl http://127.0.0.1:8000/healthz
curl http://127.0.0.1:8000/readyz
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
`AIRAIG_HOST_PORT` or `OLLAMA_HOST_PORT` in `.env` to change the host ports.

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

### Security posture

- Both published ports bind to `127.0.0.1`, not all interfaces.
- The API drops all Linux capabilities and runs as UID 10001; both services
  enable `no-new-privileges`.
- No secrets are baked into the image; `.env` is excluded by `.dockerignore`.
- The API remains a localhost development service until Phase 11.3 adds
  authentication, upload hardening and rate limiting. Do not publish it.

---

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `airag` restarts or is unhealthy | `docker compose logs airag`; verify `/healthz` and that `/data` is writable |
| Answers fail with an Ollama error | Pull the configured model: `docker compose exec ollama ollama pull llama3.2:3b` |
| `readyz` returns 503 | Check the JSON checks array; usually an empty app/chroma setting or a bad upload path |
| Port already allocated | Set `AIRAIG_HOST_PORT` / `OLLAMA_HOST_PORT` in `.env` and re-run `docker compose up -d` |
| Build is slow or runs out of disk | The ML wheels are large; prune unused images/volumes and rebuild with `--no-cache` only when necessary |
| Permission denied under `/data` | Use the named volumes, or chown bind mounts to `10001:10001` |
| Model download repeats after `down -v` | `down -v` deletes the `hf-cache` and `ollama-data` volumes by design |

---

## Known deployment limitations

- The ingestion job registry is process-local, so the API intentionally runs
  with a single worker. Multi-worker support needs an external job store.
- No backup/restore procedure or restore drill is committed yet; Phase 11.4
  adds the ChromaDB backup workflow.
- No authentication, CORS policy, rate limiting or magic-byte upload validation
  yet; Phase 11.2-11.3 own those items.
- The frontend is still run separately with Vite (`cd frontend && npm run dev`);
  the container serves the API only.
- The image is built for the host architecture; multi-arch manifests and CI
  publishing are part of Phase 11.6.
