# AIRAG production container (step 11.1).
#
# Stages:
#   builder - creates a virtualenv and installs the pinned runtime dependencies
#   test    - installs test tooling and runs the model-free test suite
#   runtime - minimal, non-root image used by docker-compose.yml
#
# Build the application image (default target):
#   docker build -t airag:local .
# Run the test stage during a build:
#   docker build --target test -t airag:test .
#
# The dev environment runs Python 3.15; the image pins 3.12 because the pinned
# ML stack has stable manylinux wheels for 3.12 (the application supports 3.10+).

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder

ARG TORCH_VERSION=2.15.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Compilers are only needed while wheels are assembled; they never reach runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt ./
# Install the CPU-only torch wheel first (it is much smaller than the default
# CUDA-enabled PyPI wheel). The pinned requirements.txt then reuses it.
RUN pip install --upgrade pip setuptools wheel \
    && pip install --extra-index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}" \
    && pip install -r requirements.txt

FROM builder AS test

COPY requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

ENV PYTHONPATH=/app/src
COPY . .
RUN python -m pytest -q

FROM python:${PYTHON_VERSION}-slim AS runtime

LABEL org.opencontainers.image.title="AIRAG" \
      org.opencontainers.image.description="Local-first RAG API with grounded citations" \
      org.opencontainers.image.source="https://github.com/alireza15bagheri/AIRAG" \
      org.opencontainers.image.licenses="MIT"

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HOME=/home/airag \
    HF_HOME=/home/airag/.cache/huggingface \
    PATH="/opt/venv/bin:$PATH"

# libgomp is required by the CPU torch build. Runtime keeps no compilers.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 airag \
    && useradd --uid 10001 --gid airag --create-home --home-dir /home/airag \
        --shell /usr/sbin/nologin airag \
    && mkdir -p /app /data/chroma /data/uploads /data/dlq \
        /home/airag/.cache/huggingface \
    && touch /data/chroma/.keep /data/uploads/.keep /data/dlq/.keep \
        /home/airag/.cache/huggingface/.keep \
    && chown -R airag:airag /app /data /home/airag

COPY --from=builder --chown=airag:airag /opt/venv /opt/venv

WORKDIR /app
COPY --chown=airag:airag src ./src
COPY --chown=airag:airag config ./config
COPY --chown=airag:airag pyproject.toml README.md ./

USER airag

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/healthz', timeout=3)"]

STOPSIGNAL SIGTERM

# A single worker is intentional: the ingestion job registry is process-local.
CMD ["sh", "-c", "exec python -m uvicorn src.airag.api.main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --workers 1"]
