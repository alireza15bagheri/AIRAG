"""Operational metrics endpoint (step 11.5).

``GET /metrics`` exposes the app-wide in-process registry: ingestion counters
(files/chunks) and latency histograms (load/chunk/embed/store/query), including
p50/p95 in JSON form. Like every non-health route it is protected by the API
key middleware and rate limiter when those are enabled.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from src.airag.api.deps import get_metrics_registry
from src.airag.api.schemas import MetricsResponse

router = APIRouter(tags=["metrics"])


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    summary="Inspect in-process counters and latency histograms",
)
async def get_metrics(request: Request) -> MetricsResponse:
    """Return the current metric snapshot as JSON."""
    snapshot = get_metrics_registry(request).snapshot()
    return MetricsResponse.model_validate(snapshot)


__all__ = ["get_metrics", "router"]
