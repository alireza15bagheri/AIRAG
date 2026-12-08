"""Pydantic schemas for the Stage D API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: str = "ok"
    app: str
    version: str


class ReadinessCheck(BaseModel):
    """One readiness dependency check."""

    name: str
    ok: bool
    detail: str | None = None


class ReadyResponse(BaseModel):
    """Readiness probe response."""

    status: str
    checks: list[ReadinessCheck] = Field(default_factory=list)


class JobResponse(BaseModel):
    """Ingestion job state returned by upload/status endpoints (8.2-8.3)."""

    job_id: str
    status: str
    filename: str
    content_type: str | None = None
    size_bytes: int = Field(ge=0)
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    """Stable error envelope for API failures."""

    error: dict[str, Any]
