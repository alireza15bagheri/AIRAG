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


class ErrorResponse(BaseModel):
    """Stable error envelope for API failures."""

    error: dict[str, Any]
