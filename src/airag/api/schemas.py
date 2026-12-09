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


class DocumentListResponse(BaseModel):
    """List of uploaded documents (one ingestion job each)."""

    documents: list[JobResponse] = Field(default_factory=list)
    total: int = 0


class DLQEntryResponse(BaseModel):
    """One failed file from the shared dead letter queue."""

    source: str
    error: str
    error_type: str
    timestamp: str
    content_hash: str = ""
    chunks: int = 0


class DLQListResponse(BaseModel):
    """Dead letter queue contents; ``configured`` is false without a path."""

    configured: bool
    entries: list[DLQEntryResponse] = Field(default_factory=list)
    total: int = 0
    pending_sources: list[str] = Field(default_factory=list)


class DeleteDocumentResponse(BaseModel):
    """Outcome of deleting an uploaded document and its derived data."""

    job_id: str
    deleted: bool
    file_removed: bool
    vectors_deleted: int = 0
    dlq_entries_removed: int = 0


class ErrorResponse(BaseModel):
    """Stable error envelope for API failures."""

    error: dict[str, Any]
