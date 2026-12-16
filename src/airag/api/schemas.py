"""Pydantic schemas for the Stage D API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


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


class HistogramStatsResponse(BaseModel):
    """Summary statistics for one latency histogram, in seconds (step 11.5)."""

    count: int
    total: float
    min: float
    max: float
    avg: float
    p50: float
    p95: float


class MetricsResponse(BaseModel):
    """In-process counters and latency histograms returned by ``GET /metrics``."""

    counters: dict[str, int] = Field(default_factory=dict)
    histograms: dict[str, HistogramStatsResponse] = Field(default_factory=dict)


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


class FileResultResponse(BaseModel):
    """One file's outcome in a dead letter queue replay (step 11.4)."""

    source: str
    success: bool
    chunks: int = 0
    written: int = 0
    updated: int = 0
    skipped: int = 0
    resumed: bool = False
    error: str | None = None


class DLQReplayResponse(BaseModel):
    """Outcome of replaying pending dead letter queue sources (step 11.4)."""

    replayed: int = 0
    succeeded: int = 0
    failed: int = 0
    resumed: int = 0
    pending_sources: list[str] = Field(default_factory=list)
    results: list[FileResultResponse] = Field(default_factory=list)


class DeleteDocumentResponse(BaseModel):
    """Outcome of deleting an uploaded document and its derived data."""

    job_id: str
    deleted: bool
    file_removed: bool
    vectors_deleted: int = 0
    dlq_entries_removed: int = 0


class QueryRequest(BaseModel):
    """Body of ``POST /query`` (step 8.4).

    Retrieval and LLM overrides are optional; when omitted the retriever's and
    client's configured defaults apply.
    """

    question: str = Field(min_length=1, description="Natural-language question.")
    top_k: int | None = Field(default=None, ge=1, description="Retrieval result cap.")
    score_threshold: float | None = Field(
        default=None, description="Minimum retrieval similarity score."
    )
    where: dict[str, Any] | None = Field(
        default=None, description="Optional ChromaDB metadata filter."
    )
    options: dict[str, Any] | None = Field(
        default=None, description="Optional LLM sampling overrides."
    )

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("question must not be blank")
        return clean


class CitationResponse(BaseModel):
    """One citation parsed from the generated answer."""

    source: str
    page: int | None = None


class RetrievalScoreResponse(BaseModel):
    """Retrieval result with its similarity score and passage text.

    ``text`` was added in step 9.3 so the chat UI can open the exact passage
    behind a citation; it is additive and defaults to an empty string.
    """

    chunk_id: str
    source: str = ""
    page: int | None = None
    score: float
    text: str = ""


class QueryResponse(BaseModel):
    """Grounded answer plus citations and retrieval scores (step 8.4)."""

    question: str
    answer: str
    citations: list[CitationResponse] = Field(default_factory=list)
    refused: bool = False
    reason: str
    best_score: float | None = None
    results: list[RetrievalScoreResponse] = Field(default_factory=list)
    model: str | None = None


class ErrorResponse(BaseModel):
    """Stable error envelope for API failures."""

    error: dict[str, Any]
