"""In-memory ingestion job records for the Stage D API (step 8.2).

The upload endpoint enqueues ingestion as a Starlette background task; this
module is the small, thread-safe registry the task and future status endpoints
(8.3) share. Jobs are process-local and disappear on restart - persistence is
out of scope until the vector store/DLQ endpoints decide otherwise.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

JOB_QUEUED = "queued"
JOB_RUNNING = "running"
JOB_SUCCEEDED = "succeeded"
JOB_FAILED = "failed"
JOB_STATUSES = (JOB_QUEUED, JOB_RUNNING, JOB_SUCCEEDED, JOB_FAILED)
TERMINAL_JOB_STATUSES = (JOB_SUCCEEDED, JOB_FAILED)


def _utcnow() -> str:
    """Current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class JobRecord:
    """State of one background ingestion job.

    Attributes:
        job_id: Stable hex identifier returned to the client.
        filename: Sanitized original upload filename.
        stored_path: Server-side path of the persisted upload (not exposed).
        size_bytes: Number of bytes written to disk.
        content_type: Client-declared media type, when provided.
        status: One of ``JOB_STATUSES``.
        created_at: UTC timestamp when the upload was accepted.
        started_at: UTC timestamp when ingestion started.
        finished_at: UTC timestamp when ingestion reached a terminal state.
        error: Failure message for a failed job.
        result: Compact pipeline summary for a completed job.
    """

    job_id: str
    filename: str
    stored_path: str
    size_bytes: int
    content_type: str | None = None
    status: str = JOB_QUEUED
    created_at: str = field(default_factory=_utcnow)
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the client-visible fields (never the server-side path)."""
        return {
            "job_id": self.job_id,
            "status": self.status,
            "filename": self.filename,
            "content_type": self.content_type,
            "size_bytes": self.size_bytes,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "result": self.result,
        }


class JobStore:
    """Thread-safe in-memory registry of ingestion jobs.

    Background tasks run in a worker thread while HTTP handlers read job
    state, so every mutation and read is guarded by a lock and snapshots are
    returned as copies. The store keeps at most ``max_entries`` terminal jobs
    (oldest evicted first on insert); running/queued jobs are never evicted.
    """

    def __init__(self, max_entries: int = 1000) -> None:
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or max_entries <= 0
        ):
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = max_entries
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.Lock()

    def create(
        self,
        *,
        filename: str,
        stored_path: str,
        size_bytes: int,
        content_type: str | None = None,
    ) -> JobRecord:
        """Register a queued job and return its snapshot."""
        record = JobRecord(
            job_id=uuid.uuid4().hex,
            filename=filename,
            stored_path=stored_path,
            size_bytes=size_bytes,
            content_type=content_type,
        )
        with self._lock:
            self._jobs[record.job_id] = record
            self._evict_locked()
        return replace(record)

    def get(self, job_id: str) -> JobRecord | None:
        """Return a snapshot of one job, or ``None`` when unknown."""
        with self._lock:
            record = self._jobs.get(job_id)
            return replace(record) if record is not None else None

    def list(
        self, *, status: str | None = None, limit: int | None = None
    ) -> list[JobRecord]:
        """Return snapshots, newest first, optionally filtered and capped."""
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        with self._lock:
            records = [
                replace(record)
                for record in reversed(list(self._jobs.values()))
                if status is None or record.status == status
            ]
        return records[:limit] if limit is not None else records

    def mark_running(self, job_id: str) -> JobRecord | None:
        """Transition a job to ``running``; ``None`` when unknown."""
        return self._update(job_id, status=JOB_RUNNING, started_at=_utcnow(), error=None)

    def mark_succeeded(
        self, job_id: str, result: dict[str, Any] | None = None
    ) -> JobRecord | None:
        """Transition a job to ``succeeded`` with an optional result summary."""
        return self._update(
            job_id, status=JOB_SUCCEEDED, finished_at=_utcnow(), result=result
        )

    def mark_failed(
        self,
        job_id: str,
        error: str,
        result: dict[str, Any] | None = None,
    ) -> JobRecord | None:
        """Transition a job to ``failed`` with an error message."""
        return self._update(
            job_id, status=JOB_FAILED, finished_at=_utcnow(), error=error, result=result
        )

    def clear(self) -> None:
        """Remove every job (test/lifecycle helper)."""
        with self._lock:
            self._jobs.clear()

    def delete(self, job_id: str) -> JobRecord | None:
        """Remove and return a job snapshot, or ``None`` when unknown."""
        with self._lock:
            record = self._jobs.pop(job_id, None)
            return replace(record) if record is not None else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def _update(self, job_id: str, **changes: Any) -> JobRecord | None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            for key, value in changes.items():
                setattr(record, key, value)
            return replace(record)

    def _evict_locked(self) -> None:
        overflow = len(self._jobs) - self.max_entries
        if overflow <= 0:
            return
        evictable = [
            job_id
            for job_id, record in self._jobs.items()
            if record.status in TERMINAL_JOB_STATUSES
        ]
        for job_id in evictable[:overflow]:
            del self._jobs[job_id]


__all__ = [
    "JOB_FAILED",
    "JOB_QUEUED",
    "JOB_RUNNING",
    "JOB_STATUSES",
    "JOB_SUCCEEDED",
    "TERMINAL_JOB_STATUSES",
    "JobRecord",
    "JobStore",
]
