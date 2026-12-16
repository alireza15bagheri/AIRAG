"""Document endpoints (Stage D / steps 8.2-8.3).

``POST /documents`` accepts one multipart file, validates its extension and
size against application settings, streams it to ``upload_dir``, and enqueues
``IngestionPipeline.ingest`` as a Starlette background task. The response is a
``202 Accepted`` job record.

Step 8.3 adds the read/delete surface: ``GET /documents`` lists uploads,
``GET /documents/dlq`` exposes the shared dead letter queue and
``DELETE /documents/{job_id}`` removes the upload, its vectors and its DLQ
entries once ingestion is terminal (``GET /jobs/{job_id}`` lives in
``routers/jobs.py``).

Uploading depends on ``ingest`` only, so tests inject a fake pipeline and
never load an embedding model or open ChromaDB.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, File, Query, Request, UploadFile, status

from src.airag.api.deps import (
    get_ingestion_pipeline,
    get_job_store,
    get_settings,
    get_vector_store,
)
from src.airag.api.exceptions import ConflictError, ResourceNotFoundError
from src.airag.api.jobs import JOB_STATUSES, TERMINAL_JOB_STATUSES, JobStore
from src.airag.api.schemas import (
    DeleteDocumentResponse,
    DLQEntryResponse,
    DLQListResponse,
    DLQReplayResponse,
    DocumentListResponse,
    FileResultResponse,
    JobResponse,
)
from src.airag.api.upload_validation import validate_upload_content
from src.airag.ingestion.dlq import DeadLetterQueue
from src.airag.ingestion.exceptions import PipelineError, UnsupportedFormatError, ValidationError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["documents"])

# Read/write one mebibyte at a time so large uploads never sit fully in memory.
UPLOAD_CHUNK_SIZE = 1024 * 1024
# Keep stored names well below common filesystem limits (255 bytes).
MAX_STORED_NAME = 200
_UUID_HEX_LEN = 32

_SUMMARY_FIELDS = (
    "files",
    "succeeded",
    "failed",
    "chunks",
    "written",
    "updated",
    "skipped",
    "resumed",
)


def _safe_filename(filename: str) -> str:
    """Strip directories/traversal and reject unusable upload names.

    Both separators are normalized so a Windows-style path cannot escape the
    upload directory when the server runs on POSIX (and vice versa).
    """
    normalized = filename.replace("\\", "/").strip()
    safe_name = PurePosixPath(normalized).name
    if safe_name in {"", ".", ".."}:
        raise ValidationError(f"Invalid upload filename: {filename!r}")
    if any(ord(char) < 32 for char in safe_name):
        raise ValidationError("Upload filename must not contain control characters")
    return safe_name


def _stored_name(safe_name: str) -> str:
    """Build a collision-free, length-capped name inside the upload directory."""
    suffix = Path(safe_name).suffix
    stem = safe_name[: len(safe_name) - len(suffix)] if suffix else safe_name
    max_stem = max(1, MAX_STORED_NAME - _UUID_HEX_LEN - 1 - len(suffix))
    return f"{uuid.uuid4().hex}_{stem[:max_stem]}{suffix}"


def _summarize_pipeline_result(result: Any) -> dict[str, Any]:
    """Reduce a ``PipelineRunResult`` to JSON-safe job summary fields."""
    summary: dict[str, Any] = {
        name: int(getattr(result, name, 0) or 0) for name in _SUMMARY_FIELDS
    }
    summary["errors"] = [
        str(item.error)
        for item in getattr(result, "file_results", [])
        if not item.success and item.error
    ]
    return summary


async def _stream_upload(upload: UploadFile, destination: Path, max_bytes: int) -> int:
    """Write an upload to disk in chunks, enforcing the size cap.

    A partially written file is always removed on failure, so an oversized or
    interrupted upload never leaves debris in ``upload_dir``.
    """
    size = 0
    try:
        with destination.open("wb") as sink:
            while True:
                chunk = await upload.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise ValidationError(
                        "Uploaded file exceeds the maximum size of "
                        f"{max_bytes // (1024 * 1024)} MB"
                    )
                sink.write(chunk)
    except OSError as exc:
        destination.unlink(missing_ok=True)
        raise PipelineError(f"Could not store uploaded file: {exc}") from exc
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()

    if size == 0:
        destination.unlink(missing_ok=True)
        raise ValidationError("Uploaded file is empty")
    return size


def _resolve_stored_path(stored_path: str, upload_dir: Path) -> Path:
    """Resolve a stored path and refuse anything outside ``upload_dir``."""
    path = Path(stored_path)
    try:
        resolved = path.resolve()
        root = upload_dir.resolve()
    except OSError as exc:
        raise PipelineError(f"Could not resolve stored upload path: {exc}") from exc
    if not resolved.is_relative_to(root):
        raise PipelineError(f"Refusing to delete file outside upload_dir: {path}")
    return resolved


def _remove_stored_file(stored_path: str, upload_dir: Path) -> bool:
    """Delete a stored upload, refusing paths outside ``upload_dir``.

    Returns ``True`` when a file was removed and ``False`` when it was already
    gone. Filesystem failures surface as ``PipelineError`` (HTTP 500).
    """
    path = Path(stored_path)
    resolved = _resolve_stored_path(stored_path, upload_dir)
    try:
        if not resolved.is_file():
            return False
        resolved.unlink()
        return True
    except OSError as exc:
        raise PipelineError(f"Could not delete stored upload {path}: {exc}") from exc


def run_ingestion_job(
    job_store: JobStore,
    pipeline: Any,
    job_id: str,
    path: Path,
) -> None:
    """Run one ingestion job and record its terminal state.

    Exceptions are recorded on the job instead of escaping: this runs after
    the HTTP response, so there is no client left to receive them.
    """
    job_store.mark_running(job_id)
    logger.info("api.ingestion_job_started", extra={"job_id": job_id})
    try:
        result = pipeline.ingest(path)
    except Exception as exc:  # noqa: BLE001 - background failures are recorded
        logger.exception("api.ingestion_job_failed", extra={"job_id": job_id})
        job_store.mark_failed(job_id, f"{type(exc).__name__}: {exc}")
        return

    summary = _summarize_pipeline_result(result)
    if summary["failed"]:
        first_error = summary["errors"][0] if summary["errors"] else "unknown error"
        job_store.mark_failed(
            job_id,
            f"Ingestion failed for {summary['failed']} file(s): {first_error}",
            result=summary,
        )
    else:
        job_store.mark_succeeded(job_id, summary)
    logger.info(
        "api.ingestion_job_finished",
        extra={"job_id": job_id, "failed": summary["failed"]},
    )


@router.post(
    "/documents",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document for background ingestion",
)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File()],
) -> JobResponse:
    """Validate, persist and enqueue one uploaded document."""
    settings = get_settings(request)
    filename = (file.filename or "").strip()
    if not filename:
        raise ValidationError("Uploaded file must have a filename")
    safe_name = _safe_filename(filename)

    extension = Path(safe_name).suffix.lower().lstrip(".")
    allowed = {str(ext).lower().lstrip(".") for ext in settings.allowed_extensions}
    if extension not in allowed:
        raise UnsupportedFormatError(
            f"Unsupported file type {extension or '(none)'!r}; "
            f"allowed: {', '.join(sorted(allowed))}",
            source_path=safe_name,
        )

    # Resolve the pipeline before writing so a configuration failure cannot
    # leave an orphaned file/job behind.
    pipeline = get_ingestion_pipeline(request)

    upload_dir = Path(settings.upload_dir)
    try:
        upload_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PipelineError(f"Could not create upload directory {upload_dir}: {exc}") from exc

    destination = upload_dir / _stored_name(safe_name)
    max_bytes = int(settings.max_file_size_mb) * 1024 * 1024
    size = await _stream_upload(file, destination, max_bytes)
    try:
        validate_upload_content(destination, extension)
    except Exception:
        # Never keep bytes that failed validation; they must not become a job.
        try:
            destination.unlink(missing_ok=True)
        except OSError:
            logger.exception(
                "api.upload_cleanup_failed", extra={"upload_name": safe_name}
            )
        raise

    job_store = get_job_store(request)
    record = job_store.create(
        filename=safe_name,
        stored_path=str(destination),
        size_bytes=size,
        content_type=file.content_type,
    )
    background_tasks.add_task(
        run_ingestion_job, job_store, pipeline, record.job_id, destination
    )
    logger.info(
        "api.document_uploaded",
        extra={"job_id": record.job_id, "size_bytes": size, "upload_name": safe_name},
    )
    return JobResponse.model_validate(record.to_dict())


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List uploaded documents and their ingestion jobs",
)
async def list_documents(
    request: Request,
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int | None = Query(default=None, ge=1, le=1000),
) -> DocumentListResponse:
    """List upload job records, newest first, optionally filtered."""
    if status_filter is not None and status_filter not in JOB_STATUSES:
        raise ValidationError(f"status must be one of {', '.join(JOB_STATUSES)}")
    records = get_job_store(request).list(status=status_filter, limit=limit)
    return DocumentListResponse(
        documents=[JobResponse.model_validate(record.to_dict()) for record in records],
        total=len(records),
    )


@router.get(
    "/documents/dlq",
    response_model=DLQListResponse,
    summary="List dead letter queue entries",
)
async def list_dlq_entries(request: Request) -> DLQListResponse:
    """Expose the shared JSONL dead letter queue for review."""
    settings = get_settings(request)
    if not settings.dlq_path:
        return DLQListResponse(configured=False)
    dlq = DeadLetterQueue(settings.dlq_path)
    entries = dlq.entries()
    return DLQListResponse(
        configured=True,
        entries=[DLQEntryResponse.model_validate(entry.to_dict()) for entry in entries],
        total=len(entries),
        pending_sources=dlq.pending_sources(),
    )


@router.post(
    "/documents/dlq/retry",
    response_model=DLQReplayResponse,
    summary="Replay pending dead letter queue sources",
)
def retry_dlq_entries(request: Request) -> DLQReplayResponse:
    """Re-ingest every pending DLQ source and return the aggregate outcome.

    Replay is synchronous so the caller receives the per-file result. It is an
    operator recovery action: only paths already recorded in the configured
    queue are retried, never caller-supplied paths. Failed retries remain
    queued for a later attempt.
    """
    settings = get_settings(request)
    if not settings.dlq_path:
        raise ConflictError(
            "Dead letter queue replay requires DLQ_PATH to be configured"
        )
    pipeline = get_ingestion_pipeline(request)
    result = pipeline.retry_dlq()
    dlq = DeadLetterQueue(settings.dlq_path)
    logger.info(
        "api.dlq_replay_finished",
        extra={"replayed": result.files, "failed": result.failed},
    )
    return DLQReplayResponse(
        replayed=result.files,
        succeeded=result.succeeded,
        failed=result.failed,
        resumed=result.resumed,
        pending_sources=dlq.pending_sources(),
        results=[
            FileResultResponse(
                source=item.source,
                success=item.success,
                chunks=item.chunks,
                written=item.written,
                updated=item.updated,
                skipped=item.skipped,
                resumed=item.resumed,
                error=item.error,
            )
            for item in result.file_results
        ],
    )


@router.delete(
    "/documents/{job_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete an uploaded document and its derived data",
)
async def delete_document(request: Request, job_id: str) -> DeleteDocumentResponse:
    """Remove a terminal upload: vectors, stored file, DLQ entries and record.

    Active jobs are rejected with 409 so a background task cannot re-create
    vectors after cleanup. The vector-store delete runs first; on failure the
    job and file stay in place and the request can be retried.
    """
    job_store = get_job_store(request)
    job = job_store.get(job_id)
    if job is None:
        raise ResourceNotFoundError(f"Job not found: {job_id}", resource_id=job_id)
    if job.status not in TERMINAL_JOB_STATUSES:
        raise ConflictError(
            f"Job {job_id} is {job.status}; wait for ingestion to finish before deleting"
        )

    settings = get_settings(request)
    upload_dir = Path(settings.upload_dir)
    # Refuse an out-of-root record before deleting any vectors or DLQ data.
    _resolve_stored_path(job.stored_path, upload_dir)
    vectors_deleted = get_vector_store(request).delete_by_source(job.stored_path)
    file_removed = _remove_stored_file(job.stored_path, upload_dir)
    dlq_removed = (
        DeadLetterQueue(settings.dlq_path).remove(job.stored_path)
        if settings.dlq_path
        else 0
    )
    job_store.delete(job_id)
    logger.info(
        "api.document_deleted",
        extra={"job_id": job_id, "vectors_deleted": vectors_deleted},
    )
    return DeleteDocumentResponse(
        job_id=job_id,
        deleted=True,
        file_removed=file_removed,
        vectors_deleted=vectors_deleted,
        dlq_entries_removed=dlq_removed,
    )


__all__ = [
    "UPLOAD_CHUNK_SIZE",
    "delete_document",
    "list_documents",
    "list_dlq_entries",
    "retry_dlq_entries",
    "router",
    "run_ingestion_job",
    "upload_document",
]
