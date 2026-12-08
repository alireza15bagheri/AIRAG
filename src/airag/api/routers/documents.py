"""Document upload endpoint (Stage D / step 8.2).

``POST /documents`` accepts one multipart file, validates its extension and
size against application settings, streams it to ``upload_dir``, and enqueues
``IngestionPipeline.ingest`` as a Starlette background task. The response is a
``202 Accepted`` job record; the ingestion outcome is recorded on the same
record for the status endpoint coming in 8.3.

The endpoint depends on ``ingest`` only, so tests inject a fake pipeline and
never load an embedding model or open ChromaDB.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, File, Request, UploadFile, status

from src.airag.api.deps import get_ingestion_pipeline, get_job_store, get_settings
from src.airag.api.jobs import JobStore
from src.airag.api.schemas import JobResponse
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
        extra={"job_id": record.job_id, "size_bytes": size, "filename": safe_name},
    )
    return JobResponse.model_validate(record.to_dict())


__all__ = ["UPLOAD_CHUNK_SIZE", "router", "run_ingestion_job", "upload_document"]
