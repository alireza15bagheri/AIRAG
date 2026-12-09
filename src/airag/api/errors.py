"""Exception-to-HTTP mapping for the API (Stage D / step 8.1)."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.airag.api.exceptions import ConflictError, ResourceNotFoundError
from src.airag.ingestion.exceptions import (
    ChunkError,
    EmbeddingError,
    GenerationError,
    IngestionError,
    LLMConnectionError,
    LLMResponseError,
    LLMTimeoutError,
    LoadError,
    PipelineError,
    UnsupportedFormatError,
    UnsupportedModeError,
    ValidationError,
    VectorStoreError,
)

logger = logging.getLogger(__name__)

# Status mapping (8.1 wiring; 8.3 adds API errors; 8.5 extends across endpoints).
_STATUS_BY_TYPE: tuple[tuple[type[IngestionError], int], ...] = (
    (ResourceNotFoundError, 404),
    (ConflictError, 409),
    (ValidationError, 422),
    (UnsupportedFormatError, 422),
    (UnsupportedModeError, 400),
    (LoadError, 400),
    (LLMTimeoutError, 503),
    (LLMConnectionError, 503),
    (LLMResponseError, 502),
    (GenerationError, 503),
    (VectorStoreError, 503),
    (EmbeddingError, 503),
    (ChunkError, 500),
    (PipelineError, 500),
    (IngestionError, 500),
)


def status_for_exception(exc: IngestionError) -> int:
    """Return the HTTP status code for an ingestion-domain exception."""
    for exc_type, status_code in _STATUS_BY_TYPE:
        if isinstance(exc, exc_type):
            return status_code
    return 500


def error_payload(
    exc: Exception,
    *,
    status_code: int,
    correlation_id: str | None = None,
) -> dict[str, Any]:
    """Build a stable JSON error payload."""
    error: dict[str, Any] = {
        "type": type(exc).__name__,
        "message": str(exc),
        "status_code": status_code,
    }
    if correlation_id:
        error["correlation_id"] = correlation_id
    return {"error": error}


def _correlation_id(request: Request) -> str | None:
    value = getattr(request.state, "correlation_id", None)
    if isinstance(value, str) and value:
        return value
    # middleware may not have run (e.g. some server errors) - fall back to header
    header = request.headers.get("x-correlation-id")
    return header or None


def _json_safe(value: Any) -> Any:
    """Coerce validation details into JSON-serializable values.

    FastAPI puts the original exception object in ``ctx`` for some errors
    (e.g. ``ValueError`` from a custom validator), which ``JSONResponse``
    cannot serialize.
    """
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


async def ingestion_error_handler(request: Request, exc: IngestionError) -> JSONResponse:
    """Map domain IngestionError subclasses to JSON HTTP responses."""
    status_code = status_for_exception(exc)
    correlation_id = _correlation_id(request)
    if status_code >= 500:
        logger.exception(
            "api.ingestion_error",
            extra={"status_code": status_code, "error_type": type(exc).__name__},
        )
    else:
        logger.warning(
            "api.ingestion_error",
            extra={"status_code": status_code, "error_type": type(exc).__name__},
        )
    return JSONResponse(
        status_code=status_code,
        content=error_payload(exc, status_code=status_code, correlation_id=correlation_id),
        headers={"X-Correlation-ID": correlation_id} if correlation_id else None,
    )


async def request_validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return a consistent 422 payload for FastAPI request validation failures."""
    correlation_id = _correlation_id(request)
    payload = {
        "error": {
            "type": "RequestValidationError",
            "message": "Request validation failed",
            "status_code": 422,
            "details": _json_safe(exc.errors()),
            **({"correlation_id": correlation_id} if correlation_id else {}),
        }
    }
    return JSONResponse(
        status_code=422,
        content=payload,
        headers={"X-Correlation-ID": correlation_id} if correlation_id else None,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register API exception handlers on an app."""
    app.add_exception_handler(IngestionError, ingestion_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, request_validation_error_handler)  # type: ignore[arg-type]
