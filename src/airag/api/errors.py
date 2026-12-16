"""Exception-to-HTTP mapping for the API (Stage D / steps 8.1-8.5).

One boundary, one envelope: domain ``IngestionError`` subclasses are mapped by
``_STATUS_BY_TYPE``, FastAPI request-validation failures and framework
``HTTPException``s are normalized into the same ``{error: {...}}`` shape, and
any unexpected exception still returns that shape as a generic 500. Every
response carries the Stage A correlation ID (``X-Correlation-ID`` header plus
an ``error.correlation_id`` field when one is known).

Step 8.5 finalizes the status table; the ordered tuple is authoritative, so
more specific subclasses must stay above their parents (e.g.
``UnsupportedFormatError`` before ``LoadError``, ``LLMResponseError`` before
``GenerationError``).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.airag.api.exceptions import (
    APIError,
    AuthenticationError,
    ConflictError,
    RateLimitExceededError,
    ResourceNotFoundError,
)
from src.airag.ingestion.exceptions import (
    BackupError,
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

# Status mapping (8.1 wiring; 8.3 adds API errors; 8.5 finalizes the audit).
# Ordered most-specific first: the first isinstance() match wins.
_STATUS_BY_TYPE: tuple[tuple[type[IngestionError], int], ...] = (
    (ResourceNotFoundError, 404),
    (AuthenticationError, 401),
    (ConflictError, 409),
    (RateLimitExceededError, 429),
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
    (BackupError, 500),
    (APIError, 500),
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


def _response_headers(
    request: Request, extra: Mapping[str, str] | None = None
) -> dict[str, str] | None:
    """Merge the correlation ID into optional response headers."""
    headers = dict(extra or {})
    correlation_id = _correlation_id(request)
    if correlation_id:
        headers["X-Correlation-ID"] = correlation_id
    return headers or None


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
        headers=_response_headers(request),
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
        headers=_response_headers(request),
    )


async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Normalize framework HTTP errors (404/405/...) into the shared envelope."""
    correlation_id = _correlation_id(request)
    payload = {
        "error": {
            "type": type(exc).__name__,
            "message": str(exc.detail),
            "status_code": exc.status_code,
            **({"correlation_id": correlation_id} if correlation_id else {}),
        }
    }
    return JSONResponse(
        status_code=exc.status_code,
        content=payload,
        headers=_response_headers(request, exc.headers),
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return the shared 500 envelope for unexpected (non-domain) failures.

    The exception message is not exposed to clients; the correlation ID links
    the response to the logged traceback.
    """
    correlation_id = _correlation_id(request)
    logger.exception(
        "api.unhandled_error", extra={"error_type": type(exc).__name__}
    )
    payload = {
        "error": {
            "type": type(exc).__name__,
            "message": "Internal server error",
            "status_code": 500,
            **({"correlation_id": correlation_id} if correlation_id else {}),
        }
    }
    return JSONResponse(
        status_code=500,
        content=payload,
        headers=_response_headers(request),
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register API exception handlers on an app."""
    app.add_exception_handler(IngestionError, ingestion_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, request_validation_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, unhandled_exception_handler)
