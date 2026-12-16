"""FastAPI app factory (Stage D / step 8.1)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from pydantic import ValidationError as PydanticValidationError

from src.airag.api.auth import (
    api_key_matches,
    extract_api_key,
    is_public_path,
    unauthorized_response,
)
from src.airag.api.errors import register_exception_handlers
from src.airag.api.jobs import JobStore
from src.airag.api.rate_limit import (
    FixedWindowRateLimiter,
    client_key,
    rate_limit_headers,
    rate_limited_response,
)
from src.airag.api.routers.documents import router as documents_router
from src.airag.api.routers.health import router as health_router
from src.airag.api.routers.jobs import router as jobs_router
from src.airag.api.routers.metrics import router as metrics_router
from src.airag.api.routers.query import router as query_router
from src.airag.config import Settings
from src.airag.ingestion.exceptions import ValidationError
from src.airag.ingestion.logging import clear_correlation_id, get_correlation_id, set_correlation_id
from src.airag.ingestion.metrics import MetricsRegistry

logger = logging.getLogger(__name__)


def _format_settings_error(exc: PydanticValidationError) -> str:
    """Render a compact, field-addressable message for startup failures."""
    details = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        details.append(f"{location}: {error['msg']}" if location else error["msg"])
    return "Invalid settings: " + "; ".join(details)


def _validate_settings(settings: Settings) -> None:
    """Revalidate settings, including values mutated after construction."""
    try:
        Settings.model_validate(settings.model_dump())
    except PydanticValidationError as exc:
        raise ValidationError(_format_settings_error(exc)) from exc


def _resolve_settings(settings: Settings | None = None) -> Settings:
    if settings is None:
        from src.airag.config import settings as app_settings

        return app_settings
    if not isinstance(settings, Settings):
        raise ValidationError("settings must be a Settings instance")
    return settings


def create_app(
    settings: Settings | None = None,
    *,
    ingestion_pipeline: Any | None = None,
    job_store: JobStore | None = None,
    vector_store: Any | None = None,
    generation_service: Any | None = None,
    rate_limiter: FixedWindowRateLimiter | None = None,
    metrics: MetricsRegistry | None = None,
    title: str | None = None,
    version: str = "0.1.0",
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        settings: Optional settings instance. Defaults to the global app settings.
        ingestion_pipeline: Optional pipeline exposing ``ingest(path)``. When
            omitted, the real pipeline is built lazily on first upload; tests
            inject a fake so no model or vector store is touched.
        job_store: Optional job registry. A fresh ``JobStore`` is created when
            omitted.
        vector_store: Optional vector store exposing ``delete_by_source(source)``
            for document deletion. Built lazily from settings when omitted.
        generation_service: Optional service exposing async
            ``answer(question, ...)`` for ``POST /query``. Built lazily from
            settings when omitted; tests inject a fake so no model or provider
            is touched.
        rate_limiter: Optional fixed-window limiter. Built from settings when
            omitted; tests inject a clock-driven limiter for deterministic
            quota tests.
        metrics: Optional app-wide ``MetricsRegistry`` shared by the query
            route and lazily built ingestion pipeline. A fresh registry is
            created when omitted.
        title: Optional API title; defaults to the configured app name.
        version: API version string exposed by OpenAPI.

    Returns:
        Configured FastAPI app.
    """
    resolved = _resolve_settings(settings)
    _validate_settings(resolved)
    if ingestion_pipeline is not None and not callable(
        getattr(ingestion_pipeline, "ingest", None)
    ):
        raise ValidationError("ingestion_pipeline must expose a callable ingest(path) method")
    if job_store is not None and not isinstance(job_store, JobStore):
        raise ValidationError("job_store must be a JobStore instance")
    if vector_store is not None and not callable(
        getattr(vector_store, "delete_by_source", None)
    ):
        raise ValidationError(
            "vector_store must expose a callable delete_by_source(source) method"
        )
    if generation_service is not None and not callable(
        getattr(generation_service, "answer", None)
    ):
        raise ValidationError(
            "generation_service must expose a callable answer(question) method"
        )
    if rate_limiter is not None and not isinstance(rate_limiter, FixedWindowRateLimiter):
        raise ValidationError("rate_limiter must be a FixedWindowRateLimiter instance")
    if metrics is not None and not isinstance(metrics, MetricsRegistry):
        raise ValidationError("metrics must be a MetricsRegistry instance")
    limiter = rate_limiter or FixedWindowRateLimiter(
        resolved.rate_limit_requests, resolved.rate_limit_window_seconds
    )
    registry = metrics if metrics is not None else MetricsRegistry()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info("api.startup", extra={"app": resolved.app_name})
        try:
            yield
        finally:
            logger.info("api.shutdown", extra={"app": resolved.app_name})

    app = FastAPI(
        title=title or resolved.app_name,
        version=version,
        debug=resolved.debug,
        lifespan=lifespan,
    )
    app.state.settings = resolved
    app.state.ingestion_pipeline = ingestion_pipeline
    app.state.job_store = job_store if job_store is not None else JobStore()
    app.state.vector_store = vector_store
    app.state.generation_service = generation_service
    app.state.rate_limiter = limiter
    app.state.metrics = registry

    @app.middleware("http")
    async def api_key_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        if resolved.api_key is None or is_public_path(request.url.path):
            return await call_next(request)
        if api_key_matches(extract_api_key(request), resolved.api_key):
            return await call_next(request)
        logger.warning("api.authentication_failed", extra={"path": request.url.path})
        return unauthorized_response(request)

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        # Registered after auth and before correlation ID: execution order is
        # correlation ID -> rate limit -> auth, so every response is both
        # correlated and quota-limited (including rejected credentials).
        if not resolved.rate_limit_enabled or is_public_path(request.url.path):
            return await call_next(request)
        decision = limiter.check(client_key(request))
        if not decision.allowed:
            logger.warning(
                "api.rate_limit_exceeded", extra={"path": request.url.path}
            )
            return rate_limited_response(request, decision)
        response = await call_next(request)
        for name, value in rate_limit_headers(decision).items():
            response.headers[name] = value
        return response

    @app.middleware("http")
    async def correlation_id_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        incoming = request.headers.get("x-correlation-id")
        correlation_id = set_correlation_id(incoming)
        request.state.correlation_id = correlation_id
        try:
            response = await call_next(request)
        finally:
            # Avoid leaking context across tests/worker reuse.
            if get_correlation_id() == correlation_id:
                clear_correlation_id()
        response.headers["X-Correlation-ID"] = correlation_id
        return response

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(documents_router)
    app.include_router(jobs_router)
    app.include_router(query_router)
    app.include_router(metrics_router)
    return app


app = create_app()


__all__ = ["app", "create_app"]
