"""FastAPI app factory (Stage D / step 8.1)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from pydantic import ValidationError as PydanticValidationError

from src.airag.api.errors import register_exception_handlers
from src.airag.api.jobs import JobStore
from src.airag.api.routers.documents import router as documents_router
from src.airag.api.routers.health import router as health_router
from src.airag.api.routers.jobs import router as jobs_router
from src.airag.api.routers.query import router as query_router
from src.airag.config import Settings
from src.airag.ingestion.exceptions import ValidationError
from src.airag.ingestion.logging import clear_correlation_id, get_correlation_id, set_correlation_id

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
    return app


app = create_app()


__all__ = ["app", "create_app"]
