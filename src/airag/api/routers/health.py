"""Health and readiness endpoints (step 8.1)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from src.airag.api.schemas import HealthResponse, ReadinessCheck, ReadyResponse
from src.airag.config import Settings

router = APIRouter(tags=["health"])


def _settings(request: Request) -> Settings:
    settings = getattr(request.app.state, "settings", None)
    if not isinstance(settings, Settings):
        # Defensive fallback; app factory always sets this.
        settings = Settings()
    return settings


@router.get("/healthz", response_model=HealthResponse)
async def healthz(request: Request) -> HealthResponse:
    """Liveness probe: process is running and can serve HTTP."""
    settings = _settings(request)
    version = getattr(request.app, "version", "0.0.0")
    return HealthResponse(status="ok", app=settings.app_name, version=str(version))


def _readiness_checks(settings: Settings) -> list[ReadinessCheck]:
    checks: list[ReadinessCheck] = []

    # Settings-level checks (cheap, no network/model IO).
    checks.append(
        ReadinessCheck(
            name="settings",
            ok=bool(settings.app_name.strip()),
            detail=None if settings.app_name.strip() else "app_name must not be empty",
        )
    )
    checks.append(
        ReadinessCheck(
            name="chroma_persist_dir",
            ok=bool(settings.chroma_persist_dir.strip()),
            detail=(
                None
                if settings.chroma_persist_dir.strip()
                else "chroma_persist_dir must not be empty"
            ),
        )
    )

    upload_dir = Path(settings.upload_dir)
    checks.append(
        ReadinessCheck(
            name="upload_dir",
            ok=not (upload_dir.exists() and not upload_dir.is_dir()),
            detail=(
                f"upload_dir exists but is not a directory: {upload_dir}"
                if upload_dir.exists() and not upload_dir.is_dir()
                else None
            ),
        )
    )

    # Ollama URL sanity (no network call in readiness for 8.1).
    checks.append(
        ReadinessCheck(
            name="ollama_base_url",
            ok=settings.ollama_base_url.startswith(("http://", "https://")),
            detail=(
                None
                if settings.ollama_base_url.startswith(("http://", "https://"))
                else "ollama_base_url must start with http:// or https://"
            ),
        )
    )
    return checks


@router.get("/readyz", response_model=ReadyResponse)
async def readyz(request: Request) -> JSONResponse:
    """Readiness probe: configuration looks usable for serving requests."""
    settings = _settings(request)
    checks = _readiness_checks(settings)
    ok = all(check.ok for check in checks)
    payload = ReadyResponse(status="ready" if ok else "not_ready", checks=checks)
    return JSONResponse(status_code=200 if ok else 503, content=payload.model_dump())
