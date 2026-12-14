"""API-key authentication helpers (step 11.3).

The app enforces authentication in middleware so every route except the two
health probes is covered, including ``/docs`` and ``/openapi.json``. Clients
send ``X-API-Key`` (preferred) or ``Authorization: Bearer <key>``. Keys are
compared in constant time and never logged.

Authentication is active only when ``Settings.api_key`` is set. Production
settings require a key, while local development may run without one.
"""

from __future__ import annotations

import secrets

from fastapi import Request
from fastapi.responses import JSONResponse

from src.airag.api.errors import error_payload
from src.airag.api.exceptions import AuthenticationError

API_KEY_HEADER = "X-API-Key"
PUBLIC_PATHS = frozenset({"/healthz", "/readyz"})
WWW_AUTHENTICATE = 'ApiKey realm="airag"'


def is_public_path(path: str) -> bool:
    """Return whether a request path bypasses authentication and rate limits."""
    return (path.rstrip("/") or "/") in PUBLIC_PATHS


def extract_api_key(request: Request) -> str | None:
    """Read an API key from ``X-API-Key`` or a Bearer authorization header."""
    direct = request.headers.get(API_KEY_HEADER)
    if direct is not None:
        return direct.strip()
    authorization = request.headers.get("authorization", "")
    scheme, _, credentials = authorization.partition(" ")
    if scheme.lower() == "bearer":
        return credentials.strip()
    return None


def api_key_matches(provided: str | None, expected: str) -> bool:
    """Compare a supplied key with the configured key in constant time."""
    if not provided:
        return False
    return secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def unauthorized_response(request: Request) -> JSONResponse:
    """Build the shared 401 envelope for a missing or invalid API key."""
    correlation_id = getattr(request.state, "correlation_id", None)
    payload = error_payload(
        AuthenticationError("Invalid or missing API key"),
        status_code=401,
        correlation_id=correlation_id if isinstance(correlation_id, str) else None,
    )
    return JSONResponse(
        status_code=401,
        content=payload,
        headers={"WWW-Authenticate": WWW_AUTHENTICATE},
    )


__all__ = [
    "API_KEY_HEADER",
    "PUBLIC_PATHS",
    "WWW_AUTHENTICATE",
    "api_key_matches",
    "extract_api_key",
    "is_public_path",
    "unauthorized_response",
]
