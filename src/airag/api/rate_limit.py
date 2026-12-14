"""In-process fixed-window rate limiting (step 11.3).

The limiter is deliberately dependency-free and process-local: it protects a
single API process from accidental or malicious request floods, which matches
the project's local-first deployment. A multi-worker or horizontally scaled
deployment would need a shared counter (Redis or the reverse proxy). Health
probes bypass the limiter so orchestration checks never consume quota.

``time.monotonic`` is injectable so tests advance windows deterministically.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import Request
from fastapi.responses import JSONResponse

from src.airag.api.errors import error_payload
from src.airag.api.exceptions import RateLimitExceededError

# Bound memory from one-off client addresses; expired entries are pruned when
# the table grows past this size.
PRUNE_THRESHOLD = 1024


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of one rate-limit check."""

    allowed: bool
    limit: int
    remaining: int
    retry_after: int


class FixedWindowRateLimiter:
    """Thread-safe fixed-window counter keyed by client identity."""

    def __init__(
        self,
        limit: int,
        window_seconds: int,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        if (
            isinstance(window_seconds, bool)
            or not isinstance(window_seconds, int)
            or window_seconds < 1
        ):
            raise ValueError("window_seconds must be a positive integer")
        if not callable(clock):
            raise ValueError("clock must be callable")
        self.limit = limit
        self.window_seconds = window_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._windows: dict[str, tuple[float, int]] = {}

    def check(self, key: str) -> RateLimitDecision:
        """Count one request for ``key`` and report whether it is allowed."""
        client = key or "unknown"
        now = self._clock()
        with self._lock:
            if len(self._windows) > PRUNE_THRESHOLD:
                self._windows = {
                    name: window
                    for name, window in self._windows.items()
                    if now - window[0] < self.window_seconds
                }
            start, count = self._windows.get(client, (now, 0))
            if now - start >= self.window_seconds:
                start, count = now, 0
            count += 1
            self._windows[client] = (start, count)
        allowed = count <= self.limit
        retry_after = (
            0
            if allowed
            else max(1, math.ceil(self.window_seconds - (now - start)))
        )
        return RateLimitDecision(
            allowed=allowed,
            limit=self.limit,
            remaining=max(0, self.limit - count),
            retry_after=retry_after,
        )

    def reset(self) -> None:
        """Forget all counters (tests and controlled restarts)."""
        with self._lock:
            self._windows.clear()


def client_key(request: Request) -> str:
    """Return the peer address used as the rate-limit bucket key."""
    client = request.client
    if client is not None and client.host:
        return client.host
    return "unknown"


def rate_limit_headers(decision: RateLimitDecision) -> dict[str, str]:
    """Build response headers describing the current quota."""
    headers = {
        "X-RateLimit-Limit": str(decision.limit),
        "X-RateLimit-Remaining": str(decision.remaining),
    }
    if not decision.allowed:
        headers["Retry-After"] = str(decision.retry_after)
    return headers


def rate_limited_response(
    request: Request, decision: RateLimitDecision
) -> JSONResponse:
    """Build the shared 429 envelope for an exhausted quota."""
    correlation_id = getattr(request.state, "correlation_id", None)
    payload = error_payload(
        RateLimitExceededError(
            f"Rate limit exceeded; retry in {decision.retry_after} seconds"
        ),
        status_code=429,
        correlation_id=correlation_id if isinstance(correlation_id, str) else None,
    )
    return JSONResponse(
        status_code=429,
        content=payload,
        headers=rate_limit_headers(decision),
    )


__all__ = [
    "PRUNE_THRESHOLD",
    "FixedWindowRateLimiter",
    "RateLimitDecision",
    "client_key",
    "rate_limit_headers",
    "rate_limited_response",
]
