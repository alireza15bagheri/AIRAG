"""Unit tests for the fixed-window rate limiter (step 11.3)."""

from __future__ import annotations

import json

import pytest
from starlette.requests import Request

from src.airag.api import rate_limit
from src.airag.api.rate_limit import (
    FixedWindowRateLimiter,
    client_key,
    rate_limit_headers,
    rate_limited_response,
)


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_request(
    client: tuple[str, int] | None = ("1.2.3.4", 5000),
) -> Request:
    scope: dict[str, object] = {
        "type": "http",
        "method": "GET",
        "path": "/documents",
        "headers": [],
    }
    if client is not None:
        scope["client"] = client
    return Request(scope)  # type: ignore[arg-type]


class TestLimiterConstruction:
    @pytest.mark.parametrize(
        ("limit", "window"),
        [(0, 10), (-1, 10), (True, 10), (1.5, 10), (1, 0), (1, -1), (1, True)],
    )
    def test_rejects_invalid_arguments(self, limit: object, window: object) -> None:
        with pytest.raises(ValueError):
            FixedWindowRateLimiter(limit, window)  # type: ignore[arg-type]

    def test_rejects_a_non_callable_clock(self) -> None:
        with pytest.raises(ValueError, match="clock"):
            FixedWindowRateLimiter(1, 10, clock=object())  # type: ignore[arg-type]


class TestLimiterChecks:
    def test_allows_up_to_the_limit_then_denies(self) -> None:
        clock = FakeClock()
        limiter = FixedWindowRateLimiter(2, 10, clock=clock)

        first = limiter.check("client")
        second = limiter.check("client")
        third = limiter.check("client")

        assert (first.allowed, first.remaining) == (True, 1)
        assert (second.allowed, second.remaining) == (True, 0)
        assert (third.allowed, third.remaining, third.retry_after) == (False, 0, 10)
        assert third.limit == 2

    def test_window_resets(self) -> None:
        clock = FakeClock()
        limiter = FixedWindowRateLimiter(1, 10, clock=clock)
        limiter.check("client")
        denied = limiter.check("client")

        clock.advance(10)
        allowed = limiter.check("client")

        assert denied.allowed is False
        assert allowed.allowed is True
        assert allowed.remaining == 0

    def test_retry_after_rounds_up(self) -> None:
        clock = FakeClock()
        limiter = FixedWindowRateLimiter(1, 10, clock=clock)
        limiter.check("client")
        clock.advance(0.5)

        denied = limiter.check("client")

        assert denied.retry_after == 10

    def test_keys_are_isolated(self) -> None:
        clock = FakeClock()
        limiter = FixedWindowRateLimiter(1, 10, clock=clock)
        limiter.check("first")

        second = limiter.check("second")

        assert second.allowed is True

    def test_empty_keys_share_the_unknown_bucket(self) -> None:
        clock = FakeClock()
        limiter = FixedWindowRateLimiter(1, 10, clock=clock)
        limiter.check("")

        assert limiter.check("").allowed is False

    def test_reset_forgets_all_windows(self) -> None:
        limiter = FixedWindowRateLimiter(1, 10, clock=FakeClock())
        limiter.check("client")

        limiter.reset()

        assert limiter.check("client").allowed is True

    def test_expired_entries_are_pruned_when_the_table_grows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(rate_limit, "PRUNE_THRESHOLD", 1)
        clock = FakeClock()
        limiter = FixedWindowRateLimiter(1, 10, clock=clock)
        limiter.check("old-a")
        limiter.check("old-b")
        clock.advance(11)

        limiter.check("new")

        assert set(limiter._windows) == {"new"}


class TestRateLimitHeaders:
    def test_allowed_headers_omit_retry_after(self) -> None:
        decision = rate_limit.RateLimitDecision(
            allowed=True, limit=10, remaining=7, retry_after=0
        )

        assert rate_limit_headers(decision) == {
            "X-RateLimit-Limit": "10",
            "X-RateLimit-Remaining": "7",
        }

    def test_denied_headers_include_retry_after(self) -> None:
        decision = rate_limit.RateLimitDecision(
            allowed=False, limit=10, remaining=0, retry_after=4
        )

        assert rate_limit_headers(decision)["Retry-After"] == "4"


class TestRateLimitedResponse:
    def test_returns_the_shared_429_envelope(self) -> None:
        request = make_request()
        request.state.correlation_id = "cid-429"
        decision = rate_limit.RateLimitDecision(
            allowed=False, limit=2, remaining=0, retry_after=9
        )

        response = rate_limited_response(request, decision)

        assert response.status_code == 429
        assert response.headers["retry-after"] == "9"
        assert response.headers["x-ratelimit-remaining"] == "0"
        payload = json.loads(response.body)
        assert payload["error"] == {
            "type": "RateLimitExceededError",
            "message": "Rate limit exceeded; retry in 9 seconds",
            "status_code": 429,
            "correlation_id": "cid-429",
        }

    def test_omits_an_unknown_correlation_id(self) -> None:
        decision = rate_limit.RateLimitDecision(
            allowed=False, limit=1, remaining=0, retry_after=1
        )

        payload = json.loads(rate_limited_response(make_request(), decision).body)

        assert "correlation_id" not in payload["error"]


class TestClientKey:
    def test_uses_the_peer_host(self) -> None:
        assert client_key(make_request()) == "1.2.3.4"

    def test_falls_back_to_unknown(self) -> None:
        assert client_key(make_request(client=None)) == "unknown"
