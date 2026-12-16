"""Unit tests for API-key authentication helpers (step 11.3)."""

from __future__ import annotations

import json

import pytest
from starlette.requests import Request

from src.airag.api.auth import (
    API_KEY_HEADER,
    WWW_AUTHENTICATE,
    api_key_matches,
    extract_api_key,
    is_public_path,
    unauthorized_response,
)


def make_request(headers: dict[str, str] | None = None) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/documents",
            "headers": [
                (name.lower().encode("latin-1"), value.encode("latin-1"))
                for name, value in (headers or {}).items()
            ],
        }
    )


class TestExtractApiKey:
    def test_reads_and_trims_the_api_key_header(self) -> None:
        request = make_request({API_KEY_HEADER: "  secret-key  "})

        assert extract_api_key(request) == "secret-key"

    def test_reads_a_bearer_token(self) -> None:
        request = make_request({"Authorization": "Bearer token-123"})

        assert extract_api_key(request) == "token-123"

    def test_bearer_scheme_is_case_insensitive(self) -> None:
        request = make_request({"Authorization": "bEaReR token-123"})

        assert extract_api_key(request) == "token-123"

    def test_api_key_header_wins_over_bearer(self) -> None:
        request = make_request(
            {API_KEY_HEADER: "direct", "Authorization": "Bearer bearer-token"}
        )

        assert extract_api_key(request) == "direct"

    @pytest.mark.parametrize(
        "headers",
        [
            {},
            {API_KEY_HEADER: "   "},
            {"Authorization": "Basic dXNlcjpwYXNz"},
            {"Authorization": "Bearer"},
            {"Authorization": ""},
        ],
    )
    def test_missing_or_unsupported_credentials_return_none(
        self, headers: dict[str, str]
    ) -> None:
        assert not extract_api_key(make_request(headers))


class TestApiKeyMatches:
    def test_identical_keys_match(self) -> None:
        assert api_key_matches("secret", "secret") is True

    @pytest.mark.parametrize(
        ("provided", "expected"),
        [
            ("wrong", "secret"),
            ("secret", "secret-longer"),
            ("", "secret"),
            (None, "secret"),
        ],
    )
    def test_different_or_missing_keys_do_not_match(
        self, provided: str | None, expected: str
    ) -> None:
        assert api_key_matches(provided, expected) is False

    def test_unicode_keys_are_compared_as_utf8(self) -> None:
        assert api_key_matches("clé-🔑", "clé-🔑") is True


class TestPublicPaths:
    @pytest.mark.parametrize("path", ["/healthz", "/readyz", "/healthz/", "/readyz/"])
    def test_health_paths_are_public(self, path: str) -> None:
        assert is_public_path(path) is True

    @pytest.mark.parametrize(
        "path",
        ["/", "/documents", "/jobs/x", "/docs", "/openapi.json", "/query", "/metrics"],
    )
    def test_other_paths_are_protected(self, path: str) -> None:
        assert is_public_path(path) is False


class TestUnauthorizedResponse:
    def test_returns_the_shared_401_envelope(self) -> None:
        response = unauthorized_response(make_request())

        assert response.status_code == 401
        assert response.headers["www-authenticate"] == WWW_AUTHENTICATE
        payload = json.loads(response.body)
        assert payload["error"] == {
            "type": "AuthenticationError",
            "message": "Invalid or missing API key",
            "status_code": 401,
        }

    def test_includes_the_correlation_id_when_known(self) -> None:
        request = make_request()
        request.state.correlation_id = "cid-401"

        response = unauthorized_response(request)

        payload = json.loads(response.body)
        assert payload["error"]["correlation_id"] == "cid-401"
