"""Integration tests for the Stage D FastAPI app (step 8.1)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from src.airag.api.errors import (
    _correlation_id,
    error_payload,
    status_for_exception,
)
from src.airag.api.exceptions import (
    APIError,
    AuthenticationError,
    ConflictError,
    RateLimitExceededError,
    ResourceNotFoundError,
)
from src.airag.api.main import create_app
from src.airag.config import Settings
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


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    base = {
        "_env_file": None,
        "app_name": "AIRAG-Test",
        "debug": False,
        "host": "127.0.0.1",
        "port": 8000,
        "upload_dir": str(tmp_path / "uploads"),
        "chroma_persist_dir": str(tmp_path / "chroma"),
        "chroma_collection_name": "test_collection",
        "ollama_base_url": "http://localhost:11434",
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def make_client(tmp_path: Path, **settings_overrides: object) -> TestClient:
    return TestClient(create_app(make_settings(tmp_path, **settings_overrides)))


class TestCreateApp:
    def test_returns_fastapi_app(self, tmp_path: Path) -> None:
        app = create_app(make_settings(tmp_path))

        assert isinstance(app, FastAPI)
        assert app.state.settings.app_name == "AIRAG-Test"
        assert app.title == "AIRAG-Test"
        assert app.version == "0.1.0"

    def test_registers_health_routes_and_docs(self, tmp_path: Path) -> None:
        app = create_app(make_settings(tmp_path))

        client = TestClient(app)
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 200
        assert client.get("/openapi.json").status_code == 200
        assert client.get("/docs").status_code == 200

    def test_uses_global_settings_by_default(self) -> None:
        app = create_app()
        assert isinstance(app.state.settings, Settings)

    def test_rejects_non_settings_instance(self) -> None:
        with pytest.raises(ValidationError, match="Settings instance"):
            create_app(object())  # type: ignore[arg-type]

    def test_rejects_boolean_max_file_size(self, tmp_path: Path) -> None:
        settings = make_settings(tmp_path)
        object.__setattr__(settings, "max_file_size_mb", True)

        with pytest.raises(ValidationError, match="max_file_size_mb"):
            create_app(settings)

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("app_name", "   ", "app_name"),
            ("host", "", "host"),
            ("port", 0, "port"),
            ("port", 70000, "port"),
            ("upload_dir", "", "upload_dir"),
            ("chroma_persist_dir", " ", "chroma_persist_dir"),
            ("chroma_collection_name", "", "chroma_collection_name"),
            ("ollama_base_url", "localhost:11434", "ollama_base_url"),
            ("ollama_base_url", "ftp://localhost", "ollama_base_url"),
            ("allowed_extensions", [], "allowed_extensions"),
            ("allowed_extensions", [""], "allowed_extensions"),
            ("max_file_size_mb", 0, "max_file_size_mb"),
            ("max_file_size_mb", -5, "max_file_size_mb"),
            ("dlq_path", "", "dlq_path"),
            ("dlq_path", "   ", "dlq_path"),
        ],
    )
    def test_rejects_invalid_settings(
        self, tmp_path: Path, field: str, value: object, message: str
    ) -> None:
        settings = make_settings(tmp_path)
        object.__setattr__(settings, field, value)

        with pytest.raises(ValidationError, match=message):
            create_app(settings)


class TestHealthEndpoints:
    def test_healthz_ok(self, tmp_path: Path) -> None:
        client = make_client(tmp_path)

        response = client.get("/healthz")

        assert response.status_code == 200
        assert response.json() == {"status": "ok", "app": "AIRAG-Test", "version": "0.1.0"}
        assert "x-correlation-id" in response.headers
        assert response.headers["x-correlation-id"]

    def test_readyz_ok(self, tmp_path: Path) -> None:
        client = make_client(tmp_path)

        response = client.get("/readyz")

        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "ready"
        names = [check["name"] for check in payload["checks"]]
        assert names == ["settings", "chroma_persist_dir", "upload_dir", "ollama_base_url"]
        assert all(check["ok"] is True for check in payload["checks"])

    def test_readyz_not_ready_when_upload_dir_is_file(self, tmp_path: Path) -> None:
        upload_file = tmp_path / "uploads"
        upload_file.write_text("not a dir", encoding="utf-8")
        client = make_client(tmp_path, upload_dir=str(upload_file))

        response = client.get("/readyz")

        assert response.status_code == 503
        payload = response.json()
        assert payload["status"] == "not_ready"
        upload_check = next(c for c in payload["checks"] if c["name"] == "upload_dir")
        assert upload_check["ok"] is False
        assert "not a directory" in (upload_check["detail"] or "")

    def test_readyz_not_ready_when_ollama_url_invalid(self, tmp_path: Path) -> None:
        # bypass create_app validation by mutating state after creation
        app = create_app(make_settings(tmp_path))
        app.state.settings = make_settings(tmp_path, ollama_base_url="http://localhost:11434")
        # force invalid value directly
        object.__setattr__(app.state.settings, "ollama_base_url", "ftp://bad")
        client = TestClient(app)

        response = client.get("/readyz")

        assert response.status_code == 503
        payload = response.json()
        ollama = next(c for c in payload["checks"] if c["name"] == "ollama_base_url")
        assert ollama["ok"] is False

    def test_correlation_id_preserved(self, tmp_path: Path) -> None:
        client = make_client(tmp_path)

        response = client.get("/healthz", headers={"X-Correlation-ID": "req-123"})

        assert response.status_code == 200
        assert response.headers["x-correlation-id"] == "req-123"


class TestErrorHandlers:
    @pytest.mark.parametrize(
        ("exc", "status_code"),
        [
            (ValidationError("bad input"), 422),
            (UnsupportedFormatError("nope", source_path="x.bin"), 422),
            (UnsupportedModeError("bad mode"), 400),
            (LoadError("broken", source_path="x.pdf"), 400),
            (LLMTimeoutError("slow"), 503),
            (LLMConnectionError("down", endpoint="http://x"), 503),
            (LLMResponseError("bad", status_code=500), 502),
            (GenerationError("gen failed"), 503),
            (VectorStoreError("db down"), 503),
            (EmbeddingError("embed failed"), 503),
            (ChunkError("chunk failed"), 500),
            (PipelineError("pipe failed"), 500),
            (ResourceNotFoundError("missing", resource_id="x"), 404),
            (AuthenticationError("no key"), 401),
            (ConflictError("busy"), 409),
            (RateLimitExceededError("slow down"), 429),
            (APIError("api failed"), 500),
            (IngestionError("generic"), 500),
        ],
    )
    def test_ingestion_error_mapping(
        self, tmp_path: Path, exc: IngestionError, status_code: int
    ) -> None:
        app = create_app(make_settings(tmp_path))

        @app.get("/boom")
        async def boom() -> None:
            raise exc

        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/boom", headers={"X-Correlation-ID": "cid-1"})

        assert response.status_code == status_code
        body = response.json()
        assert body["error"]["type"] == type(exc).__name__
        assert body["error"]["message"] == str(exc)
        assert body["error"]["status_code"] == status_code
        assert body["error"]["correlation_id"] == "cid-1"
        assert response.headers["x-correlation-id"] == "cid-1"

    def test_request_validation_error_envelope(self, tmp_path: Path) -> None:
        app = create_app(make_settings(tmp_path))

        @app.get("/items/{item_id}")
        async def item(item_id: int) -> dict[str, int]:
            return {"item_id": item_id}

        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/items/not-an-int")

        assert response.status_code == 422
        body = response.json()
        assert body["error"]["type"] == "RequestValidationError"
        assert body["error"]["status_code"] == 422
        assert body["error"]["message"] == "Request validation failed"
        assert isinstance(body["error"]["details"], list)
        assert "correlation_id" in body["error"]

    def test_http_exception_envelope_for_unknown_route(self, tmp_path: Path) -> None:
        client = make_client(tmp_path)

        response = client.get("/does-not-exist", headers={"X-Correlation-ID": "cid-404"})

        assert response.status_code == 404
        body = response.json()
        assert body["error"] == {
            "type": "HTTPException",
            "message": "Not Found",
            "status_code": 404,
            "correlation_id": "cid-404",
        }
        assert response.headers["x-correlation-id"] == "cid-404"

    def test_method_not_allowed_envelope_preserves_allow_header(
        self, tmp_path: Path
    ) -> None:
        app = create_app(make_settings(tmp_path))

        @app.get("/only-get")
        async def only_get() -> dict[str, str]:
            return {"ok": "yes"}

        response = TestClient(app).post("/only-get")

        assert response.status_code == 405
        body = response.json()
        assert body["error"]["type"] == "HTTPException"
        assert body["error"]["status_code"] == 405
        assert "GET" in response.headers["allow"]

    def test_unhandled_exception_returns_500_envelope(self, tmp_path: Path) -> None:
        app = create_app(make_settings(tmp_path))

        @app.get("/boom-unhandled")
        async def boom_unhandled() -> None:
            raise RuntimeError("kaboom")

        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/boom-unhandled", headers={"X-Correlation-ID": "cid-500"})

        assert response.status_code == 500
        assert response.json()["error"] == {
            "type": "RuntimeError",
            "message": "Internal server error",
            "status_code": 500,
            "correlation_id": "cid-500",
        }
        assert response.headers["x-correlation-id"] == "cid-500"

    def test_status_for_exception_fallback(self) -> None:
        class Weird(IngestionError):
            pass

        # Unknown subclass still maps via IngestionError base rule.
        assert status_for_exception(Weird("x")) == 500

    def test_status_for_exception_non_ingestion_fallback(self) -> None:
        assert status_for_exception(object()) == 500  # type: ignore[arg-type]

    def test_correlation_id_falls_back_to_header(self) -> None:
        request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": "/",
                "headers": [(b"x-correlation-id", b"cid-9")],
            }
        )

        assert _correlation_id(request) == "cid-9"

    def test_correlation_id_missing_returns_none(self) -> None:
        request = Request(
            {"type": "http", "method": "GET", "path": "/", "headers": []}
        )

        assert _correlation_id(request) is None

    def test_error_payload_omits_missing_correlation_id(self) -> None:
        payload = error_payload(ValidationError("x"), status_code=422, correlation_id=None)
        assert payload == {"error": {"type": "ValidationError", "message": "x", "status_code": 422}}


class TestStatusMapping:
    @pytest.mark.parametrize(
        ("exc", "expected"),
        [
            (ResourceNotFoundError("missing", resource_id="x"), 404),
            (AuthenticationError("no key"), 401),
            (ConflictError("busy"), 409),
            (RateLimitExceededError("slow down"), 429),
            (APIError("api failed"), 500),
            (ValidationError("bad input"), 422),
            (UnsupportedFormatError("nope", source_path="x.bin"), 422),
            (LoadError("broken", source_path="x.pdf"), 400),
            (UnsupportedModeError("bad mode"), 400),
            (LLMTimeoutError("slow"), 503),
            (LLMConnectionError("down", endpoint="http://x"), 503),
            (LLMResponseError("bad", status_code=500), 502),
            (GenerationError("gen failed"), 503),
            (VectorStoreError("db down"), 503),
            (EmbeddingError("embed failed"), 503),
            (ChunkError("chunk failed"), 500),
            (PipelineError("pipe failed"), 500),
            (IngestionError("generic"), 500),
        ],
    )
    def test_every_hierarchy_class_has_a_deliberate_status(
        self, exc: IngestionError, expected: int
    ) -> None:
        assert status_for_exception(exc) == expected

    def test_specific_rules_win_over_parent_rules(self) -> None:
        # UnsupportedFormatError is a LoadError but is a client format error.
        assert status_for_exception(UnsupportedFormatError("x")) == 422
        # LLMResponseError is a GenerationError but the provider answered.
        assert status_for_exception(LLMResponseError("x")) == 502
        # API-specific errors stay above the generic APIError fallback.
        assert status_for_exception(ResourceNotFoundError("x")) == 404
        assert status_for_exception(ConflictError("x")) == 409


class TestOpenAPI:
    def test_openapi_contains_health_endpoints(self, tmp_path: Path) -> None:
        client = make_client(tmp_path)

        response = client.get("/openapi.json")

        assert response.status_code == 200
        schema = response.json()
        assert schema["info"]["title"] == "AIRAG-Test"
        assert "/healthz" in schema["paths"]
        assert "/readyz" in schema["paths"]
        assert "get" in schema["paths"]["/healthz"]
        assert "get" in schema["paths"]["/readyz"]
