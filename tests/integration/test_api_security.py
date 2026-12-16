"""Integration tests for API security: auth, rate limits and upload checks.

Everything is deterministic and model-free. Uploads use a fake ingestion
pipeline, the rate limiter uses a fake monotonic clock, and no ChromaDB
collection, embedding model or Ollama call is involved.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.airag.api.jobs import JobStore
from src.airag.api.main import create_app
from src.airag.api.rate_limit import FixedWindowRateLimiter
from src.airag.config import Settings
from src.airag.ingestion.exceptions import ValidationError
from src.airag.ingestion.pipeline import FileResult, PipelineRunResult

API_KEY = "test-api-key-0123456789abcdef"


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


class FakePipeline:
    def __init__(self) -> None:
        self.calls: list[Path] = []

    def ingest(self, path: str | Path) -> PipelineRunResult:
        self.calls.append(Path(path))
        return PipelineRunResult(
            files=1,
            succeeded=1,
            chunks=1,
            written=1,
            file_results=[FileResult(source="doc", success=True, chunks=1, written=1)],
        )


class FakeVectorStore:
    def __init__(self) -> None:
        self.sources: list[str] = []

    def delete_by_source(self, source: str) -> int:
        self.sources.append(source)
        return 1


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_client(
    tmp_path: Path,
    *,
    pipeline: FakePipeline | None = None,
    vector_store: FakeVectorStore | None = None,
    job_store: JobStore | None = None,
    rate_limiter: FixedWindowRateLimiter | None = None,
    raise_server_exceptions: bool = True,
    **settings_overrides: object,
) -> tuple[TestClient, FakePipeline, FakeVectorStore]:
    fake = pipeline or FakePipeline()
    vectors = vector_store or FakeVectorStore()
    app = create_app(
        make_settings(tmp_path, **settings_overrides),
        ingestion_pipeline=fake,
        vector_store=vectors,
        job_store=job_store or JobStore(),
        rate_limiter=rate_limiter,
    )
    return (
        TestClient(app, raise_server_exceptions=raise_server_exceptions),
        fake,
        vectors,
    )


def upload(
    client: TestClient,
    name: str,
    content: bytes,
    content_type: str = "application/octet-stream",
) -> object:
    return client.post("/documents", files={"file": (name, content, content_type)})


def make_docx(tmp_path: Path) -> bytes:
    path = tmp_path / "valid.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", "<xml/>")
        archive.writestr("word/document.xml", "<xml/>")
    return path.read_bytes()


def stored_files(tmp_path: Path) -> list[Path]:
    upload_dir = Path(make_settings(tmp_path).upload_dir)
    return sorted(upload_dir.iterdir()) if upload_dir.exists() else []


class TestApiKeyAuthentication:
    def test_documents_require_a_key(self, tmp_path: Path) -> None:
        client, _, _ = make_client(tmp_path, api_key=API_KEY)

        response = client.get("/documents")

        assert response.status_code == 401
        error = response.json()["error"]
        assert error["type"] == "AuthenticationError"
        assert error["message"] == "Invalid or missing API key"
        assert response.headers["www-authenticate"] == 'ApiKey realm="airag"'

    def test_a_valid_x_api_key_header_is_accepted(self, tmp_path: Path) -> None:
        client, _, _ = make_client(tmp_path, api_key=API_KEY)

        response = client.get("/documents", headers={"X-API-Key": API_KEY})

        assert response.status_code == 200
        assert response.headers["x-ratelimit-limit"] == "120"

    def test_a_bearer_token_is_accepted(self, tmp_path: Path) -> None:
        client, _, _ = make_client(tmp_path, api_key=API_KEY)

        response = client.get(
            "/documents", headers={"Authorization": f"Bearer {API_KEY}"}
        )

        assert response.status_code == 200

    def test_a_wrong_key_is_rejected(self, tmp_path: Path) -> None:
        client, _, _ = make_client(tmp_path, api_key=API_KEY)

        response = client.get("/documents", headers={"X-API-Key": "wrong"})

        assert response.status_code == 401

    def test_health_probes_stay_public(self, tmp_path: Path) -> None:
        client, _, _ = make_client(tmp_path, api_key=API_KEY)

        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 200

    def test_openapi_and_docs_are_protected(self, tmp_path: Path) -> None:
        client, _, _ = make_client(tmp_path, api_key=API_KEY)

        assert client.get("/openapi.json").status_code == 401
        assert client.get("/docs").status_code == 401
        assert (
            client.get("/openapi.json", headers={"X-API-Key": API_KEY}).status_code
            == 200
        )

    def test_jobs_route_is_protected_before_lookup(self, tmp_path: Path) -> None:
        client, _, _ = make_client(tmp_path, api_key=API_KEY)

        assert client.get("/jobs/missing").status_code == 401

    def test_dlq_replay_is_protected(self, tmp_path: Path) -> None:
        client, _, _ = make_client(tmp_path, api_key=API_KEY)

        assert client.post("/documents/dlq/retry").status_code == 401

    def test_auth_failures_keep_the_correlation_id(self, tmp_path: Path) -> None:
        client, _, _ = make_client(tmp_path, api_key=API_KEY)

        response = client.get(
            "/documents", headers={"X-Correlation-ID": "auth-cid"}
        )

        assert response.status_code == 401
        assert response.headers["x-correlation-id"] == "auth-cid"
        assert response.json()["error"]["correlation_id"] == "auth-cid"

    def test_auth_is_disabled_when_no_key_is_configured(self, tmp_path: Path) -> None:
        client, _, _ = make_client(tmp_path)

        assert client.get("/documents").status_code == 200

    def test_metrics_route_requires_the_api_key(self, tmp_path: Path) -> None:
        client, _, _ = make_client(tmp_path, api_key=API_KEY)

        assert client.get("/metrics").status_code == 401
        assert (
            client.get("/metrics", headers={"X-API-Key": API_KEY}).status_code
            == 200
        )


class TestRateLimiting:
    def test_third_request_is_429(self, tmp_path: Path) -> None:
        clock = FakeClock()
        limiter = FixedWindowRateLimiter(2, 10, clock=clock)
        client, _, _ = make_client(tmp_path, rate_limiter=limiter)

        assert client.get("/documents").status_code == 200
        second = client.get("/documents")
        third = client.get("/documents")

        assert second.status_code == 200
        assert second.headers["x-ratelimit-remaining"] == "0"
        assert third.status_code == 429
        assert third.headers["retry-after"] == "10"
        assert third.headers["x-ratelimit-limit"] == "2"
        assert third.headers["x-correlation-id"] == third.json()["error"]["correlation_id"]
        assert third.json()["error"]["type"] == "RateLimitExceededError"

    def test_health_probes_do_not_consume_quota(self, tmp_path: Path) -> None:
        clock = FakeClock()
        limiter = FixedWindowRateLimiter(1, 10, clock=clock)
        client, _, _ = make_client(tmp_path, rate_limiter=limiter)

        for _ in range(5):
            assert client.get("/healthz").status_code == 200
        assert client.get("/documents").status_code == 200
        assert client.get("/documents").status_code == 429

    def test_window_resets_and_requests_are_counted_again(self, tmp_path: Path) -> None:
        clock = FakeClock()
        limiter = FixedWindowRateLimiter(1, 10, clock=clock)
        client, _, _ = make_client(tmp_path, rate_limiter=limiter)
        assert client.get("/documents").status_code == 200
        assert client.get("/documents").status_code == 429

        clock.advance(10)

        assert client.get("/documents").status_code == 200

    def test_disabling_the_limiter_bypasses_checks(self, tmp_path: Path) -> None:
        limiter = FixedWindowRateLimiter(1, 10)
        client, _, _ = make_client(
            tmp_path, rate_limiter=limiter, rate_limit_enabled=False
        )

        assert client.get("/documents").status_code == 200
        assert client.get("/documents").status_code == 200

    def test_default_limiter_uses_settings(self, tmp_path: Path) -> None:
        app = create_app(
            make_settings(tmp_path, rate_limit_requests=7, rate_limit_window_seconds=30)
        )

        assert isinstance(app.state.rate_limiter, FixedWindowRateLimiter)
        assert app.state.rate_limiter.limit == 7
        assert app.state.rate_limiter.window_seconds == 30

    def test_injected_limiter_must_be_a_limiter(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="rate_limiter"):
            create_app(make_settings(tmp_path), rate_limiter=object())  # type: ignore[arg-type]

    def test_auth_failures_consume_quota_before_authentication(
        self, tmp_path: Path
    ) -> None:
        limiter = FixedWindowRateLimiter(1, 10)
        client, _, _ = make_client(
            tmp_path, api_key=API_KEY, rate_limiter=limiter
        )

        assert client.get("/documents").status_code == 401
        assert (
            client.get("/documents", headers={"X-API-Key": API_KEY}).status_code
            == 429
        )

    def test_metrics_route_consumes_quota(self, tmp_path: Path) -> None:
        limiter = FixedWindowRateLimiter(1, 10)
        client, _, _ = make_client(tmp_path, rate_limiter=limiter)

        assert client.get("/metrics").status_code == 200
        assert client.get("/metrics").status_code == 429


class TestUploadContentValidation:
    def test_pdf_content_must_match_the_extension(self, tmp_path: Path) -> None:
        client, fake, _ = make_client(tmp_path)

        response = upload(client, "doc.pdf", b"plain text")

        assert response.status_code == 422
        assert response.json()["error"]["type"] == "UnsupportedFormatError"
        assert fake.calls == []
        assert stored_files(tmp_path) == []

    def test_a_valid_pdf_header_is_accepted(self, tmp_path: Path) -> None:
        client, fake, _ = make_client(tmp_path)

        response = upload(client, "doc.pdf", b"%PDF-1.7\nbody")

        assert response.status_code == 202
        assert len(fake.calls) == 1

    def test_docx_content_must_be_a_docx_zip(self, tmp_path: Path) -> None:
        client, fake, _ = make_client(tmp_path)

        response = upload(client, "doc.docx", b"PK\x03\x04broken")

        assert response.status_code == 422
        assert response.json()["error"]["type"] == "UnsupportedFormatError"
        assert fake.calls == []
        assert stored_files(tmp_path) == []

    def test_a_structurally_valid_docx_is_accepted(self, tmp_path: Path) -> None:
        client, fake, _ = make_client(tmp_path)

        response = upload(client, "doc.docx", make_docx(tmp_path))

        assert response.status_code == 202
        assert len(fake.calls) == 1

    def test_binary_text_uploads_are_rejected_and_removed(self, tmp_path: Path) -> None:
        client, fake, _ = make_client(tmp_path)

        response = upload(client, "notes.txt", b"hello\x00world")

        assert response.status_code == 422
        assert "not plain text" in response.json()["error"]["message"]
        assert fake.calls == []
        assert stored_files(tmp_path) == []

    def test_unknown_allowed_extensions_fail_content_validation(
        self, tmp_path: Path
    ) -> None:
        client, fake, _ = make_client(
            tmp_path, allowed_extensions=["txt", "html"]
        )

        response = upload(client, "page.html", b"<html></html>")

        assert response.status_code == 422
        assert "No content validator" in response.json()["error"]["message"]
        assert fake.calls == []

    def test_cleanup_failure_does_not_mask_the_validation_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        client, fake, _ = make_client(tmp_path)
        original_unlink = Path.unlink

        def fail_for_stored_upload(self: Path, missing_ok: bool = False) -> None:
            if self.parent.name == "uploads":
                raise OSError("locked")
            original_unlink(self, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", fail_for_stored_upload)

        response = upload(client, "doc.pdf", b"plain text")

        assert response.status_code == 422
        assert response.json()["error"]["type"] == "UnsupportedFormatError"
        assert fake.calls == []


class TestDeletePathContainment:
    def test_out_of_root_record_is_rejected_before_vector_deletion(
        self, tmp_path: Path
    ) -> None:
        outside = tmp_path / "outside.txt"
        outside.write_bytes(b"x")
        store = JobStore()
        job = store.create(
            filename="outside.txt", stored_path=str(outside), size_bytes=1
        )
        store.mark_succeeded(job.job_id)
        client, _, vectors = make_client(
            tmp_path, job_store=store, raise_server_exceptions=False
        )

        response = client.delete("/documents/" + job.job_id)

        assert response.status_code == 500
        assert response.json()["error"]["type"] == "PipelineError"
        assert vectors.sources == []
        assert outside.exists()
        assert store.get(job.job_id) is not None
