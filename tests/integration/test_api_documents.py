"""Integration tests for document upload + background ingestion (step 8.2).

The pipeline is always faked: uploads write real bytes to ``tmp_path`` but no
embedding model is loaded, no ChromaDB collection is opened and no Ollama call
is made. ``TestClient`` runs Starlette background tasks before returning, so
terminal job state can be asserted right after the request.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.airag.api.jobs import (
    JOB_FAILED,
    JOB_QUEUED,
    JOB_RUNNING,
    JOB_SUCCEEDED,
    JobStore,
)
from src.airag.api.main import create_app
from src.airag.config import Settings
from src.airag.ingestion.dlq import DeadLetterQueue, DLQEntry
from src.airag.ingestion.exceptions import LoadError, ValidationError, VectorStoreError
from src.airag.ingestion.pipeline import FileResult, PipelineRunResult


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
    """Minimal ``IngestionPipeline`` stand-in recording ingested paths."""

    def __init__(
        self,
        result: PipelineRunResult | None = None,
        error: Exception | None = None,
        replay_result: PipelineRunResult | None = None,
    ) -> None:
        self.calls: list[Path] = []
        self.result = result or PipelineRunResult(
            files=1,
            succeeded=1,
            chunks=2,
            written=2,
            file_results=[FileResult(source="doc", success=True, chunks=2, written=2)],
        )
        self.error = error
        self.replay_calls = 0
        self.replay_result = replay_result or PipelineRunResult()

    def ingest(self, path: str | Path) -> PipelineRunResult:
        self.calls.append(Path(path))
        if self.error is not None:
            raise self.error
        return self.result

    def retry_dlq(self) -> PipelineRunResult:
        self.replay_calls += 1
        return self.replay_result


class FakeVectorStore:
    """Vector-store stand-in recording source deletions."""

    def __init__(self, deleted: int = 0, error: Exception | None = None) -> None:
        self.sources: list[str] = []
        self.deleted = deleted
        self.error = error

    def delete_by_source(self, source: str) -> int:
        self.sources.append(source)
        if self.error is not None:
            raise self.error
        return self.deleted


def make_client(
    tmp_path: Path,
    *,
    pipeline: FakePipeline | None = None,
    job_store: JobStore | None = None,
    vector_store: FakeVectorStore | None = None,
    raise_server_exceptions: bool = True,
    **settings_overrides: object,
) -> tuple[TestClient, FakePipeline, JobStore, FakeVectorStore]:
    fake = pipeline or FakePipeline()
    store = job_store or JobStore()
    vectors = vector_store or FakeVectorStore()
    app = create_app(
        make_settings(tmp_path, **settings_overrides),
        ingestion_pipeline=fake,
        job_store=store,
        vector_store=vectors,
    )
    return (
        TestClient(app, raise_server_exceptions=raise_server_exceptions),
        fake,
        store,
        vectors,
    )


def upload_dir(tmp_path: Path) -> Path:
    return Path(make_settings(tmp_path).upload_dir)


def upload(
    client: TestClient,
    name: str = "notes.txt",
    content: bytes = b"hello world",
    content_type: str = "text/plain",
) -> object:
    return client.post(
        "/documents", files={"file": (name, content, content_type)}
    )


def stored_files(upload_dir: Path) -> list[Path]:
    return sorted(path for path in upload_dir.iterdir() if path.is_file())


class TestUploadAccepted:
    def test_upload_persists_file_and_enqueues_ingestion(self, tmp_path: Path) -> None:
        client, fake, store, _ = make_client(tmp_path)
        upload_dir = Path(make_settings(tmp_path).upload_dir)

        response = upload(client, "notes.txt", b"hello world")

        assert response.status_code == 202
        body = response.json()
        assert body["status"] == "queued"
        assert body["filename"] == "notes.txt"
        assert body["content_type"] == "text/plain"
        assert body["size_bytes"] == 11
        assert body["job_id"]
        assert body["created_at"]
        assert body["started_at"] is None
        assert body["finished_at"] is None
        assert "stored_path" not in body

        files = stored_files(upload_dir)
        assert len(files) == 1
        assert files[0].name.endswith("notes.txt")
        assert files[0].read_bytes() == b"hello world"

        assert fake.calls == [files[0]]

        job = store.get(body["job_id"])
        assert job is not None
        assert job.status == JOB_SUCCEEDED
        assert job.started_at
        assert job.finished_at
        assert job.error is None
        assert job.result is not None
        assert job.result["files"] == 1
        assert job.result["succeeded"] == 1
        assert job.result["written"] == 2
        assert job.result["errors"] == []

    def test_upload_returns_correlation_id(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path)

        response = client.post(
            "/documents",
            files={"file": ("notes.txt", b"data", "text/plain")},
            headers={"X-Correlation-ID": "upload-1"},
        )

        assert response.status_code == 202
        assert response.headers["x-correlation-id"] == "upload-1"

    def test_extension_check_is_case_insensitive(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path)

        response = upload(client, "NOTES.TXT")

        assert response.status_code == 202
        assert response.json()["filename"] == "NOTES.TXT"

    def test_exact_size_limit_is_allowed(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path, max_file_size_mb=1)

        response = upload(client, "big.txt", b"x" * (1024 * 1024))

        assert response.status_code == 202
        assert response.json()["size_bytes"] == 1024 * 1024

    def test_upload_dir_is_created_when_missing(self, tmp_path: Path) -> None:
        nested = tmp_path / "deep" / "uploads"
        client, _, _, _ = make_client(tmp_path, upload_dir=str(nested))

        response = upload(client)

        assert response.status_code == 202
        assert stored_files(nested)

    def test_same_filename_twice_gets_unique_stored_paths(self, tmp_path: Path) -> None:
        client, fake, _, _ = make_client(tmp_path)
        upload_dir = Path(make_settings(tmp_path).upload_dir)

        first = upload(client)
        second = upload(client)

        assert first.status_code == second.status_code == 202
        names = [path.name for path in stored_files(upload_dir)]
        assert len(names) == 2
        assert len(set(names)) == 2
        assert fake.calls[0] != fake.calls[1]

    @pytest.mark.parametrize(
        "name",
        ["../../evil.txt", "..\\..\\evil.txt", "C:\\temp\\evil.txt"],
    )
    def test_filename_traversal_is_sanitized(self, tmp_path: Path, name: str) -> None:
        client, _, _, _ = make_client(tmp_path)
        upload_dir = Path(make_settings(tmp_path).upload_dir)

        response = upload(client, name)

        assert response.status_code == 202
        assert response.json()["filename"] == "evil.txt"
        files = stored_files(upload_dir)
        assert len(files) == 1
        assert files[0].name.endswith("evil.txt")
        assert files[0].parent == upload_dir
        assert not (tmp_path / "evil.txt").exists()

    def test_long_filename_is_capped_on_disk(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path)
        upload_dir = Path(make_settings(tmp_path).upload_dir)
        long_name = "a" * 300 + ".txt"

        response = upload(client, long_name)

        assert response.status_code == 202
        assert response.json()["filename"] == long_name
        files = stored_files(upload_dir)
        assert len(files) == 1
        assert len(files[0].name) <= 200


class TestUploadRejected:
    def test_unsupported_extension(self, tmp_path: Path) -> None:
        client, fake, store, _ = make_client(tmp_path)
        upload_dir = Path(make_settings(tmp_path).upload_dir)

        response = upload(client, "malware.exe", b"MZ")

        assert response.status_code == 422
        body = response.json()
        assert body["error"]["type"] == "UnsupportedFormatError"
        assert "allowed" in body["error"]["message"]
        assert fake.calls == []
        assert len(store) == 0
        assert not upload_dir.exists()

    def test_oversized_file_is_rejected_and_removed(self, tmp_path: Path) -> None:
        client, fake, store, _ = make_client(
            tmp_path, max_file_size_mb=1, raise_server_exceptions=False
        )
        upload_dir = Path(make_settings(tmp_path).upload_dir)

        response = upload(client, "big.txt", b"x" * (1024 * 1024 + 1))

        assert response.status_code == 422
        body = response.json()
        assert body["error"]["type"] == "ValidationError"
        assert "maximum size" in body["error"]["message"]
        assert fake.calls == []
        assert len(store) == 0
        assert upload_dir.is_dir()
        assert stored_files(upload_dir) == []

    def test_empty_file_is_rejected_and_removed(self, tmp_path: Path) -> None:
        client, fake, store, _ = make_client(tmp_path)
        upload_dir = Path(make_settings(tmp_path).upload_dir)

        response = upload(client, "empty.txt", b"")

        assert response.status_code == 422
        assert response.json()["error"]["type"] == "ValidationError"
        assert "empty" in response.json()["error"]["message"]
        assert fake.calls == []
        assert len(store) == 0
        assert stored_files(upload_dir) == []

    def test_empty_filename_uses_validation_envelope(self, tmp_path: Path) -> None:
        # Multipart parses an empty filename as a plain form field, so FastAPI
        # rejects it before the endpoint runs - and the envelope must stay
        # JSON-serializable even though ctx carries a ValueError.
        client, fake, _, _ = make_client(tmp_path)

        response = upload(client, "", b"data")

        assert response.status_code == 422
        body = response.json()
        assert body["error"]["type"] == "RequestValidationError"
        assert body["error"]["status_code"] == 422
        assert isinstance(body["error"]["details"], list)
        assert fake.calls == []

    def test_blank_filename_is_rejected(self, tmp_path: Path) -> None:
        client, fake, _, _ = make_client(tmp_path)

        response = upload(client, "   ", b"data")

        assert response.status_code == 422
        assert response.json()["error"]["type"] == "ValidationError"
        assert "filename" in response.json()["error"]["message"]
        assert fake.calls == []

    def test_missing_file_field_uses_validation_envelope(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path)

        response = client.post("/documents")

        assert response.status_code == 422
        body = response.json()
        assert body["error"]["type"] == "RequestValidationError"
        assert body["error"]["status_code"] == 422
        assert isinstance(body["error"]["details"], list)

    def test_upload_dir_conflict_maps_to_pipeline_error(self, tmp_path: Path) -> None:
        blocker = tmp_path / "uploads"
        blocker.write_text("not a dir", encoding="utf-8")
        client, fake, _, _ = make_client(tmp_path, raise_server_exceptions=False)

        response = upload(client)

        assert response.status_code == 500
        body = response.json()
        assert body["error"]["type"] == "PipelineError"
        assert "upload" in body["error"]["message"].lower()
        assert fake.calls == []


class TestBackgroundJob:
    def test_pipeline_exception_marks_job_failed(self, tmp_path: Path) -> None:
        fake = FakePipeline(error=LoadError("broken PDF"))
        client, _, store, _ = make_client(tmp_path, pipeline=fake)

        response = upload(client, "broken.pdf", b"%PDF-broken")

        assert response.status_code == 202
        job = store.get(response.json()["job_id"])
        assert job is not None
        assert job.status == JOB_FAILED
        assert job.error == "LoadError: broken PDF"
        assert job.finished_at
        # The stored upload is kept for retry/review rather than deleted.
        upload_dir = Path(make_settings(tmp_path).upload_dir)
        assert stored_files(upload_dir)

    def test_unexpected_exception_marks_job_failed(self, tmp_path: Path) -> None:
        fake = FakePipeline(error=RuntimeError("boom"))
        client, _, store, _ = make_client(tmp_path, pipeline=fake)

        response = upload(client)

        assert response.status_code == 202
        job = store.get(response.json()["job_id"])
        assert job is not None
        assert job.status == JOB_FAILED
        assert job.error == "RuntimeError: boom"

    def test_failed_file_result_marks_job_failed(self, tmp_path: Path) -> None:
        result = PipelineRunResult(
            files=1,
            failed=1,
            file_results=[
                FileResult(source="doc", success=False, error="LoadError: corrupted")
            ],
        )
        client, _, store, _ = make_client(tmp_path, pipeline=FakePipeline(result=result))

        response = upload(client)

        assert response.status_code == 202
        job = store.get(response.json()["job_id"])
        assert job is not None
        assert job.status == JOB_FAILED
        assert job.error is not None
        assert "1 file(s)" in job.error
        assert "LoadError: corrupted" in job.error
        assert job.result is not None
        assert job.result["failed"] == 1


class TestDocumentListing:
    def test_empty_list(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path)

        response = client.get("/documents")

        assert response.status_code == 200
        assert response.json() == {"documents": [], "total": 0}

    def test_lists_newest_first_with_filter_and_limit(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path)
        first = upload(client, "first.txt", b"one").json()
        second = upload(client, "second.txt", b"two").json()

        body = client.get("/documents").json()

        assert [doc["job_id"] for doc in body["documents"]] == [
            second["job_id"],
            first["job_id"],
        ]
        assert body["total"] == 2

        filtered = client.get("/documents", params={"status": "succeeded"}).json()
        assert filtered["total"] == 2

        limited = client.get("/documents", params={"limit": 1}).json()
        assert [doc["job_id"] for doc in limited["documents"]] == [second["job_id"]]

    @pytest.mark.parametrize(
        "params", [{"status": "bogus"}, {"limit": 0}, {"limit": 1001}]
    )
    def test_invalid_query_params(self, tmp_path: Path, params: dict[str, object]) -> None:
        client, _, _, _ = make_client(tmp_path)

        response = client.get("/documents", params=params)

        assert response.status_code == 422
        assert "error" in response.json()


class TestJobStatus:
    def test_get_job(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path)
        job_id = upload(client).json()["job_id"]

        response = client.get(f"/jobs/{job_id}")

        assert response.status_code == 200
        body = response.json()
        assert body["job_id"] == job_id
        assert body["status"] == JOB_SUCCEEDED
        assert body["result"]["written"] == 2

    def test_unknown_job_is_404(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path)

        response = client.get(
            "/jobs/missing", headers={"X-Correlation-ID": "job-404"}
        )

        assert response.status_code == 404
        error = response.json()["error"]
        assert error["type"] == "ResourceNotFoundError"
        assert "missing" in error["message"]
        assert error["status_code"] == 404
        assert error["correlation_id"] == "job-404"


class TestDLQListing:
    def test_unconfigured_returns_empty(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path)

        response = client.get("/documents/dlq")

        assert response.status_code == 200
        assert response.json() == {
            "configured": False,
            "entries": [],
            "total": 0,
            "pending_sources": [],
        }

    def test_entries_and_pending_sources(self, tmp_path: Path) -> None:
        dlq_path = tmp_path / "dlq.jsonl"
        dlq = DeadLetterQueue(dlq_path)
        dlq.append(DLQEntry(source="a.pdf", error="LoadError: broken"))
        dlq.append(DLQEntry(source="a.pdf", error="LoadError: broken"))  # deduplicated
        dlq.append(DLQEntry(source="b.txt", error="EmbeddingError: down"))
        client, _, _, _ = make_client(tmp_path, dlq_path=str(dlq_path))

        body = client.get("/documents/dlq").json()

        assert body["configured"] is True
        assert body["total"] == 2
        assert [entry["source"] for entry in body["entries"]] == ["a.pdf", "b.txt"]
        assert body["pending_sources"] == ["a.pdf", "b.txt"]
        assert body["entries"][0]["error_type"] == "LoadError"


class TestDLQReplay:
    def test_unconfigured_queue_is_409(self, tmp_path: Path) -> None:
        client, fake, _, _ = make_client(tmp_path)

        response = client.post("/documents/dlq/retry")

        assert response.status_code == 409
        assert response.json()["error"]["type"] == "ConflictError"
        assert fake.replay_calls == 0

    def test_replay_returns_aggregate_and_pending_sources(self, tmp_path: Path) -> None:
        dlq_path = tmp_path / "dlq.jsonl"
        DeadLetterQueue(dlq_path).append(
            DLQEntry(source="a.pdf", error="LoadError: broken")
        )
        fake = FakePipeline(
            replay_result=PipelineRunResult(
                files=2,
                succeeded=1,
                failed=1,
                chunks=3,
                written=3,
                file_results=[
                    FileResult(source="a.pdf", success=True, chunks=3, written=3),
                    FileResult(source="b.txt", success=False, error="LoadError: missing"),
                ],
            )
        )
        client, _, _, _ = make_client(
            tmp_path, pipeline=fake, dlq_path=str(dlq_path)
        )

        response = client.post("/documents/dlq/retry")

        assert response.status_code == 200
        body = response.json()
        assert body["replayed"] == 2
        assert body["succeeded"] == 1
        assert body["failed"] == 1
        assert body["pending_sources"] == ["a.pdf"]
        assert body["results"] == [
            {
                "source": "a.pdf",
                "success": True,
                "chunks": 3,
                "written": 3,
                "updated": 0,
                "skipped": 0,
                "resumed": False,
                "error": None,
            },
            {
                "source": "b.txt",
                "success": False,
                "chunks": 0,
                "written": 0,
                "updated": 0,
                "skipped": 0,
                "resumed": False,
                "error": "LoadError: missing",
            },
        ]
        assert fake.replay_calls == 1

    def test_replay_is_listed_in_openapi(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path, dlq_path=str(tmp_path / "dlq.jsonl"))

        schema = client.get("/openapi.json").json()

        assert "post" in schema["paths"]["/documents/dlq/retry"]


class TestDeleteDocument:
    def test_unknown_job_is_404(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path)

        response = client.delete("/documents/missing")

        assert response.status_code == 404
        assert response.json()["error"]["type"] == "ResourceNotFoundError"

    @pytest.mark.parametrize("job_status", [JOB_QUEUED, JOB_RUNNING])
    def test_active_job_is_409(
        self, tmp_path: Path, job_status: str
    ) -> None:
        stored = upload_dir(tmp_path) / "doc.txt"
        stored.parent.mkdir(parents=True)
        stored.write_bytes(b"x")
        store = JobStore()
        job = store.create(filename="doc.txt", stored_path=str(stored), size_bytes=1)
        if job_status == JOB_RUNNING:
            store.mark_running(job.job_id)
        client, _, _, _ = make_client(tmp_path, job_store=store)

        response = client.delete(f"/documents/{job.job_id}")

        assert response.status_code == 409
        assert response.json()["error"]["type"] == "ConflictError"
        assert store.get(job.job_id) is not None
        assert stored.exists()

    def test_completed_job_removes_file_vectors_dlq_and_record(
        self, tmp_path: Path
    ) -> None:
        dlq_path = tmp_path / "dlq.jsonl"
        vectors = FakeVectorStore(deleted=3)
        client, _, store, _ = make_client(
            tmp_path, dlq_path=str(dlq_path), vector_store=vectors
        )
        job_id = upload(client).json()["job_id"]
        job = store.get(job_id)
        assert job is not None
        stored = Path(job.stored_path)
        assert stored.is_file()
        DeadLetterQueue(dlq_path).append(
            DLQEntry(source=str(stored), error="LoadError: x")
        )

        response = client.delete(f"/documents/{job_id}")

        assert response.status_code == 200
        assert response.json() == {
            "job_id": job_id,
            "deleted": True,
            "file_removed": True,
            "vectors_deleted": 3,
            "dlq_entries_removed": 1,
        }
        assert vectors.sources == [str(stored)]
        assert not stored.exists()
        assert store.get(job_id) is None
        assert DeadLetterQueue(dlq_path).entries() == []
        assert client.delete(f"/documents/{job_id}").status_code == 404

    def test_missing_stored_file_is_reported(self, tmp_path: Path) -> None:
        store = JobStore()
        job = store.create(
            filename="gone.txt",
            stored_path=str(upload_dir(tmp_path) / "gone.txt"),
            size_bytes=1,
        )
        store.mark_succeeded(job.job_id)
        client, _, _, _ = make_client(tmp_path, job_store=store)

        response = client.delete(f"/documents/{job.job_id}")

        assert response.status_code == 200
        assert response.json()["file_removed"] is False

    def test_refuses_to_delete_outside_upload_dir(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside.txt"
        outside.write_bytes(b"x")
        store = JobStore()
        job = store.create(filename="outside.txt", stored_path=str(outside), size_bytes=1)
        store.mark_succeeded(job.job_id)
        client, _, _, _ = make_client(
            tmp_path, job_store=store, raise_server_exceptions=False
        )

        response = client.delete(f"/documents/{job.job_id}")

        assert response.status_code == 500
        assert response.json()["error"]["type"] == "PipelineError"
        assert outside.exists()
        assert store.get(job.job_id) is not None

    def test_vector_failure_keeps_job_and_file(self, tmp_path: Path) -> None:
        vectors = FakeVectorStore(error=VectorStoreError("db down"))
        client, _, store, _ = make_client(
            tmp_path, vector_store=vectors, raise_server_exceptions=False
        )
        job_id = upload(client).json()["job_id"]
        job = store.get(job_id)
        assert job is not None
        stored = Path(job.stored_path)

        response = client.delete(f"/documents/{job_id}")

        assert response.status_code == 503
        assert response.json()["error"]["type"] == "VectorStoreError"
        assert store.get(job_id) is not None
        assert stored.exists()


class TestAppWiring:
    def test_default_job_store_is_created(self, tmp_path: Path) -> None:
        app = create_app(make_settings(tmp_path))

        assert isinstance(app.state.job_store, JobStore)
        assert app.state.ingestion_pipeline is None
        assert app.state.vector_store is None

    def test_injected_job_store_is_reused(self, tmp_path: Path) -> None:
        store = JobStore()

        app = create_app(make_settings(tmp_path), job_store=store)

        assert app.state.job_store is store

    def test_rejects_invalid_pipeline(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="ingestion_pipeline"):
            create_app(make_settings(tmp_path), ingestion_pipeline=object())

    def test_rejects_invalid_job_store(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="job_store"):
            create_app(make_settings(tmp_path), job_store=object())  # type: ignore[arg-type]

    def test_rejects_invalid_vector_store(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="vector_store"):
            create_app(make_settings(tmp_path), vector_store=object())

    def test_real_pipeline_is_built_lazily(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = FakePipeline()
        monkeypatch.setattr(
            "src.airag.api.deps.build_ingestion_pipeline",
            lambda settings, **kwargs: fake,
        )
        app = create_app(make_settings(tmp_path))
        client = TestClient(app)

        response = upload(client)

        assert response.status_code == 202
        assert fake.calls
        assert app.state.ingestion_pipeline is fake

    def test_openapi_contains_documents_endpoint(self, tmp_path: Path) -> None:
        client, _, _, _ = make_client(tmp_path)

        schema = client.get("/openapi.json").json()

        assert "/documents" in schema["paths"]
        assert "post" in schema["paths"]["/documents"]
        assert "get" in schema["paths"]["/documents"]
        assert "delete" in schema["paths"]["/documents/{job_id}"]
        assert "get" in schema["paths"]["/documents/dlq"]
        assert "get" in schema["paths"]["/jobs/{job_id}"]
        request_ref = schema["paths"]["/documents"]["post"]["requestBody"]["content"][
            "multipart/form-data"
        ]["schema"]
        assert request_ref

    def test_lifespan_runs_startup_and_shutdown(self, tmp_path: Path) -> None:
        app = create_app(make_settings(tmp_path))

        with TestClient(app) as client:
            assert client.get("/healthz").status_code == 200
