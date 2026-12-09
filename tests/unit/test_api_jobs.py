"""Unit tests for the in-memory ingestion job registry (step 8.2)."""

from __future__ import annotations

import threading

import pytest

from src.airag.api.jobs import (
    JOB_FAILED,
    JOB_QUEUED,
    JOB_RUNNING,
    JOB_SUCCEEDED,
    JobRecord,
    JobStore,
)


def make_store(**kwargs: object) -> JobStore:
    return JobStore(**kwargs)  # type: ignore[arg-type]


def make_job(store: JobStore, name: str = "doc.txt", size: int = 5) -> JobRecord:
    return store.create(
        filename=name,
        stored_path=f"/tmp/{name}",
        size_bytes=size,
        content_type="text/plain",
    )


class TestJobRecord:
    def test_to_dict_exposes_client_fields_only(self) -> None:
        record = JobRecord(
            job_id="abc",
            filename="doc.txt",
            stored_path="C:/secret/doc.txt",
            size_bytes=5,
        )

        payload = record.to_dict()

        assert payload["job_id"] == "abc"
        assert payload["status"] == JOB_QUEUED
        assert payload["filename"] == "doc.txt"
        assert payload["size_bytes"] == 5
        assert "stored_path" not in payload
        assert "C:/secret" not in str(payload)


class TestJobStoreLifecycle:
    @pytest.mark.parametrize("max_entries", [0, -1, True, "10"])
    def test_rejects_invalid_max_entries(self, max_entries: object) -> None:
        with pytest.raises(ValueError, match="positive integer"):
            make_store(max_entries=max_entries)

    def test_create_returns_queued_snapshot(self) -> None:
        store = make_store()

        record = make_job(store, "notes.md", 11)

        assert record.status == JOB_QUEUED
        assert record.filename == "notes.md"
        assert record.stored_path == "/tmp/notes.md"
        assert record.size_bytes == 11
        assert record.content_type == "text/plain"
        assert record.created_at
        assert record.started_at is None
        assert record.finished_at is None
        assert len(store) == 1

    def test_create_generates_unique_ids(self) -> None:
        store = make_store()

        ids = {make_job(store).job_id for _ in range(20)}

        assert len(ids) == 20

    def test_get_unknown_returns_none(self) -> None:
        assert make_store().get("missing") is None

    def test_get_returns_a_copy(self) -> None:
        store = make_store()
        created = make_job(store)

        snapshot = store.get(created.job_id)
        assert snapshot is not None
        snapshot.status = JOB_FAILED
        snapshot.filename = "mutated.txt"

        stored = store.get(created.job_id)
        assert stored is not None
        assert stored.status == JOB_QUEUED
        assert stored.filename == "doc.txt"

    def test_mark_running(self) -> None:
        store = make_store()
        job = make_job(store)

        updated = store.mark_running(job.job_id)

        assert updated is not None
        assert updated.status == JOB_RUNNING
        assert updated.started_at
        assert updated.error is None

    def test_mark_running_clears_previous_error(self) -> None:
        store = make_store()
        job = make_job(store)
        store.mark_failed(job.job_id, "boom")

        updated = store.mark_running(job.job_id)

        assert updated is not None
        assert updated.error is None
        assert updated.status == JOB_RUNNING

    @pytest.mark.parametrize("method", ["mark_running", "mark_succeeded", "mark_failed"])
    def test_updates_unknown_job_return_none(self, method: str) -> None:
        store = make_store()

        if method == "mark_failed":
            result = store.mark_failed("missing", "error")
        else:
            result = getattr(store, method)("missing")

        assert result is None

    def test_mark_succeeded(self) -> None:
        store = make_store()
        job = make_job(store)

        updated = store.mark_succeeded(job.job_id, {"written": 3})

        assert updated is not None
        assert updated.status == JOB_SUCCEEDED
        assert updated.finished_at
        assert updated.result == {"written": 3}
        assert updated.error is None

    def test_mark_failed(self) -> None:
        store = make_store()
        job = make_job(store)

        updated = store.mark_failed(job.job_id, "LoadError: broken", {"failed": 1})

        assert updated is not None
        assert updated.status == JOB_FAILED
        assert updated.finished_at
        assert updated.error == "LoadError: broken"
        assert updated.result == {"failed": 1}

    def test_clear_removes_all_jobs(self) -> None:
        store = make_store()
        make_job(store)

        store.clear()

        assert len(store) == 0

    def test_delete_removes_and_returns_snapshot(self) -> None:
        store = make_store()
        job = make_job(store)

        deleted = store.delete(job.job_id)

        assert deleted is not None
        assert deleted.job_id == job.job_id
        assert deleted.filename == "doc.txt"
        assert store.get(job.job_id) is None
        assert len(store) == 0

    def test_delete_unknown_returns_none(self) -> None:
        assert make_store().delete("missing") is None


class TestJobStoreListing:
    def test_list_is_newest_first(self) -> None:
        store = make_store()
        first = make_job(store, "first.txt")
        second = make_job(store, "second.txt")

        records = store.list()

        assert [record.job_id for record in records] == [second.job_id, first.job_id]

    def test_list_filters_by_status(self) -> None:
        store = make_store()
        queued = make_job(store)
        running = make_job(store)
        store.mark_running(running.job_id)

        records = store.list(status=JOB_RUNNING)

        assert [record.job_id for record in records] == [running.job_id]
        assert store.list(status=JOB_QUEUED)[0].job_id == queued.job_id

    def test_list_limit(self) -> None:
        store = make_store()
        make_job(store, "a.txt")
        newest = make_job(store, "b.txt")

        records = store.list(limit=1)

        assert [record.job_id for record in records] == [newest.job_id]
        assert store.list(limit=0) == []

    def test_list_rejects_negative_limit(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            make_store().list(limit=-1)


class TestJobStoreEviction:
    def test_evicts_oldest_terminal_job_when_full(self) -> None:
        store = make_store(max_entries=2)
        first = make_job(store)
        second = make_job(store)
        store.mark_succeeded(first.job_id)
        store.mark_succeeded(second.job_id)

        third = make_job(store)

        assert len(store) == 2
        assert store.get(first.job_id) is None
        assert store.get(second.job_id) is not None
        assert store.get(third.job_id) is not None

    def test_never_evicts_active_jobs(self) -> None:
        store = make_store(max_entries=1)
        first = make_job(store)
        second = make_job(store)

        assert len(store) == 2
        assert store.get(first.job_id) is not None
        assert store.get(second.job_id) is not None


class TestJobStoreConcurrency:
    def test_concurrent_creates_are_all_registered(self) -> None:
        store = make_store(max_entries=1000)
        created: list[str] = []
        lock = threading.Lock()

        def worker() -> None:
            local = [make_job(store).job_id for _ in range(25)]
            with lock:
                created.extend(local)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert len(created) == 200
        assert len(set(created)) == 200
        assert len(store) == 200
