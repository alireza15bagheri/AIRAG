"""Unit tests for upload helpers (step 8.2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.airag.api.routers.documents import (
    _remove_stored_file,
    _safe_filename,
    _stored_name,
    _stream_upload,
)
from src.airag.ingestion.exceptions import PipelineError, ValidationError


class FakeUpload:
    """Duck-typed ``UploadFile`` for direct helper tests."""

    def __init__(self, payload: bytes = b"data") -> None:
        self.payload = payload
        self.closed = False

    async def read(self, size: int = -1) -> bytes:
        data, self.payload = self.payload[:size], self.payload[size:]
        return data

    async def close(self) -> None:
        self.closed = True


class TestSafeFilename:
    @pytest.mark.parametrize("name", ["bad\x01name.txt", "bad\x00name.txt"])
    def test_control_characters_are_rejected(self, name: str) -> None:
        with pytest.raises(ValidationError, match="control characters"):
            _safe_filename(name)

    @pytest.mark.parametrize("name", ["", "   ", ".", "..", "dir/.."])
    def test_unusable_names_are_rejected(self, name: str) -> None:
        with pytest.raises(ValidationError, match="Invalid upload filename"):
            _safe_filename(name)

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("notes.txt", "notes.txt"),
            ("../../evil.txt", "evil.txt"),
            ("..\\..\\evil.txt", "evil.txt"),
            ("C:\\temp\\evil.txt", "evil.txt"),
        ],
    )
    def test_directories_are_stripped(self, name: str, expected: str) -> None:
        assert _safe_filename(name) == expected


class TestStoredName:
    def test_is_unique_and_capped(self) -> None:
        first = _stored_name("a" * 300 + ".txt")
        second = _stored_name("a" * 300 + ".txt")

        assert first != second
        assert first.endswith(".txt")
        assert len(first) <= 200

    def test_preserves_short_names(self) -> None:
        stored = _stored_name("notes.md")

        assert stored.endswith("_notes.md")
        assert len(stored) == 32 + 1 + len("notes.md")


class TestStreamUpload:
    async def test_writes_payload_and_closes(self, tmp_path: Path) -> None:
        upload = FakeUpload(b"hello world")
        destination = tmp_path / "doc.txt"

        size = await _stream_upload(upload, destination, max_bytes=1024)

        assert size == 11
        assert destination.read_bytes() == b"hello world"
        assert upload.closed

    async def test_oversized_payload_is_removed(self, tmp_path: Path) -> None:
        upload = FakeUpload(b"x" * 10)
        destination = tmp_path / "doc.txt"

        with pytest.raises(ValidationError, match="maximum size"):
            await _stream_upload(upload, destination, max_bytes=9)

        assert not destination.exists()
        assert upload.closed

    async def test_empty_payload_is_removed(self, tmp_path: Path) -> None:
        upload = FakeUpload(b"")
        destination = tmp_path / "doc.txt"

        with pytest.raises(ValidationError, match="empty"):
            await _stream_upload(upload, destination, max_bytes=9)

        assert not destination.exists()
        assert upload.closed

    async def test_os_error_is_mapped_and_closed(self, tmp_path: Path) -> None:
        upload = FakeUpload(b"data")
        destination = tmp_path / "missing" / "doc.txt"

        with pytest.raises(PipelineError, match="Could not store uploaded file"):
            await _stream_upload(upload, destination, max_bytes=1024)

        assert upload.closed


class TestRemoveStoredFile:
    def test_removes_file(self, tmp_path: Path) -> None:
        upload_dir = tmp_path / "uploads"
        upload_dir.mkdir()
        target = upload_dir / "doc.txt"
        target.write_bytes(b"x")

        assert _remove_stored_file(str(target), upload_dir) is True
        assert not target.exists()

    def test_missing_file_returns_false(self, tmp_path: Path) -> None:
        assert (
            _remove_stored_file(str(tmp_path / "uploads" / "gone.txt"), tmp_path / "uploads")
            is False
        )

    def test_rejects_paths_outside_upload_dir(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside.txt"
        outside.write_bytes(b"x")

        with pytest.raises(PipelineError, match="outside upload_dir"):
            _remove_stored_file(str(outside), tmp_path / "uploads")

        assert outside.exists()

    def test_resolve_failure_is_mapped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(self: Path) -> Path:
            raise OSError("cannot resolve")

        monkeypatch.setattr(Path, "resolve", boom)

        with pytest.raises(PipelineError, match="Could not resolve"):
            _remove_stored_file(str(tmp_path / "doc.txt"), tmp_path)

    def test_unlink_failure_is_mapped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        upload_dir = tmp_path / "uploads"
        upload_dir.mkdir()
        target = upload_dir / "doc.txt"
        target.write_bytes(b"x")

        def boom(self: Path, missing_ok: bool = False) -> None:
            raise OSError("locked")

        monkeypatch.setattr(Path, "unlink", boom)

        with pytest.raises(PipelineError, match="Could not delete"):
            _remove_stored_file(str(target), upload_dir)
