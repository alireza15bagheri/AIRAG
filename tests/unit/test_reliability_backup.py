"""Unit tests for checksummed backup and restore bundles (step 11.4).

Everything uses temporary files and the standard library; no ChromaDB client,
embedding model, Ollama request or Docker daemon is involved.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

import src.airag.reliability.backup as backup_module
from src.airag.ingestion.exceptions import BackupError
from src.airag.reliability.backup import (
    BACKUP_FORMAT_VERSION,
    BACKUP_MANIFEST_NAME,
    BackupFile,
    BackupManifest,
    BackupSource,
    BackupSourceEntry,
    RestoreReport,
    create_backup,
    inspect_backup,
    restore_backup,
    verify_backup,
)
from src.airag.reliability.cli import create_parser, main


def make_sources(tmp_path: Path) -> tuple[dict[str, Path], dict[str, bytes]]:
    chroma = tmp_path / "chroma"
    (chroma / "nested").mkdir(parents=True)
    (chroma / "chroma.sqlite3").write_bytes(b"sqlite-bytes")
    (chroma / "nested" / "segment.bin").write_bytes(b"\x00\x01\x02")
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text('{"version": 1, "completed": {}}', encoding="utf-8")
    expected = {
        "chroma/chroma.sqlite3": b"sqlite-bytes",
        "chroma/nested/segment.bin": b"\x00\x01\x02",
    }
    return {"chroma": chroma, "checkpoint": checkpoint}, expected


def make_archive(path: Path, manifest: dict[str, object], files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr(BACKUP_MANIFEST_NAME, json.dumps(manifest))


def manifest_payload(
    *,
    name: str = "checkpoint",
    kind: str = "file",
    relative_path: str = "checkpoint.json",
    data: bytes = b"{}",
    archive_path: str | None = None,
    sha256: str | None = None,
    size_bytes: int | None = None,
) -> dict[str, object]:
    resolved_archive = archive_path or f"data/{name}/{relative_path}"
    return {
        "format_version": BACKUP_FORMAT_VERSION,
        "created_at": "2026-12-15T00:00:00+00:00",
        "sources": [
            {
                "name": name,
                "kind": kind,
                "files": [
                    {
                        "relative_path": relative_path,
                        "archive_path": resolved_archive,
                        "size_bytes": len(data) if size_bytes is None else size_bytes,
                        "sha256": sha256 or hashlib.sha256(data).hexdigest(),
                    }
                ],
            }
        ],
    }


class TestBackupSourceValidation:
    def test_infers_directory_and_file_kinds(self, tmp_path: Path) -> None:
        directory = tmp_path / "data"
        directory.mkdir()
        file = tmp_path / "state.json"
        file.write_text("{}", encoding="utf-8")

        assert BackupSource("data", directory).kind == "directory"
        assert BackupSource("state", file).kind == "file"

    def test_rejects_missing_source(self, tmp_path: Path) -> None:
        with pytest.raises(BackupError, match="does not exist"):
            BackupSource("missing", tmp_path / "missing")

    def test_rejects_invalid_name(self, tmp_path: Path) -> None:
        file = tmp_path / "state.json"
        file.write_text("{}", encoding="utf-8")

        for name in ("", "a/b", "../x", ".hidden", "with space"):
            with pytest.raises(BackupError, match="source names"):
                BackupSource(name, file)

    def test_rejects_kind_mismatch(self, tmp_path: Path) -> None:
        file = tmp_path / "state.json"
        file.write_text("{}", encoding="utf-8")
        directory = tmp_path / "data"
        directory.mkdir()

        with pytest.raises(BackupError, match="not a directory"):
            BackupSource("state", file, kind="directory")
        with pytest.raises(BackupError, match="not a file"):
            BackupSource("data", directory, kind="file")

    def test_rejects_unknown_kind(self, tmp_path: Path) -> None:
        file = tmp_path / "state.json"
        file.write_text("{}", encoding="utf-8")

        with pytest.raises(BackupError, match="kind must be one of"):
            BackupSource("state", file, kind="archive")

    def test_rejects_symlink_source(self, tmp_path: Path) -> None:
        file = tmp_path / "state.json"
        file.write_text("{}", encoding="utf-8")
        link = tmp_path / "link.json"
        try:
            link.symlink_to(file)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are unavailable on this platform")

        with pytest.raises(BackupError, match="symlink"):
            BackupSource("state", link)

    def test_rejects_symlink_source_without_os_support(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        file = tmp_path / "state.json"
        file.write_text("{}", encoding="utf-8")
        monkeypatch.setattr(Path, "is_symlink", lambda self: self == file)

        with pytest.raises(BackupError, match="symlink"):
            BackupSource("state", file)


class TestBackupValues:
    def test_backup_file_rejects_unsafe_paths_and_hashes(self) -> None:
        with pytest.raises(BackupError, match="Unsafe"):
            BackupFile("../x", "data/x", 1, "a" * 64)
        with pytest.raises(BackupError, match="Unsafe"):
            BackupFile("x", "/data/x", 1, "a" * 64)
        with pytest.raises(BackupError, match="Unsafe"):
            BackupFile("x", "data\\x", 1, "a" * 64)
        with pytest.raises(BackupError, match="Unsafe"):
            BackupFile("C:x", "data/x", 1, "a" * 64)
        with pytest.raises(BackupError, match="SHA-256"):
            BackupFile("x", "data/x", 1, "nope")
        with pytest.raises(BackupError, match="non-negative"):
            BackupFile("x", "data/x", -1, "a" * 64)
        with pytest.raises(BackupError, match="must be strings"):
            BackupFile(None, "data/x", 1, "a" * 64)  # type: ignore[arg-type]
        with pytest.raises(BackupError, match="must not be empty"):
            BackupFile("", "data/x", 1, "a" * 64)

    def test_source_entry_rejects_multiple_files_for_file_kind(self) -> None:
        item = BackupFile("x", "data/x/x", 1, "a" * 64)
        with pytest.raises(BackupError, match="at most one"):
            BackupSourceEntry("x", "file", (item, item))

    def test_manifest_source_lookup_and_totals(self) -> None:
        item = BackupFile("x", "data/x/x", 4, "a" * 64)
        manifest = BackupManifest(
            created_at="now", sources=(BackupSourceEntry("x", "file", (item,)),)
        )

        assert manifest.total_files == 1
        assert manifest.total_bytes == 4
        assert manifest.source("x").name == "x"
        with pytest.raises(BackupError, match="does not contain"):
            manifest.source("missing")

    def test_manifest_round_trip(self) -> None:
        manifest = BackupManifest(
            created_at="now",
            sources=(
                BackupSourceEntry(
                    "x",
                    "file",
                    (BackupFile("x", "data/x/x", 1, "a" * 64),),
                ),
            ),
        )

        assert BackupManifest.from_dict(manifest.to_dict()) == manifest

    def test_manifest_validation(self) -> None:
        item = BackupFile("x", "data/x/x", 1, "a" * 64)
        with pytest.raises(BackupError, match="at least one source"):
            BackupManifest(created_at="now", sources=())
        with pytest.raises(BackupError, match="created_at"):
            BackupManifest(created_at="   ", sources=(BackupSourceEntry("x", "file", (item,)),))
        with pytest.raises(BackupError, match="format version"):
            BackupManifest(
                format_version=99,
                created_at="now",
                sources=(BackupSourceEntry("x", "file", (item,)),),
            )
        with pytest.raises(BackupError, match="duplicate source names"):
            BackupManifest(
                created_at="now",
                sources=(
                    BackupSourceEntry("x", "file", (item,)),
                    BackupSourceEntry("x", "file", (item,)),
                ),
            )
        with pytest.raises(BackupError, match="does not match source"):
            BackupManifest(
                created_at="now",
                sources=(
                    BackupSourceEntry(
                        "x",
                        "file",
                        (BackupFile("x", "data/other/x", 1, "a" * 64),),
                    ),
                ),
            )

    def test_restore_report_to_dict(self) -> None:
        report = RestoreReport(("a", "b"), 3, 10)

        assert report.to_dict() == {
            "restored_sources": ["a", "b"],
            "files_restored": 3,
            "bytes_restored": 10,
        }


class TestCreateBackup:
    def test_creates_checksummed_directory_and_file_sources(
        self, tmp_path: Path
    ) -> None:
        sources, expected = make_sources(tmp_path)
        archive = tmp_path / "backup.zip"

        manifest = create_backup(
            archive, sources, created_at="2026-12-15T00:00:00+00:00"
        )

        assert manifest.format_version == BACKUP_FORMAT_VERSION
        assert manifest.created_at == "2026-12-15T00:00:00+00:00"
        assert [source.name for source in manifest.sources] == ["chroma", "checkpoint"]
        assert manifest.total_files == 3
        assert archive.is_file()

        with zipfile.ZipFile(archive) as bundle:
            assert BACKUP_MANIFEST_NAME in bundle.namelist()
            assert bundle.read("data/chroma/chroma.sqlite3") == expected["chroma/chroma.sqlite3"]
            assert bundle.read("data/checkpoint/checkpoint.json").startswith(b'{"version"')

        assert inspect_backup(archive) == manifest
        assert verify_backup(archive) == manifest

    def test_accepts_backup_source_objects(self, tmp_path: Path) -> None:
        sources, _ = make_sources(tmp_path)
        archive = tmp_path / "backup.zip"

        manifest = create_backup(
            archive,
            [
                BackupSource("chroma", sources["chroma"]),
                BackupSource("checkpoint", sources["checkpoint"]),
            ],
        )

        assert {source.name for source in manifest.sources} == {"chroma", "checkpoint"}

    def test_empty_directory_round_trips(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        archive = tmp_path / "backup.zip"
        create_backup(archive, {"empty": empty})

        target = tmp_path / "restored-empty"
        report = restore_backup(archive, {"empty": target})

        assert target.is_dir()
        assert list(target.iterdir()) == []
        assert report.files_restored == 0

    def test_rejects_empty_sources(self, tmp_path: Path) -> None:
        with pytest.raises(BackupError, match="At least one"):
            create_backup(tmp_path / "backup.zip", {})

    def test_rejects_duplicate_source_names(self, tmp_path: Path) -> None:
        sources, _ = make_sources(tmp_path)
        with pytest.raises(BackupError, match="unique"):
            create_backup(
                tmp_path / "backup.zip",
                [
                    BackupSource("same", sources["chroma"]),
                    BackupSource("same", sources["checkpoint"]),
                ],
            )

    def test_existing_destination_requires_overwrite(self, tmp_path: Path) -> None:
        sources, _ = make_sources(tmp_path)
        archive = tmp_path / "backup.zip"
        archive.write_bytes(b"old")

        with pytest.raises(BackupError, match="already exists"):
            create_backup(archive, sources)
        assert archive.read_bytes() == b"old"

        create_backup(archive, sources, overwrite=True)
        assert archive.read_bytes() != b"old"

    def test_destination_cannot_be_a_directory(self, tmp_path: Path) -> None:
        sources, _ = make_sources(tmp_path)
        with pytest.raises(BackupError, match="is a directory"):
            create_backup(tmp_path, sources)

    def test_destination_cannot_live_inside_a_source(self, tmp_path: Path) -> None:
        sources, _ = make_sources(tmp_path)
        with pytest.raises(BackupError, match="inside a backed-up directory"):
            create_backup(sources["chroma"] / "backup.zip", sources)

    def test_destination_cannot_equal_a_source(self, tmp_path: Path) -> None:
        sources, _ = make_sources(tmp_path)
        with pytest.raises(BackupError, match="differ from every source"):
            create_backup(sources["checkpoint"], sources, overwrite=True)

    def test_rejects_symlink_inside_directory(self, tmp_path: Path) -> None:
        directory = tmp_path / "data"
        directory.mkdir()
        target = tmp_path / "outside.txt"
        target.write_text("outside", encoding="utf-8")
        try:
            (directory / "link.txt").symlink_to(target)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are unavailable on this platform")

        with pytest.raises(BackupError, match="symlink"):
            create_backup(tmp_path / "backup.zip", {"data": directory})

    def test_rejects_symlink_inside_directory_without_os_support(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        directory = tmp_path / "data"
        directory.mkdir()
        entry = directory / "entry.bin"
        entry.write_bytes(b"x")
        original_is_symlink = Path.is_symlink

        def fake_is_symlink(self: Path) -> bool:
            if self == entry:
                return True
            return original_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)

        with pytest.raises(BackupError, match="symlink in a backup"):
            create_backup(tmp_path / "backup.zip", {"data": directory})


class TestInspectAndVerify:
    def test_rejects_missing_and_non_zip_archives(self, tmp_path: Path) -> None:
        with pytest.raises(BackupError, match="Could not read backup"):
            inspect_backup(tmp_path / "missing.zip")
        broken = tmp_path / "broken.zip"
        broken.write_bytes(b"not a zip")
        with pytest.raises(BackupError, match="Could not read backup"):
            inspect_backup(broken)

    def test_rejects_missing_manifest_and_invalid_json(self, tmp_path: Path) -> None:
        missing = tmp_path / "missing-manifest.zip"
        with zipfile.ZipFile(missing, "w") as archive:
            archive.writestr("x", "y")
        with pytest.raises(BackupError, match="missing manifest"):
            inspect_backup(missing)

        invalid = tmp_path / "invalid-manifest.zip"
        with zipfile.ZipFile(invalid, "w") as archive:
            archive.writestr(BACKUP_MANIFEST_NAME, "{")
        with pytest.raises(BackupError, match="Invalid backup manifest"):
            inspect_backup(invalid)

    def test_rejects_missing_and_extra_members(self, tmp_path: Path) -> None:
        source = tmp_path / "state.json"
        source.write_text("{}", encoding="utf-8")
        archive = tmp_path / "backup.zip"
        manifest = create_backup(archive, {"checkpoint": source})

        missing = tmp_path / "missing-member.zip"
        with zipfile.ZipFile(archive) as original, zipfile.ZipFile(missing, "w") as copied:
            for info in original.infolist():
                if info.filename != "data/checkpoint/state.json":
                    copied.writestr(info, original.read(info.filename))
        with pytest.raises(BackupError, match="missing archived file"):
            inspect_backup(missing)

        extra = tmp_path / "extra.zip"
        with zipfile.ZipFile(archive) as original, zipfile.ZipFile(extra, "w") as copied:
            for info in original.infolist():
                copied.writestr(info, original.read(info.filename))
            copied.writestr("unlisted.txt", "x")
        with pytest.raises(BackupError, match="unlisted entries"):
            inspect_backup(extra)
        assert manifest.total_files == 1

    def test_rejects_size_and_checksum_mismatches(self, tmp_path: Path) -> None:
        source = tmp_path / "state.json"
        source.write_text("{}", encoding="utf-8")
        archive = tmp_path / "backup.zip"
        create_backup(archive, {"checkpoint": source})

        size_mismatch = tmp_path / "size.zip"
        with zipfile.ZipFile(archive) as original, zipfile.ZipFile(size_mismatch, "w") as copied:
            for info in original.infolist():
                data = original.read(info.filename)
                if info.filename == "data/checkpoint/state.json":
                    data = b"{} "
                copied.writestr(info, data)
        with pytest.raises(BackupError, match="size mismatch"):
            inspect_backup(size_mismatch)

        checksum = tmp_path / "checksum.zip"
        with zipfile.ZipFile(archive) as original, zipfile.ZipFile(checksum, "w") as copied:
            for info in original.infolist():
                data = original.read(info.filename)
                if info.filename == "data/checkpoint/state.json":
                    data = b"[]"
                copied.writestr(info, data)
        with pytest.raises(BackupError, match="checksum mismatch"):
            verify_backup(checksum)

    def test_rejects_directory_and_symlink_members(self, tmp_path: Path) -> None:
        payload = manifest_payload()
        listed_directory = tmp_path / "listed-directory.zip"
        with zipfile.ZipFile(listed_directory, "w") as archive:
            info = zipfile.ZipInfo("data/checkpoint/checkpoint.json")
            info.external_attr = (0o040755 << 16)
            archive.writestr(info, b"{}")
            archive.writestr(BACKUP_MANIFEST_NAME, json.dumps(payload))
        with pytest.raises(BackupError, match="directory"):
            inspect_backup(listed_directory)

        symlink = tmp_path / "symlink.zip"
        with zipfile.ZipFile(symlink, "w") as archive:
            info = zipfile.ZipInfo("data/checkpoint/checkpoint.json")
            info.external_attr = (0o120777 << 16)
            archive.writestr(info, b"{}")
            archive.writestr(BACKUP_MANIFEST_NAME, json.dumps(payload))
        with pytest.raises(BackupError, match="symlink"):
            inspect_backup(symlink)

    def test_rejects_duplicate_zip_entries(self, tmp_path: Path) -> None:
        payload = manifest_payload()
        archive = tmp_path / "duplicate.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr(BACKUP_MANIFEST_NAME, json.dumps(payload))
            bundle.writestr("data/checkpoint/checkpoint.json", b"{}")
            bundle.writestr("data/checkpoint/checkpoint.json", b"{}")
        with pytest.raises(BackupError, match="duplicate"):
            inspect_backup(archive)

    def test_duplicate_source_archive_paths_are_rejected(self) -> None:
        item = BackupFile("x", "data/x/x", 1, "a" * 64)
        with pytest.raises(BackupError, match="duplicate archive"):
            BackupManifest(
                created_at="now",
                sources=(
                    BackupSourceEntry("x", "directory", (item,)),
                    BackupSourceEntry("y", "directory", (item,)),
                ),
            )


class TestRestoreBackup:
    def test_restores_directory_and_file_sources(self, tmp_path: Path) -> None:
        sources, expected = make_sources(tmp_path)
        archive = tmp_path / "backup.zip"
        create_backup(archive, sources)
        chroma_target = tmp_path / "restored" / "chroma"
        checkpoint_target = tmp_path / "restored" / "checkpoint.json"

        report = restore_backup(
            archive,
            {"chroma": chroma_target, "checkpoint": checkpoint_target},
        )

        assert report.restored_sources == ("chroma", "checkpoint")
        assert report.files_restored == 3
        assert report.bytes_restored > 0
        assert (chroma_target / "chroma.sqlite3").read_bytes() == expected[
            "chroma/chroma.sqlite3"
        ]
        assert (chroma_target / "nested" / "segment.bin").read_bytes() == expected[
            "chroma/nested/segment.bin"
        ]
        assert checkpoint_target.read_text(encoding="utf-8").startswith('{"version"')

    def test_requires_all_targets_and_rejects_unknown_or_duplicate_targets(
        self, tmp_path: Path
    ) -> None:
        sources, _ = make_sources(tmp_path)
        archive = tmp_path / "backup.zip"
        create_backup(archive, sources)

        with pytest.raises(BackupError, match="missing sources"):
            restore_backup(archive, {"chroma": tmp_path / "chroma"})
        with pytest.raises(BackupError, match="unknown sources"):
            restore_backup(
                archive,
                {
                    "chroma": tmp_path / "chroma",
                    "checkpoint": tmp_path / "checkpoint.json",
                    "other": tmp_path / "other",
                },
            )
        with pytest.raises(BackupError, match="unique"):
            restore_backup(
                archive,
                {
                    "chroma": tmp_path / "same",
                    "checkpoint": tmp_path / "same",
                },
            )

    def test_existing_targets_are_protected_without_force(self, tmp_path: Path) -> None:
        sources, _ = make_sources(tmp_path)
        archive = tmp_path / "backup.zip"
        create_backup(archive, sources)
        chroma_target = tmp_path / "chroma-target"
        checkpoint_target = tmp_path / "checkpoint.json"
        chroma_target.mkdir()
        (chroma_target / "keep.txt").write_text("keep", encoding="utf-8")
        checkpoint_target.write_text("keep", encoding="utf-8")

        with pytest.raises(BackupError, match="already exists"):
            restore_backup(
                archive,
                {"chroma": chroma_target, "checkpoint": checkpoint_target},
            )
        assert (chroma_target / "keep.txt").read_text(encoding="utf-8") == "keep"
        assert checkpoint_target.read_text(encoding="utf-8") == "keep"

        report = restore_backup(
            archive,
            {"chroma": chroma_target, "checkpoint": checkpoint_target},
            overwrite=True,
        )

        assert report.files_restored == 3
        assert not (chroma_target / "keep.txt").exists()
        assert (chroma_target / "chroma.sqlite3").is_file()
        assert checkpoint_target.read_text(encoding="utf-8").startswith('{"version"')

    def test_kind_mismatch_is_rejected(self, tmp_path: Path) -> None:
        sources, _ = make_sources(tmp_path)
        archive = tmp_path / "backup.zip"
        create_backup(archive, sources)
        file_target = tmp_path / "not-a-directory"
        file_target.write_text("x", encoding="utf-8")
        checkpoint_target = tmp_path / "checkpoint.json"

        with pytest.raises(BackupError, match="not a directory"):
            restore_backup(
                archive,
                {"chroma": file_target, "checkpoint": checkpoint_target},
                overwrite=True,
            )

        directory_target = tmp_path / "not-a-file"
        directory_target.mkdir()
        with pytest.raises(BackupError, match="not a file"):
            restore_backup(
                archive,
                {"chroma": tmp_path / "chroma", "checkpoint": directory_target},
                overwrite=True,
            )

    def test_checksum_failure_does_not_touch_targets(self, tmp_path: Path) -> None:
        source = tmp_path / "state.json"
        source.write_text("{}", encoding="utf-8")
        archive = tmp_path / "backup.zip"
        create_backup(archive, {"checkpoint": source})
        tampered = tmp_path / "tampered.zip"
        with zipfile.ZipFile(archive) as original, zipfile.ZipFile(tampered, "w") as copied:
            for info in original.infolist():
                data = original.read(info.filename)
                if info.filename == "data/checkpoint/state.json":
                    data = b"[]"
                copied.writestr(info, data)
        target = tmp_path / "checkpoint.json"
        target.write_text("keep", encoding="utf-8")

        with pytest.raises(BackupError, match="checksum mismatch"):
            restore_backup(tampered, {"checkpoint": target}, overwrite=False)
        assert target.read_text(encoding="utf-8") == "keep"

    def test_empty_file_source_is_rejected(self, tmp_path: Path) -> None:
        payload = manifest_payload()
        payload["sources"][0]["files"] = []  # type: ignore[index]
        archive = tmp_path / "empty-file.zip"
        make_archive(archive, payload, {})
        with pytest.raises(BackupError, match="exactly one"):
            restore_backup(archive, {"checkpoint": tmp_path / "checkpoint.json"})


class TestBackupCli:
    def test_backup_inspect_and_restore_round_trip(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        sources, _ = make_sources(tmp_path)
        archive = tmp_path / "backup.zip"
        target = tmp_path / "restored-chroma"

        assert main(
            [
                "backup",
                "-o",
                str(archive),
                "--chroma-dir",
                str(sources["chroma"]),
                "--json",
            ]
        ) == 0
        backup_output = json.loads(capsys.readouterr().out)
        assert backup_output["format_version"] == BACKUP_FORMAT_VERSION

        assert main(["inspect", str(archive)]) == 0
        assert "Backup verified" in capsys.readouterr().out

        assert main(
            [
                "restore",
                str(archive),
                "--chroma-dir",
                str(target),
                "--json",
            ]
        ) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["restored_sources"] == ["chroma"]
        assert (target / "nested" / "segment.bin").read_bytes() == b"\x00\x01\x02"

    def test_cli_errors_are_returned_as_nonzero(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["backup", "-o", str(tmp_path / "backup.zip")]) == 1
        assert "at least one" in capsys.readouterr().err

        assert main(["inspect", str(tmp_path / "missing.zip")]) == 1
        assert "Could not read backup" in capsys.readouterr().err

    def test_parser_accepts_all_source_flags(self, tmp_path: Path) -> None:
        args = create_parser().parse_args(
            [
                "restore",
                "backup.zip",
                "--chroma-dir",
                str(tmp_path / "chroma"),
                "--checkpoint",
                str(tmp_path / "checkpoint.json"),
                "--dlq",
                str(tmp_path / "dlq.jsonl"),
                "--force",
            ]
        )

        assert args.chroma_dir == tmp_path / "chroma"
        assert args.checkpoint == tmp_path / "checkpoint.json"
        assert args.dlq == tmp_path / "dlq.jsonl"
        assert args.force is True

    def test_cli_text_output(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        sources, _ = make_sources(tmp_path)
        archive = tmp_path / "backup.zip"
        restored = tmp_path / "restored-chroma"

        assert main(
            ["backup", "-o", str(archive), "--chroma-dir", str(sources["chroma"])]
        ) == 0
        assert "Backup created" in capsys.readouterr().out

        assert main(["inspect", str(archive)]) == 0
        output = capsys.readouterr().out
        assert "Backup verified" in output
        assert "Format:" in output
        assert "chroma (directory)" in output

        assert main(["inspect", str(archive), "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["format_version"] == BACKUP_FORMAT_VERSION

        assert main(["restore", str(archive), "--chroma-dir", str(restored)]) == 0
        output = capsys.readouterr().out
        assert "Restore complete" in output
        assert "chroma" in output
        assert (restored / "chroma.sqlite3").is_file()

    def test_restore_without_sources_is_an_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        archive = tmp_path / "backup.zip"
        source = tmp_path / "state.json"
        source.write_text("{}", encoding="utf-8")
        create_backup(archive, {"checkpoint": source})

        assert main(["restore", str(archive)]) == 1
        assert "at least one" in capsys.readouterr().err


class TestModuleEntryPoint:
    def test_entry_point_exposes_main(self) -> None:
        from src.airag.reliability import __main__ as entry

        assert entry.main is main


class TestDefensiveValidation:
    def test_backup_file_from_dict_rejects_bad_shapes(self) -> None:
        with pytest.raises(BackupError, match="must be mappings"):
            BackupFile.from_dict("x")
        with pytest.raises(BackupError, match="missing 'relative_path'"):
            BackupFile.from_dict(
                {
                    "archive_path": "data/x/x",
                    "size_bytes": 1,
                    "sha256": "a" * 64,
                }
            )

    def test_source_entry_rejects_bad_shapes(self) -> None:
        with pytest.raises(BackupError, match="kind must be one of"):
            BackupSourceEntry("x", "archive")
        with pytest.raises(BackupError, match="BackupFile instances"):
            BackupSourceEntry("x", "file", (object(),))  # type: ignore[arg-type]
        item = BackupFile("x", "data/x/x", 1, "a" * 64)
        with pytest.raises(BackupError, match="duplicate archive"):
            BackupSourceEntry("x", "directory", (item, item))
        with pytest.raises(BackupError, match="must be mappings"):
            BackupSourceEntry.from_dict("x")
        with pytest.raises(BackupError, match="missing 'kind'"):
            BackupSourceEntry.from_dict({"name": "x", "files": []})
        with pytest.raises(BackupError, match="files must be a list"):
            BackupSourceEntry.from_dict(
                {"name": "x", "kind": "file", "files": {}}
            )

    def test_manifest_from_dict_rejects_bad_shapes(self) -> None:
        with pytest.raises(BackupError, match="manifest must be a mapping"):
            BackupManifest.from_dict("x")
        with pytest.raises(BackupError, match="missing 'sources'"):
            BackupManifest.from_dict({"format_version": 1, "created_at": "now"})
        with pytest.raises(BackupError, match="sources must be a list"):
            BackupManifest.from_dict(
                {"format_version": 1, "created_at": "now", "sources": {}}
            )
        with pytest.raises(BackupError, match="BackupSourceEntry instances"):
            BackupManifest(created_at="now", sources=(object(),))  # type: ignore[arg-type]

    def test_backup_source_rejects_non_path_values(self) -> None:
        with pytest.raises(BackupError, match="path-like"):
            BackupSource("x", 123)  # type: ignore[arg-type]

    def test_normalize_sources_rejects_bad_inputs(self, tmp_path: Path) -> None:
        with pytest.raises(BackupError, match="mapping or a sequence"):
            create_backup(tmp_path / "backup.zip", "not-sources")  # type: ignore[arg-type]
        with pytest.raises(BackupError, match="must be a BackupSource"):
            create_backup(
                tmp_path / "backup.zip",
                [object()],  # type: ignore[list-item]
            )
        with pytest.raises(BackupError, match="path-like"):
            create_backup(
                tmp_path / "backup.zip",
                {"x": 123},  # type: ignore[dict-item]
            )


class TestBackupFailures:
    def test_source_read_failure_cleans_up(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source = tmp_path / "state.json"
        source.write_text("{}", encoding="utf-8")
        original_open = Path.open

        def failing_open(self: Path, *args: object, **kwargs: object) -> object:
            if self == source:
                raise OSError("read boom")
            return original_open(self, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(Path, "open", failing_open)
        destination = tmp_path / "backup.zip"

        with pytest.raises(BackupError, match="Could not read backup source"):
            create_backup(destination, {"checkpoint": source})
        assert not destination.exists()
        assert not [path for path in tmp_path.iterdir() if path.name.endswith(".tmp")]

    def test_destination_resolution_failure(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source = tmp_path / "state.json"
        source.write_text("{}", encoding="utf-8")
        destination = tmp_path / "backup.zip"
        original_resolve = Path.resolve

        def failing_resolve(self: Path, *args: object, **kwargs: object) -> Path:
            if self == destination:
                raise OSError("resolve boom")
            return original_resolve(self, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(Path, "resolve", failing_resolve)

        with pytest.raises(BackupError, match="Could not resolve backup destination"):
            create_backup(destination, {"checkpoint": source})

    def test_destination_directory_failure(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source = tmp_path / "state.json"
        source.write_text("{}", encoding="utf-8")
        destination = tmp_path / "newdir" / "backup.zip"
        original_mkdir = Path.mkdir

        def failing_mkdir(self: Path, *args: object, **kwargs: object) -> None:
            if self == destination.parent:
                raise OSError("mkdir boom")
            original_mkdir(self, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(Path, "mkdir", failing_mkdir)

        with pytest.raises(BackupError, match="Could not create backup directory"):
            create_backup(destination, {"checkpoint": source})

    def test_unsupported_directory_entry(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        directory = tmp_path / "data"
        directory.mkdir()
        special = directory / "special.bin"
        special.write_bytes(b"x")
        original_is_file = Path.is_file

        def failing_is_file(self: Path) -> bool:
            if self == special:
                return False
            return original_is_file(self)

        monkeypatch.setattr(Path, "is_file", failing_is_file)

        with pytest.raises(BackupError, match="Unsupported backup entry"):
            create_backup(tmp_path / "backup.zip", {"data": directory})

    def test_atomic_replace_failure_removes_temp_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = tmp_path / "state.json"
        source.write_text("{}", encoding="utf-8")
        destination = tmp_path / "backup.zip"
        original_replace = Path.replace

        def failing_replace(self: Path, target: Path) -> Path:
            if self.name.endswith(".tmp"):
                raise OSError("replace boom")
            return original_replace(self, target)

        monkeypatch.setattr(Path, "replace", failing_replace)

        with pytest.raises(BackupError, match="Could not create backup"):
            create_backup(destination, {"checkpoint": source})
        assert not destination.exists()
        assert not [path for path in tmp_path.iterdir() if path.name.endswith(".tmp")]

    def test_verify_reports_archive_read_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = tmp_path / "state.json"
        source.write_text("{}", encoding="utf-8")
        archive = tmp_path / "backup.zip"
        create_backup(archive, {"checkpoint": source})
        original_open = zipfile.ZipFile.open

        def failing_open(self: zipfile.ZipFile, name: str, *args: object, **kwargs: object) -> object:
            if name == "data/checkpoint/state.json":
                raise OSError("zip boom")
            return original_open(self, name, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(zipfile.ZipFile, "open", failing_open)

        with pytest.raises(BackupError, match="Could not read archived file"):
            verify_backup(archive)

    def test_verify_reports_size_mismatch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = tmp_path / "state.json"
        source.write_text("{}", encoding="utf-8")
        archive = tmp_path / "backup.zip"
        create_backup(archive, {"checkpoint": source})

        monkeypatch.setattr(
            backup_module, "_sha256_stream", lambda handle: ("a" * 64, 0)
        )

        with pytest.raises(BackupError, match="size mismatch"):
            verify_backup(archive)

    def test_verify_wraps_unexpected_archive_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = tmp_path / "state.json"
        source.write_text("{}", encoding="utf-8")
        archive = tmp_path / "backup.zip"
        manifest = create_backup(archive, {"checkpoint": source})

        monkeypatch.setattr(backup_module, "inspect_backup", lambda path: manifest)

        def failing_zip(*args: object, **kwargs: object) -> object:
            raise OSError("zip boom")

        monkeypatch.setattr(backup_module.zipfile, "ZipFile", failing_zip)

        with pytest.raises(BackupError, match="Could not verify backup"):
            verify_backup(archive)


class TestRestoreFailures:
    def make_archive(self, tmp_path: Path) -> Path:
        source = tmp_path / "state.json"
        source.write_text("{}", encoding="utf-8")
        archive = tmp_path / "backup.zip"
        create_backup(archive, {"checkpoint": source})
        return archive

    def test_targets_must_be_a_mapping(self, tmp_path: Path) -> None:
        archive = self.make_archive(tmp_path)

        with pytest.raises(BackupError, match="mapping of source name"):
            restore_backup(archive, ["checkpoint"])  # type: ignore[arg-type]

    def test_invalid_target_is_rejected(self, tmp_path: Path) -> None:
        archive = self.make_archive(tmp_path)

        with pytest.raises(BackupError, match="Invalid restore target"):
            restore_backup(archive, {"checkpoint": None})  # type: ignore[dict-item]

    def test_target_resolution_failure_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        archive = self.make_archive(tmp_path)
        target = tmp_path / "checkpoint.json"
        original_resolve = Path.resolve

        def failing_resolve(self: Path, *args: object, **kwargs: object) -> Path:
            if self == target:
                raise OSError("resolve boom")
            return original_resolve(self, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(Path, "resolve", failing_resolve)

        with pytest.raises(BackupError, match="Invalid restore target"):
            restore_backup(archive, {"checkpoint": target})

    def test_symlink_target_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        archive = self.make_archive(tmp_path)
        target = tmp_path / "checkpoint.json"
        original_is_symlink = Path.is_symlink

        def fake_is_symlink(self: Path) -> bool:
            if self == target:
                return True
            return original_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)

        with pytest.raises(BackupError, match="Refusing to restore over a symlink"):
            restore_backup(archive, {"checkpoint": target})

    def test_target_parent_must_be_a_directory(self, tmp_path: Path) -> None:
        archive = self.make_archive(tmp_path)
        parent = tmp_path / "not-a-directory"
        parent.write_text("x", encoding="utf-8")

        with pytest.raises(BackupError, match="parent is not a directory"):
            restore_backup(archive, {"checkpoint": parent / "checkpoint.json"})

    def test_staging_directory_failure_leaves_targets_untouched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        archive = self.make_archive(tmp_path)
        target = tmp_path / "checkpoint.json"

        def failing_mkdtemp(*args: object, **kwargs: object) -> str:
            raise OSError("staging boom")

        monkeypatch.setattr(backup_module.tempfile, "mkdtemp", failing_mkdtemp)

        with pytest.raises(BackupError, match="Could not create restore staging"):
            restore_backup(archive, {"checkpoint": target})
        assert not target.exists()
        assert not list(tmp_path.glob(".airag-restore-*"))

    def test_copy_failure_cleans_up_staging(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        archive = self.make_archive(tmp_path)
        target = tmp_path / "checkpoint.json"

        def failing_copy(*args: object, **kwargs: object) -> None:
            raise BackupError("copy boom")

        monkeypatch.setattr(backup_module, "_copy_verified", failing_copy)

        with pytest.raises(BackupError, match="copy boom"):
            restore_backup(archive, {"checkpoint": target})
        assert not target.exists()
        assert not list(tmp_path.glob(".airag-restore-*"))

    def test_restore_checksum_failure_leaves_target_untouched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        archive = self.make_archive(tmp_path)
        target = tmp_path / "checkpoint.json"
        manifest = backup_module.verify_backup(archive)
        bad_manifest = BackupManifest(
            created_at=manifest.created_at,
            sources=(
                BackupSourceEntry(
                    "checkpoint",
                    "file",
                    (
                        BackupFile(
                            "state.json",
                            "data/checkpoint/state.json",
                            2,
                            "0" * 64,
                        ),
                    ),
                ),
            ),
        )
        monkeypatch.setattr(
            backup_module, "verify_backup", lambda path: bad_manifest
        )

        with pytest.raises(BackupError, match="Restore checksum mismatch"):
            restore_backup(archive, {"checkpoint": target})
        assert not target.exists()
        assert not list(tmp_path.glob(".airag-restore-*"))

    def test_commit_directory_failure_keeps_original(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = tmp_path / "source"
        source.mkdir()
        (source / "new.txt").write_text("new", encoding="utf-8")
        archive = tmp_path / "backup.zip"
        create_backup(archive, {"chroma": source})
        target = tmp_path / "chroma"
        target.mkdir()
        (target / "old.txt").write_text("old", encoding="utf-8")

        def failing_rename(self: Path, destination: Path) -> Path:
            raise OSError("rename boom")

        monkeypatch.setattr(Path, "rename", failing_rename)

        with pytest.raises(BackupError, match="Could not replace restore target"):
            restore_backup(archive, {"chroma": target}, overwrite=True)
        assert (target / "old.txt").read_text(encoding="utf-8") == "old"
        assert not (target / "new.txt").exists()
        assert not list(tmp_path.glob(".airag-restore-*"))

    def test_commit_directory_rolls_back_install_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = tmp_path / "source"
        source.mkdir()
        (source / "new.txt").write_text("new", encoding="utf-8")
        archive = tmp_path / "backup.zip"
        create_backup(archive, {"chroma": source})
        target = tmp_path / "chroma"
        target.mkdir()
        (target / "old.txt").write_text("old", encoding="utf-8")
        original_rename = Path.rename
        calls = {"count": 0}

        def flaky_rename(self: Path, destination: Path) -> Path:
            calls["count"] += 1
            if calls["count"] == 2:
                raise OSError("install boom")
            return original_rename(self, destination)

        monkeypatch.setattr(Path, "rename", flaky_rename)

        with pytest.raises(BackupError, match="Could not install restore target"):
            restore_backup(archive, {"chroma": target}, overwrite=True)
        assert (target / "old.txt").read_text(encoding="utf-8") == "old"
        assert not (target / "new.txt").exists()
        assert not list(tmp_path.glob(".airag-restore-*"))

    def test_file_install_failure_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        archive = self.make_archive(tmp_path)
        target = tmp_path / "checkpoint.json"

        def failing_replace(source: object, destination: object) -> None:
            raise OSError("replace boom")

        monkeypatch.setattr(backup_module.os, "replace", failing_replace)

        with pytest.raises(BackupError, match="Could not install restore target"):
            restore_backup(archive, {"checkpoint": target})
        assert not target.exists()
        assert not list(tmp_path.glob(".airag-restore-*"))

    def test_archived_read_failure_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        archive = self.make_archive(tmp_path)
        target = tmp_path / "checkpoint.json"
        manifest = backup_module.verify_backup(archive)
        monkeypatch.setattr(backup_module, "verify_backup", lambda path: manifest)

        def failing_open(
            self: zipfile.ZipFile, name: str, *args: object, **kwargs: object
        ) -> object:
            raise OSError("zip boom")

        monkeypatch.setattr(zipfile.ZipFile, "open", failing_open)

        with pytest.raises(BackupError, match="Could not restore archived file"):
            restore_backup(archive, {"checkpoint": target})
        assert not target.exists()
        assert not list(tmp_path.glob(".airag-restore-*"))

    def test_restore_size_mismatch_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        archive = self.make_archive(tmp_path)
        target = tmp_path / "checkpoint.json"
        manifest = backup_module.verify_backup(archive)
        bad_manifest = BackupManifest(
            created_at=manifest.created_at,
            sources=(
                BackupSourceEntry(
                    "checkpoint",
                    "file",
                    (
                        BackupFile(
                            "state.json",
                            "data/checkpoint/state.json",
                            99,
                            "a" * 64,
                        ),
                    ),
                ),
            ),
        )
        monkeypatch.setattr(
            backup_module, "verify_backup", lambda path: bad_manifest
        )

        with pytest.raises(BackupError, match="Restore size mismatch"):
            restore_backup(archive, {"checkpoint": target})
        assert not target.exists()

    def test_traversal_during_staging_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        directory = tmp_path / "data"
        directory.mkdir()
        (directory / "state.bin").write_bytes(b"x")
        archive = tmp_path / "backup.zip"
        create_backup(archive, {"data": directory})
        target = tmp_path / "restored"
        manifest = backup_module.verify_backup(archive)
        monkeypatch.setattr(backup_module, "verify_backup", lambda path: manifest)
        monkeypatch.setattr(backup_module, "_safe_relative", lambda value: "../escape")

        with pytest.raises(BackupError, match="Unsafe restore path"):
            restore_backup(archive, {"data": target})
        assert not target.exists()
        assert not list(tmp_path.glob(".airag-restore-*"))

    def test_later_staging_failure_cleans_up_earlier_staging(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first = tmp_path / "first.json"
        first.write_text("{}", encoding="utf-8")
        second = tmp_path / "second.json"
        second.write_text("{}", encoding="utf-8")
        archive = tmp_path / "backup.zip"
        create_backup(archive, {"first": first, "second": second})
        targets = {
            "first": tmp_path / "first-out.json",
            "second": tmp_path / "second-out.json",
        }
        original_copy = backup_module._copy_verified

        def failing_copy(
            archive_handle: zipfile.ZipFile,
            item: BackupFile,
            destination: Path,
        ) -> None:
            if item.archive_path.startswith("data/second/"):
                raise BackupError("second copy boom")
            original_copy(archive_handle, item, destination)

        monkeypatch.setattr(backup_module, "_copy_verified", failing_copy)

        with pytest.raises(BackupError, match="second copy boom"):
            restore_backup(archive, targets)
        assert not targets["first"].exists()
        assert not targets["second"].exists()
        assert not list(tmp_path.glob(".airag-restore-*"))
