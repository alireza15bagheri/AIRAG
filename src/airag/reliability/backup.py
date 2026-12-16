"""Checksummed backup and restore bundles (step 11.4).

The bundle is a zip archive with a ``manifest.json`` and one ``data/<name>/``
tree per source. Every archived file records its size and SHA-256 hash, so a
restore can reject truncated, corrupted or structurally unsafe archives before
touching a live directory.

Typical sources are the ChromaDB persistence directory, a JSON checkpoint file
and the JSONL dead letter queue. The module is intentionally dependency-free,
model-free and Chroma-version agnostic: it copies files rather than depending
on ChromaDB's internal SQLite schema. Stop the API (or at least ingestion and
queries) before taking a backup so the copied directory is consistent.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import uuid
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from src.airag.ingestion.exceptions import BackupError

BACKUP_FORMAT_VERSION = 1
BACKUP_MANIFEST_NAME = "manifest.json"
BACKUP_DATA_PREFIX = "data"
VALID_BACKUP_KINDS = ("directory", "file")

_READ_CHUNK_SIZE = 1024 * 1024
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _validate_name(name: Any) -> str:
    if not isinstance(name, str) or not _NAME_PATTERN.fullmatch(name):
        raise BackupError(
            "Backup source names must start with a letter or digit and contain "
            "only letters, digits, dots, underscores or hyphens"
        )
    return name


def _safe_relative(value: Any) -> str:
    """Validate a POSIX-style path relative to a source root."""
    if not isinstance(value, str):
        raise BackupError("Backup file paths must be strings")
    if not value:
        raise BackupError("Backup file paths must not be empty")
    if "\\" in value or ":" in value or value.startswith("/"):
        raise BackupError(f"Unsafe backup file path: {value!r}")
    pure = PurePosixPath(value)
    parts = pure.parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise BackupError(f"Unsafe backup file path: {value!r}")
    return pure.as_posix()


def _sha256_stream(handle: Any) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    while True:
        chunk = handle.read(_READ_CHUNK_SIZE)
        if not chunk:
            break
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


@dataclass(frozen=True, slots=True)
class BackupFile:
    """One file recorded in a backup manifest."""

    relative_path: str
    archive_path: str
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "relative_path", _safe_relative(self.relative_path))
        object.__setattr__(self, "archive_path", _safe_relative(self.archive_path))
        if (
            isinstance(self.size_bytes, bool)
            or not isinstance(self.size_bytes, int)
            or self.size_bytes < 0
        ):
            raise BackupError("Backup file size must be a non-negative integer")
        if not isinstance(self.sha256, str) or not _SHA256_PATTERN.fullmatch(
            self.sha256
        ):
            raise BackupError("Backup file hashes must be lowercase SHA-256 hex")

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "archive_path": self.archive_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, data: Any) -> BackupFile:
        if not isinstance(data, dict):
            raise BackupError("Manifest file entries must be mappings")
        try:
            return cls(
                relative_path=data["relative_path"],
                archive_path=data["archive_path"],
                size_bytes=data["size_bytes"],
                sha256=data["sha256"],
            )
        except KeyError as exc:
            raise BackupError(f"Manifest file entry is missing {exc.args[0]!r}") from exc


@dataclass(frozen=True, slots=True)
class BackupSourceEntry:
    """One source (directory or file) recorded in a backup manifest."""

    name: str
    kind: str
    files: tuple[BackupFile, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _validate_name(self.name))
        if self.kind not in VALID_BACKUP_KINDS:
            raise BackupError(
                f"Backup kind must be one of {', '.join(VALID_BACKUP_KINDS)}"
            )
        files = tuple(self.files)
        if any(not isinstance(item, BackupFile) for item in files):
            raise BackupError("Backup source files must be BackupFile instances")
        if self.kind == "file" and len(files) > 1:
            raise BackupError("A file backup source must contain at most one file")
        if len({item.archive_path for item in files}) != len(files):
            raise BackupError("Backup manifest contains duplicate archive paths")
        object.__setattr__(self, "files", files)

    @property
    def size_bytes(self) -> int:
        return sum(item.size_bytes for item in self.files)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "files": [item.to_dict() for item in self.files],
        }

    @classmethod
    def from_dict(cls, data: Any) -> BackupSourceEntry:
        if not isinstance(data, dict):
            raise BackupError("Manifest sources must be mappings")
        try:
            name = data["name"]
            kind = data["kind"]
            raw_files = data["files"]
        except KeyError as exc:
            raise BackupError(f"Manifest source is missing {exc.args[0]!r}") from exc
        if not isinstance(raw_files, list):
            raise BackupError("Manifest source files must be a list")
        return cls(
            name=name,
            kind=kind,
            files=tuple(BackupFile.from_dict(item) for item in raw_files),
        )


@dataclass(frozen=True, slots=True)
class BackupManifest:
    """Validated contents of ``manifest.json``."""

    format_version: int = BACKUP_FORMAT_VERSION
    created_at: str = ""
    sources: tuple[BackupSourceEntry, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.format_version, bool)
            or self.format_version != BACKUP_FORMAT_VERSION
        ):
            raise BackupError(
                f"Unsupported backup format version: {self.format_version!r}"
            )
        if not isinstance(self.created_at, str) or not self.created_at.strip():
            raise BackupError("Backup created_at must be a non-empty string")
        sources = tuple(self.sources)
        if not sources:
            raise BackupError("A backup must contain at least one source")
        if any(not isinstance(item, BackupSourceEntry) for item in sources):
            raise BackupError("Backup sources must be BackupSourceEntry instances")
        if len({item.name for item in sources}) != len(sources):
            raise BackupError("Backup manifest contains duplicate source names")
        archive_paths = [
            item.archive_path for source in sources for item in source.files
        ]
        if len(set(archive_paths)) != len(archive_paths):
            raise BackupError("Backup manifest contains duplicate archive paths")
        for source in sources:
            prefix = f"{BACKUP_DATA_PREFIX}/{source.name}/"
            for item in source.files:
                if not item.archive_path.startswith(prefix):
                    raise BackupError(
                        f"Archive path does not match source {source.name!r}: "
                        f"{item.archive_path}"
                    )
        object.__setattr__(self, "sources", sources)

    @property
    def total_files(self) -> int:
        return sum(len(item.files) for item in self.sources)

    @property
    def total_bytes(self) -> int:
        return sum(item.size_bytes for item in self.sources)

    def source(self, name: str) -> BackupSourceEntry:
        for item in self.sources:
            if item.name == name:
                return item
        raise BackupError(f"Backup does not contain source {name!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "created_at": self.created_at,
            "sources": [item.to_dict() for item in self.sources],
        }

    @classmethod
    def from_dict(cls, data: Any) -> BackupManifest:
        if not isinstance(data, dict):
            raise BackupError("Backup manifest must be a mapping")
        try:
            version = data["format_version"]
            created_at = data["created_at"]
            raw_sources = data["sources"]
        except KeyError as exc:
            raise BackupError(f"Manifest is missing {exc.args[0]!r}") from exc
        if not isinstance(raw_sources, list):
            raise BackupError("Manifest sources must be a list")
        return cls(
            format_version=version,
            created_at=created_at,
            sources=tuple(BackupSourceEntry.from_dict(item) for item in raw_sources),
        )


@dataclass(frozen=True, slots=True)
class BackupSource:
    """A live path selected for backup.

    ``kind`` is inferred from the filesystem when omitted. A file source
    archives its own basename; a directory source archives every regular file
    recursively.
    """

    name: str
    path: Path
    kind: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _validate_name(self.name))
        try:
            path = Path(self.path)
        except TypeError as exc:
            raise BackupError("Backup source paths must be path-like") from exc
        object.__setattr__(self, "path", path)
        if path.is_symlink():
            raise BackupError(f"Refusing to back up a symlink: {path}")
        if not path.exists():
            raise BackupError(f"Backup source does not exist: {path}")
        resolved_kind = self.kind
        if resolved_kind is None:
            resolved_kind = "directory" if path.is_dir() else "file"
        if resolved_kind not in VALID_BACKUP_KINDS:
            raise BackupError(
                f"Backup kind must be one of {', '.join(VALID_BACKUP_KINDS)}"
            )
        if resolved_kind == "directory" and not path.is_dir():
            raise BackupError(f"Backup source is not a directory: {path}")
        if resolved_kind == "file" and not path.is_file():
            raise BackupError(f"Backup source is not a file: {path}")
        object.__setattr__(self, "kind", resolved_kind)


@dataclass(frozen=True, slots=True)
class RestoreReport:
    """Outcome of a verified restore."""

    restored_sources: tuple[str, ...] = field(default_factory=tuple)
    files_restored: int = 0
    bytes_restored: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "restored_sources": list(self.restored_sources),
            "files_restored": self.files_restored,
            "bytes_restored": self.bytes_restored,
        }


def _normalize_sources(
    sources: Mapping[str, str | Path] | Sequence[BackupSource],
) -> list[BackupSource]:
    if isinstance(sources, Mapping):
        normalized = []
        for name, path in sources.items():
            try:
                converted = Path(path)
            except TypeError as exc:
                raise BackupError("Backup source paths must be path-like") from exc
            normalized.append(BackupSource(name=name, path=converted))
    elif isinstance(sources, Sequence) and not isinstance(sources, (str, bytes)):
        normalized = list(sources)
    else:
        raise BackupError("sources must be a mapping or a sequence of BackupSource")

    if not normalized:
        raise BackupError("At least one backup source is required")
    for index, item in enumerate(normalized):
        if not isinstance(item, BackupSource):
            raise BackupError(
                f"Backup source at index {index} must be a BackupSource"
            )
    if len({item.name for item in normalized}) != len(normalized):
        raise BackupError("Backup source names must be unique")
    return normalized


def _source_files(source: BackupSource) -> list[tuple[str, Path]]:
    """Return ``(relative posix path, path)`` pairs for one source."""
    if source.kind == "file":
        return [(source.path.name, source.path)]

    files: list[tuple[str, Path]] = []
    for path in sorted(
        source.path.rglob("*"),
        key=lambda item: item.relative_to(source.path).as_posix(),
    ):
        if path.is_symlink():
            raise BackupError(f"Refusing to follow a symlink in a backup: {path}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise BackupError(f"Unsupported backup entry: {path}")
        relative = path.relative_to(source.path).as_posix()
        files.append((_safe_relative(relative), path))
    return files


def _add_file(
    archive: zipfile.ZipFile, path: Path, archive_path: str
) -> tuple[int, str]:
    """Stream one file into the archive, returning its size and SHA-256."""
    digest = hashlib.sha256()
    size = 0
    try:
        with path.open("rb") as source, archive.open(archive_path, "w") as sink:
            while True:
                chunk = source.read(_READ_CHUNK_SIZE)
                if not chunk:
                    break
                digest.update(chunk)
                sink.write(chunk)
                size += len(chunk)
    except OSError as exc:
        raise BackupError(f"Could not read backup source {path}: {exc}") from exc
    return size, digest.hexdigest()


def create_backup(
    destination: str | Path,
    sources: Mapping[str, str | Path] | Sequence[BackupSource],
    *,
    overwrite: bool = False,
    created_at: str | None = None,
) -> BackupManifest:
    """Create a checksummed zip backup of ``sources`` at ``destination``.

    Args:
        destination: Output ``.zip`` path. The archive is written to a sibling
            temporary file and atomically moved into place.
        sources: Mapping of source name to live path, or ``BackupSource``
            objects. Names may contain letters, digits, dots, underscores and
            hyphens.
        overwrite: Replace an existing destination file.
        created_at: Optional ISO-8601 timestamp; defaults to the current UTC
            time and exists for deterministic tests.

    Returns:
        The manifest written into the archive.

    Raises:
        BackupError: If a source is missing, unsafe, duplicated or unreadable,
            or if the destination is inside a backed-up directory.
    """
    destination_path = Path(destination)
    if destination_path.exists():
        if destination_path.is_dir():
            raise BackupError(f"Backup destination is a directory: {destination_path}")
        if not overwrite:
            raise BackupError(
                f"Backup destination already exists: {destination_path}"
            )

    normalized = _normalize_sources(sources)
    try:
        destination_resolved = destination_path.resolve()
    except OSError as exc:
        raise BackupError(f"Could not resolve backup destination: {exc}") from exc
    for source in normalized:
        if destination_resolved == source.path.resolve():
            raise BackupError("Backup destination must differ from every source")
        if source.kind == "directory" and destination_resolved.is_relative_to(
            source.path.resolve()
        ):
            raise BackupError(
                "Backup destination must not be inside a backed-up directory"
            )

    try:
        destination_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise BackupError(f"Could not create backup directory: {exc}") from exc
    timestamp = created_at or datetime.now(timezone.utc).isoformat()
    entries: list[BackupSourceEntry] = []
    temp_path = destination_path.parent / (
        f".{destination_path.name}.{uuid.uuid4().hex}.tmp"
    )

    try:
        with zipfile.ZipFile(
            temp_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for source in normalized:
                files: list[BackupFile] = []
                for relative, path in _source_files(source):
                    archive_path = (
                        f"{BACKUP_DATA_PREFIX}/{source.name}/{relative}"
                    )
                    size, digest = _add_file(archive, path, archive_path)
                    files.append(
                        BackupFile(
                            relative_path=relative,
                            archive_path=archive_path,
                            size_bytes=size,
                            sha256=digest,
                        )
                    )
                entries.append(
                    BackupSourceEntry(
                        name=source.name,
                        kind=source.kind or "file",
                        files=tuple(files),
                    )
                )

            manifest = BackupManifest(
                format_version=BACKUP_FORMAT_VERSION,
                created_at=timestamp,
                sources=tuple(entries),
            )
            archive.writestr(
                BACKUP_MANIFEST_NAME,
                json.dumps(manifest.to_dict(), indent=2, sort_keys=True),
            )
        temp_path.replace(destination_path)
    except BackupError:
        temp_path.unlink(missing_ok=True)
        raise
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        temp_path.unlink(missing_ok=True)
        raise BackupError(f"Could not create backup {destination_path}: {exc}") from exc
    return manifest


def _zip_members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    names = archive.namelist()
    duplicates = [name for name, count in Counter(names).items() if count > 1]
    if duplicates:
        raise BackupError(f"Backup archive contains duplicate entries: {duplicates[0]}")
    return {info.filename: info for info in archive.infolist()}


def _validate_zip_info(info: zipfile.ZipInfo, archive_path: str) -> None:
    mode = (info.external_attr >> 16) & 0xFFFF
    if info.is_dir() or (mode and stat.S_ISDIR(mode)):
        raise BackupError(f"Backup entry is a directory: {archive_path}")
    if mode and stat.S_ISLNK(mode):
        raise BackupError(f"Backup entry is a symlink: {archive_path}")


def inspect_backup(path: str | Path) -> BackupManifest:
    """Read and structurally validate a backup archive without extracting it.

    Checks the manifest, source/file paths, checksum format, zip member names
    and the absence of duplicate, directory or symlink entries. Use
    :func:`verify_backup` to also hash every file.
    """
    archive_path = Path(path)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = _zip_members(archive)
            if BACKUP_MANIFEST_NAME not in members:
                raise BackupError("Backup archive is missing manifest.json")
            _validate_zip_info(members[BACKUP_MANIFEST_NAME], BACKUP_MANIFEST_NAME)
            try:
                manifest_data = json.loads(
                    archive.read(BACKUP_MANIFEST_NAME).decode("utf-8")
                )
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BackupError(f"Invalid backup manifest JSON: {exc}") from exc
            manifest = BackupManifest.from_dict(manifest_data)

            expected_members = {BACKUP_MANIFEST_NAME}
            for source in manifest.sources:
                for item in source.files:
                    expected_members.add(item.archive_path)
                    info = members.get(item.archive_path)
                    if info is None:
                        raise BackupError(
                            f"Backup is missing archived file: {item.archive_path}"
                        )
                    _validate_zip_info(info, item.archive_path)
                    if info.file_size != item.size_bytes:
                        raise BackupError(
                            f"Backup size mismatch for {item.archive_path}"
                        )
            extras = set(members) - expected_members
            if extras:
                raise BackupError(
                    "Backup archive contains unlisted entries: "
                    + ", ".join(sorted(extras)[:3])
                )
            return manifest
    except BackupError:
        raise
    except (OSError, zipfile.BadZipFile) as exc:
        raise BackupError(f"Could not read backup {archive_path}: {exc}") from exc


def verify_backup(path: str | Path) -> BackupManifest:
    """Verify every archived file's size and SHA-256, returning the manifest."""
    archive_path = Path(path)
    manifest = inspect_backup(archive_path)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for source in manifest.sources:
                for item in source.files:
                    try:
                        with archive.open(item.archive_path) as handle:
                            digest, size = _sha256_stream(handle)
                    except (OSError, zipfile.BadZipFile) as exc:
                        raise BackupError(
                            f"Could not read archived file {item.archive_path}: {exc}"
                        ) from exc
                    if size != item.size_bytes:
                        raise BackupError(
                            f"Backup size mismatch for {item.archive_path}"
                        )
                    if digest != item.sha256:
                        raise BackupError(
                            f"Backup checksum mismatch for {item.archive_path}"
                        )
    except BackupError:
        raise
    except (OSError, zipfile.BadZipFile) as exc:
        raise BackupError(f"Could not verify backup {archive_path}: {exc}") from exc
    return manifest


def _target_map(
    manifest: BackupManifest, targets: Mapping[str, str | Path]
) -> dict[str, Path]:
    if not isinstance(targets, Mapping):
        raise BackupError("targets must be a mapping of source name to path")
    names = {item.name for item in manifest.sources}
    unknown = set(targets) - names
    missing = names - set(targets)
    if unknown:
        raise BackupError(
            "Restore targets contain unknown sources: " + ", ".join(sorted(unknown))
        )
    if missing:
        raise BackupError(
            "Restore targets are missing sources: " + ", ".join(sorted(missing))
        )
    resolved: dict[str, Path] = {}
    seen: set[str] = set()
    for name in names:
        try:
            target = Path(targets[name])
            key = str(target.resolve())
        except (TypeError, OSError) as exc:
            raise BackupError(f"Invalid restore target for {name!r}") from exc
        if key in seen:
            raise BackupError("Restore targets must be unique paths")
        seen.add(key)
        resolved[name] = target
    return resolved


def _preflight_target(source: BackupSourceEntry, target: Path, overwrite: bool) -> None:
    if target.is_symlink():
        raise BackupError(f"Refusing to restore over a symlink: {target}")
    if target.exists():
        if source.kind == "directory" and not target.is_dir():
            raise BackupError(f"Restore target is not a directory: {target}")
        if source.kind == "file" and not target.is_file():
            raise BackupError(f"Restore target is not a file: {target}")
        if not overwrite:
            raise BackupError(
                f"Restore target already exists (use --force): {target}"
            )
    if target.parent.exists() and not target.parent.is_dir():
        raise BackupError(f"Restore target parent is not a directory: {target.parent}")


def _copy_verified(
    archive: zipfile.ZipFile, item: BackupFile, destination: Path
) -> None:
    digest = hashlib.sha256()
    size = 0
    try:
        with archive.open(item.archive_path) as source, destination.open("wb") as sink:
            while True:
                chunk = source.read(_READ_CHUNK_SIZE)
                if not chunk:
                    break
                sink.write(chunk)
                digest.update(chunk)
                size += len(chunk)
    except (OSError, zipfile.BadZipFile) as exc:
        raise BackupError(
            f"Could not restore archived file {item.archive_path}: {exc}"
        ) from exc
    if size != item.size_bytes:
        raise BackupError(f"Restore size mismatch for {item.archive_path}")
    if digest.hexdigest() != item.sha256:
        raise BackupError(f"Restore checksum mismatch for {item.archive_path}")


def _stage_source(
    archive: zipfile.ZipFile,
    source: BackupSourceEntry,
    target: Path,
) -> Path:
    """Extract one source into a temporary sibling of ``target``."""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        staging_root = Path(
            tempfile.mkdtemp(prefix=".airag-restore-", dir=target.parent)
        )
    except OSError as exc:
        raise BackupError(f"Could not create restore staging directory: {exc}") from exc

    try:
        if source.kind == "file":
            if len(source.files) != 1:
                raise BackupError(
                    f"File source {source.name!r} must contain exactly one file"
                )
            item = source.files[0]
            staged = staging_root / "content"
            _copy_verified(archive, item, staged)
            return staged

        staging_root.mkdir(exist_ok=True)
        content = staging_root / "content"
        content.mkdir()
        for item in source.files:
            relative = _safe_relative(item.relative_path)
            destination = content / PurePosixPath(relative)
            resolved = destination.resolve()
            if not resolved.is_relative_to(content.resolve()):
                raise BackupError(
                    f"Unsafe restore path for {source.name!r}: {relative}"
                )
            destination.parent.mkdir(parents=True, exist_ok=True)
            _copy_verified(archive, item, destination)
        return content
    except BaseException:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise


def _commit_directory(staging: Path, target: Path) -> None:
    old = target.parent / f".{target.name}.airag-old-{uuid.uuid4().hex}"
    existed = target.exists()
    if existed:
        try:
            target.rename(old)
        except OSError as exc:
            raise BackupError(f"Could not replace restore target {target}: {exc}") from exc
    try:
        staging.rename(target)
    except OSError as exc:
        if existed and old.exists():
            old.rename(target)
        raise BackupError(f"Could not install restore target {target}: {exc}") from exc
    if existed:
        shutil.rmtree(old, ignore_errors=True)


def _commit_staged(
    source: BackupSourceEntry, staged: Path, target: Path
) -> None:
    if source.kind == "directory":
        _commit_directory(staged, target)
        return
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staged, target)
    except OSError as exc:
        raise BackupError(f"Could not install restore target {target}: {exc}") from exc


def restore_backup(
    path: str | Path,
    targets: Mapping[str, str | Path],
    *,
    overwrite: bool = False,
) -> RestoreReport:
    """Verify and restore a backup into explicit target paths.

    Every target must be supplied; a partial restore is rejected so a typo
    cannot silently skip the dead letter queue or checkpoint. All sources are
    staged and checksum-verified before any target is replaced. With
    ``overwrite=False`` (the default) an existing target aborts the restore
    before any change.

    Args:
        path: Backup archive path.
        targets: Mapping of source name (as recorded in the manifest) to the
            destination directory/file.
        overwrite: Replace existing targets. Directory targets are swapped via
            a sibling rename, file targets via ``os.replace``.

    Returns:
        Counts of restored sources, files and bytes.

    Raises:
        BackupError: On manifest/checksum/path errors, missing or duplicate
            targets, or an existing target without ``overwrite``.
    """
    archive_path = Path(path)
    manifest = verify_backup(archive_path)
    resolved_targets = _target_map(manifest, targets)
    for source in manifest.sources:
        _preflight_target(source, resolved_targets[source.name], overwrite)

    staged: dict[str, tuple[Path, Path, BackupSourceEntry]] = {}
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for source in manifest.sources:
                target = resolved_targets[source.name]
                staged[source.name] = (
                    _stage_source(archive, source, target),
                    target,
                    source,
                )
    except BaseException:
        for source_staging, _target, _source in staged.values():
            shutil.rmtree(source_staging.parent, ignore_errors=True)
        raise

    try:
        for source in manifest.sources:
            source_staging, target, source_entry = staged[source.name]
            _commit_staged(source_entry, source_staging, target)
    finally:
        for source_staging, _target, _source in staged.values():
            shutil.rmtree(source_staging.parent, ignore_errors=True)

    return RestoreReport(
        restored_sources=tuple(source.name for source in manifest.sources),
        files_restored=manifest.total_files,
        bytes_restored=manifest.total_bytes,
    )


__all__ = [
    "BACKUP_FORMAT_VERSION",
    "BACKUP_MANIFEST_NAME",
    "VALID_BACKUP_KINDS",
    "BackupFile",
    "BackupManifest",
    "BackupSource",
    "BackupSourceEntry",
    "RestoreReport",
    "create_backup",
    "inspect_backup",
    "restore_backup",
    "verify_backup",
]
