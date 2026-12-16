"""Backup/restore CLI for the AIRAG reliability workflow (step 11.4)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from src.airag.ingestion.exceptions import BackupError
from src.airag.reliability.backup import (
    BackupManifest,
    RestoreReport,
    create_backup,
    restore_backup,
    verify_backup,
)


def create_parser() -> argparse.ArgumentParser:
    """Create the ``airag-backup`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="airag-backup",
        description="Create, inspect and restore AIRAG recovery bundles",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    backup = subparsers.add_parser(
        "backup", help="Create a checksummed backup archive"
    )
    backup.add_argument(
        "-o", "--output", type=Path, required=True, help="Destination .zip path"
    )
    backup.add_argument(
        "--chroma-dir", type=Path, help="ChromaDB persistence directory"
    )
    backup.add_argument(
        "--checkpoint", type=Path, help="Ingestion checkpoint JSON file"
    )
    backup.add_argument("--dlq", type=Path, help="JSONL dead letter queue file")
    backup.add_argument(
        "--force", action="store_true", help="Replace an existing archive"
    )
    backup.add_argument(
        "--json", action="store_true", help="Print the manifest as JSON"
    )

    inspect = subparsers.add_parser(
        "inspect", help="Verify and print a backup manifest"
    )
    inspect.add_argument("archive", type=Path, help="Backup .zip path")
    inspect.add_argument(
        "--json", action="store_true", help="Print the manifest as JSON"
    )

    restore = subparsers.add_parser(
        "restore", help="Verify and restore a backup into explicit targets"
    )
    restore.add_argument("archive", type=Path, help="Backup .zip path")
    restore.add_argument(
        "--chroma-dir", type=Path, help="ChromaDB persistence directory"
    )
    restore.add_argument(
        "--checkpoint", type=Path, help="Ingestion checkpoint JSON file"
    )
    restore.add_argument("--dlq", type=Path, help="JSONL dead letter queue file")
    restore.add_argument(
        "--force", action="store_true", help="Replace existing targets"
    )
    restore.add_argument(
        "--json", action="store_true", help="Print the restore report as JSON"
    )
    return parser


def _sources(args: argparse.Namespace) -> dict[str, Path]:
    candidates = {
        "chroma": args.chroma_dir,
        "checkpoint": args.checkpoint,
        "dlq": args.dlq,
    }
    selected = {
        name: path for name, path in candidates.items() if path is not None
    }
    if not selected:
        raise BackupError(
            "Provide at least one of --chroma-dir, --checkpoint or --dlq"
        )
    return selected


def _format_manifest(manifest: BackupManifest) -> str:
    lines = [
        "Backup verified",
        f"  Format:    {manifest.format_version}",
        f"  Created:   {manifest.created_at}",
        f"  Sources:   {len(manifest.sources)}",
        f"  Files:     {manifest.total_files}",
        f"  Bytes:     {manifest.total_bytes}",
    ]
    for source in manifest.sources:
        lines.append(
            f"  - {source.name} ({source.kind}): "
            f"{len(source.files)} file(s), {source.size_bytes} byte(s)"
        )
    return "\n".join(lines)


def _format_report(report: RestoreReport) -> str:
    return "\n".join(
        [
            "Restore complete",
            f"  Sources:   {', '.join(report.restored_sources)}",
            f"  Files:     {report.files_restored}",
            f"  Bytes:     {report.bytes_restored}",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the backup CLI and return a process exit code."""
    parser = create_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "backup":
            manifest = create_backup(
                args.output,
                _sources(args),
                overwrite=args.force,
            )
            if args.json:
                print(json.dumps(manifest.to_dict(), indent=2, sort_keys=True))
            else:
                print(
                    f"Backup created: {args.output} "
                    f"({len(manifest.sources)} source(s), "
                    f"{manifest.total_files} file(s), "
                    f"{manifest.total_bytes} byte(s))"
                )
            return 0

        if args.command == "inspect":
            manifest = verify_backup(args.archive)
            if args.json:
                print(json.dumps(manifest.to_dict(), indent=2, sort_keys=True))
            else:
                print(_format_manifest(manifest))
            return 0

        report = restore_backup(
            args.archive,
            _sources(args),
            overwrite=args.force,
        )
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        else:
            print(_format_report(report))
        return 0
    except BackupError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())


__all__ = ["create_parser", "main"]
