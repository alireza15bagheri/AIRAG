"""Reliability and recovery helpers (step 11.4).

This package owns the backup/restore bundle used for ChromaDB data, ingestion
checkpoints and the dead letter queue. The format is a zip archive containing a
checksummed JSON manifest; restore always verifies every file before replacing
a target.
"""

from __future__ import annotations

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

__all__ = [
    "BACKUP_FORMAT_VERSION",
    "BACKUP_MANIFEST_NAME",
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
