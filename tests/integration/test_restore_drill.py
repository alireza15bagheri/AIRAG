"""End-to-end restore drill for the 11.4 recovery workflow.

The drill creates a persistent-looking ChromaDB directory, a real checkpoint
file and a real JSONL dead letter queue, backs them up, deletes the live data
and restores it. No ChromaDB client or embedding model is opened: the test
verifies the operational contract (bundle integrity plus recovered checkpoint
and DLQ state), which is what a disaster-recovery drill needs to prove.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src.airag.ingestion.dlq import DeadLetterQueue, DLQEntry
from src.airag.ingestion.exceptions import BackupError
from src.airag.ingestion.pipeline import CheckpointManager
from src.airag.reliability.backup import create_backup, restore_backup, verify_backup


class TestRestoreDrill:
    def test_backup_restore_rebuilds_chroma_checkpoint_and_dlq(
        self, tmp_path: Path
    ) -> None:
        live = tmp_path / "app-data"
        chroma = live / "chroma"
        (chroma / "segments").mkdir(parents=True)
        (chroma / "chroma.sqlite3").write_bytes(b"sqlite state")
        (chroma / "segments" / "segment-1.bin").write_bytes(b"vector state")
        checkpoint_path = live / "checkpoint.json"
        dlq_path = live / "dlq.jsonl"

        checkpoint = CheckpointManager(checkpoint_path)
        checkpoint.mark_completed("document-hash-1", "guide.pdf")
        DeadLetterQueue(dlq_path).append(
            DLQEntry(source="broken.pdf", error="LoadError: truncated")
        )

        archive = tmp_path / "backups" / "airag-drill.zip"
        manifest = create_backup(
            archive,
            {
                "chroma": chroma,
                "checkpoint": checkpoint_path,
                "dlq": dlq_path,
            },
        )

        assert manifest.total_files == 4
        assert verify_backup(archive) == manifest

        # Simulate losing the entire data directory.
        shutil.rmtree(live)
        assert not chroma.exists()
        assert not checkpoint_path.exists()
        assert not dlq_path.exists()

        report = restore_backup(
            archive,
            {
                "chroma": chroma,
                "checkpoint": checkpoint_path,
                "dlq": dlq_path,
            },
        )

        assert report.restored_sources == ("chroma", "checkpoint", "dlq")
        assert report.files_restored == 4
        assert (chroma / "chroma.sqlite3").read_bytes() == b"sqlite state"
        assert (chroma / "segments" / "segment-1.bin").read_bytes() == b"vector state"

        restored_checkpoint = CheckpointManager(checkpoint_path)
        assert restored_checkpoint.is_completed("document-hash-1")

        restored_dlq = DeadLetterQueue(dlq_path)
        assert restored_dlq.pending_sources() == ["broken.pdf"]
        assert restored_dlq.entries()[0].error == "LoadError: truncated"

    def test_drill_is_non_destructive_until_force_is_given(
        self, tmp_path: Path
    ) -> None:
        live = tmp_path / "live"
        live.mkdir()
        (live / "chroma.sqlite3").write_bytes(b"new state")
        archive = tmp_path / "backup.zip"
        create_backup(archive, {"chroma": live})

        with pytest.raises(BackupError, match="already exists"):
            restore_backup(archive, {"chroma": live})

        assert (live / "chroma.sqlite3").read_bytes() == b"new state"
