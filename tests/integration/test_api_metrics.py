"""Integration tests for the operational metrics endpoint (step 11.5).

The app uses injected fake services and an in-memory ``MetricsRegistry``, so
no embedding model, ChromaDB collection or Ollama call is involved.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.airag.api.main import create_app
from src.airag.config import Settings
from src.airag.ingestion.exceptions import ValidationError
from src.airag.ingestion.metrics import (
    FILES_PROCESSED,
    HISTOGRAM_NAMES,
    QUERY_SECONDS,
    MetricsRegistry,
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


class TestCreateAppMetricsInjection:
    def test_rejects_non_registry_metrics(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="metrics"):
            create_app(make_settings(tmp_path), metrics=object())  # type: ignore[arg-type]

    def test_stores_injected_registry(self, tmp_path: Path) -> None:
        registry = MetricsRegistry()

        app = create_app(make_settings(tmp_path), metrics=registry)

        assert app.state.metrics is registry

    def test_creates_default_registry(self, tmp_path: Path) -> None:
        app = create_app(make_settings(tmp_path))

        assert isinstance(app.state.metrics, MetricsRegistry)


class TestMetricsEndpoint:
    def test_returns_zeroed_snapshot_by_default(self, tmp_path: Path) -> None:
        app = create_app(make_settings(tmp_path))
        client = TestClient(app)

        response = client.get("/metrics")

        assert response.status_code == 200
        payload = response.json()
        assert payload["counters"][FILES_PROCESSED] == 0
        assert set(payload["histograms"]) >= set(HISTOGRAM_NAMES)
        assert payload["histograms"][QUERY_SECONDS] == {
            "count": 0,
            "total": 0.0,
            "min": 0.0,
            "max": 0.0,
            "avg": 0.0,
            "p50": 0.0,
            "p95": 0.0,
        }

    def test_exposes_shared_files_chunks_and_latency_metrics(
        self, tmp_path: Path
    ) -> None:
        registry = MetricsRegistry()
        app = create_app(make_settings(tmp_path), metrics=registry)
        client = TestClient(app)
        registry.increment(FILES_PROCESSED, 2)
        registry.increment("chunks_created_total", 9)
        registry.observe(QUERY_SECONDS, 0.25)

        payload = client.get("/metrics").json()

        assert payload["counters"][FILES_PROCESSED] == 2
        assert payload["counters"]["chunks_created_total"] == 9
        assert payload["histograms"][QUERY_SECONDS]["count"] == 1
        assert payload["histograms"][QUERY_SECONDS]["total"] == pytest.approx(0.25)
        assert payload["histograms"][QUERY_SECONDS]["p95"] == pytest.approx(0.25)
