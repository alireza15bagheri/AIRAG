"""Unit tests for API request accessors and lazy builders (step 8.2)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from starlette.requests import Request

from src.airag.api import deps
from src.airag.api.jobs import JobStore
from src.airag.config import Settings
from src.airag.generation.client import OllamaClient
from src.airag.generation.service import GenerationService
from src.airag.ingestion.chunking.sentence import SentenceAwareChunker
from src.airag.ingestion.dlq import DeadLetterQueue
from src.airag.ingestion.metrics import MetricsRegistry
from src.airag.ingestion.pipeline import EmbeddingPipeline, IngestionPipeline
from src.airag.ingestion.vector_store import VectorStoreWriter
from src.airag.retrieval.chroma import ChromaRetriever


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    base = {
        "_env_file": None,
        "app_name": "AIRAG-Test",
        "upload_dir": str(tmp_path / "uploads"),
        "chroma_persist_dir": str(tmp_path / "chroma"),
        "ollama_base_url": "http://localhost:11434",
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def make_request(app: FastAPI) -> Request:
    return Request({"type": "http", "method": "GET", "path": "/", "app": app})


class TestGetSettings:
    def test_returns_app_settings(self, tmp_path: Path) -> None:
        app = FastAPI()
        settings = make_settings(tmp_path)
        app.state.settings = settings

        assert deps.get_settings(make_request(app)) is settings

    def test_falls_back_to_default_settings(self) -> None:
        app = FastAPI()
        app.state.settings = "not-settings"

        assert isinstance(deps.get_settings(make_request(app)), Settings)


class TestGetJobStore:
    def test_returns_existing_store(self) -> None:
        app = FastAPI()
        store = JobStore()
        app.state.job_store = store

        assert deps.get_job_store(make_request(app)) is store

    def test_creates_and_caches_store(self) -> None:
        app = FastAPI()
        request = make_request(app)

        first = deps.get_job_store(request)
        second = deps.get_job_store(request)

        assert isinstance(first, JobStore)
        assert first is second
        assert app.state.job_store is first


class TestGetMetricsRegistry:
    def test_returns_existing_registry(self) -> None:
        app = FastAPI()
        registry = MetricsRegistry()
        app.state.metrics = registry

        assert deps.get_metrics_registry(make_request(app)) is registry

    def test_creates_and_caches_registry(self) -> None:
        app = FastAPI()
        request = make_request(app)

        first = deps.get_metrics_registry(request)
        second = deps.get_metrics_registry(request)

        assert isinstance(first, MetricsRegistry)
        assert first is second
        assert app.state.metrics is first


class TestGetIngestionPipeline:
    def test_returns_injected_pipeline(self) -> None:
        app = FastAPI()
        pipeline = object()
        app.state.ingestion_pipeline = pipeline

        assert deps.get_ingestion_pipeline(make_request(app)) is pipeline

    def test_builds_and_caches_pipeline(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        app = FastAPI()
        app.state.settings = make_settings(tmp_path)
        fake = object()
        monkeypatch.setattr(
            deps, "build_ingestion_pipeline", lambda settings, **kwargs: fake
        )
        request = make_request(app)

        first = deps.get_ingestion_pipeline(request)
        second = deps.get_ingestion_pipeline(request)

        assert first is fake
        assert second is fake
        assert app.state.ingestion_pipeline is fake

    def test_passes_app_metrics_registry_to_builder(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        app = FastAPI()
        app.state.settings = make_settings(tmp_path)
        request = make_request(app)
        registry = deps.get_metrics_registry(request)
        captured: dict[str, object] = {}

        def builder(settings: Settings, *, metrics: MetricsRegistry | None = None) -> object:
            captured["settings"] = settings
            captured["metrics"] = metrics
            return object()

        monkeypatch.setattr(deps, "build_ingestion_pipeline", builder)

        pipeline = deps.get_ingestion_pipeline(request)

        assert captured["metrics"] is registry
        assert app.state.ingestion_pipeline is pipeline


class TestGetVectorStore:
    def test_returns_injected_store(self) -> None:
        app = FastAPI()
        store = object()
        app.state.vector_store = store

        assert deps.get_vector_store(make_request(app)) is store

    def test_creates_and_caches_real_writer(self, tmp_path: Path) -> None:
        app = FastAPI()
        app.state.settings = make_settings(tmp_path)
        request = make_request(app)

        first = deps.get_vector_store(request)
        second = deps.get_vector_store(request)

        assert isinstance(first, VectorStoreWriter)
        assert first is second
        assert app.state.vector_store is first
        assert first.collection_name == "documents"
        assert first.persist_directory == str(tmp_path / "chroma")


class TestBuildIngestionPipeline:
    def test_builds_real_pipeline_without_loading_models(self, tmp_path: Path) -> None:
        pipeline = deps.build_ingestion_pipeline(make_settings(tmp_path))

        assert isinstance(pipeline, IngestionPipeline)
        assert isinstance(pipeline.chunker, SentenceAwareChunker)
        assert isinstance(pipeline.embedding_pipeline, EmbeddingPipeline)
        assert pipeline.dlq is None

    def test_wires_dlq_from_settings(self, tmp_path: Path) -> None:
        dlq_path = tmp_path / "dlq.jsonl"

        pipeline = deps.build_ingestion_pipeline(
            make_settings(tmp_path, dlq_path=str(dlq_path))
        )

        assert isinstance(pipeline.dlq, DeadLetterQueue)
        assert pipeline.dlq.path == dlq_path

    def test_wires_shared_metrics_and_embedding_settings(
        self, tmp_path: Path
    ) -> None:
        registry = MetricsRegistry()
        settings = make_settings(
            tmp_path, embedding_batch_size=8, embedding_cache_size=64
        )

        pipeline = deps.build_ingestion_pipeline(settings, metrics=registry)

        assert pipeline.metrics is registry
        assert pipeline.embedding_pipeline.metrics is registry
        assert pipeline.embedding_pipeline.embedder.batch_size == 8
        assert pipeline.embedding_pipeline.embedder.cache_size == 64


class TestGetGenerationService:
    def test_returns_injected_service(self) -> None:
        app = FastAPI()
        service = object()
        app.state.generation_service = service

        assert deps.get_generation_service(make_request(app)) is service

    def test_builds_and_caches_service(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        app = FastAPI()
        app.state.settings = make_settings(tmp_path)
        fake = object()
        monkeypatch.setattr(deps, "build_generation_service", lambda settings: fake)
        request = make_request(app)

        first = deps.get_generation_service(request)
        second = deps.get_generation_service(request)

        assert first is fake
        assert second is fake
        assert app.state.generation_service is fake


class TestBuildGenerationService:
    def test_builds_real_service_without_loading_models(self, tmp_path: Path) -> None:
        service = deps.build_generation_service(make_settings(tmp_path))

        assert isinstance(service, GenerationService)
        assert isinstance(service.retriever, ChromaRetriever)
        assert isinstance(service.client, OllamaClient)
