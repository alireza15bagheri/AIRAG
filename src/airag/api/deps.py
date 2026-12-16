"""Request accessors and lazy component builders for the API (Stage D).

Step 8.1 kept the app factory small by storing resolved settings on
``app.state``; step 8.2 adds job state and the ingestion pipeline there too.
These helpers keep routers free of duplicated state lookups and make the
expensive production pipeline lazily constructible (tests inject fakes).
"""

from __future__ import annotations

from typing import Any

from fastapi import Request

from src.airag.api.jobs import JobStore
from src.airag.config import Settings
from src.airag.ingestion.metrics import MetricsRegistry


def get_settings(request: Request) -> Settings:
    """Return the app's resolved settings (defensive fallback for bare apps)."""
    settings = getattr(request.app.state, "settings", None)
    if not isinstance(settings, Settings):
        settings = Settings()
    return settings


def get_job_store(request: Request) -> JobStore:
    """Return the app's job registry, creating one for bare apps."""
    store = getattr(request.app.state, "job_store", None)
    if not isinstance(store, JobStore):
        store = JobStore()
        request.app.state.job_store = store
    return store


def get_metrics_registry(request: Request) -> MetricsRegistry:
    """Return the app-wide metrics registry, creating one for bare apps."""
    metrics = getattr(request.app.state, "metrics", None)
    if not isinstance(metrics, MetricsRegistry):
        metrics = MetricsRegistry()
        request.app.state.metrics = metrics
    return metrics


def build_ingestion_pipeline(
    settings: Settings, *, metrics: MetricsRegistry | None = None
) -> Any:
    """Build the real ingestion pipeline from application settings.

    Construction is cheap: the embedding model loads lazily on first embed and
    the ChromaDB client on first vector-store use. The heavy work happens later
    in the background task, never in the upload request itself. When
    ``dlq_path`` is configured, failed files are also recorded in the shared
    JSONL dead letter queue. ``metrics`` lets the API share one registry across
    ingestion and query paths; when omitted the pipeline owns a fresh one.
    """
    from src.airag.ingestion.config import IngestionConfig, create_components
    from src.airag.ingestion.dlq import DeadLetterQueue
    from src.airag.ingestion.pipeline import IngestionPipeline
    from src.airag.ingestion.service import DocumentIngestionService

    config = IngestionConfig.from_settings(settings)
    chunker, embedding_pipeline = create_components(config, metrics)
    service = DocumentIngestionService(
        recursive=config.recursive,
        loader_options=config.loader_options,
    )
    dlq = DeadLetterQueue(settings.dlq_path) if settings.dlq_path else None
    return IngestionPipeline(chunker, embedding_pipeline, service, dlq=dlq)


def get_vector_store(request: Request) -> Any:
    """Return the app's vector store, building it from settings on demand."""
    store = getattr(request.app.state, "vector_store", None)
    if store is None:
        from src.airag.ingestion.vector_store import VectorStoreWriter

        settings = get_settings(request)
        store = VectorStoreWriter(
            collection_name=settings.chroma_collection_name,
            persist_directory=settings.chroma_persist_dir,
        )
        request.app.state.vector_store = store
    return store


def build_generation_service(settings: Settings) -> Any:
    """Build the real grounded generation service from application settings.

    Construction is cheap and offline: the retriever's embedding model and
    ChromaDB client load lazily, and the Ollama HTTP client is created on the
    first request. Retrieval and LLM settings come from ``Settings`` through
    the existing config bridges.
    """
    from src.airag.generation.config import OllamaConfig
    from src.airag.generation.factory import create_ollama_client
    from src.airag.generation.service import GenerationService
    from src.airag.ingestion.config import IngestionConfig
    from src.airag.retrieval.factory import create_retriever

    retriever = create_retriever(IngestionConfig.from_settings(settings))
    client = create_ollama_client(OllamaConfig.from_settings(settings))
    return GenerationService.from_settings(retriever, client, settings)


def get_generation_service(request: Request) -> Any:
    """Return the app's generation service, building and caching it on demand."""
    service = getattr(request.app.state, "generation_service", None)
    if service is None:
        service = build_generation_service(get_settings(request))
        request.app.state.generation_service = service
    return service


def get_ingestion_pipeline(request: Request) -> Any:
    """Return the app's ingestion pipeline, building and caching it on demand."""
    pipeline = getattr(request.app.state, "ingestion_pipeline", None)
    if pipeline is None:
        pipeline = build_ingestion_pipeline(
            get_settings(request), metrics=get_metrics_registry(request)
        )
        request.app.state.ingestion_pipeline = pipeline
    return pipeline


__all__ = [
    "build_generation_service",
    "build_ingestion_pipeline",
    "get_generation_service",
    "get_ingestion_pipeline",
    "get_job_store",
    "get_metrics_registry",
    "get_settings",
    "get_vector_store",
]
