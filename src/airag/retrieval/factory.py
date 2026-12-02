"""
Configured retriever construction (step 6.5).

``IngestionConfig`` is the single source for ingestion and retrieval settings.
``create_preprocessor`` and ``create_retriever`` turn those settings into the
objects used at query time, while still allowing tests/API callers to inject an
embedder, collection, client or preprocessor.
"""

from __future__ import annotations

from typing import Any

from src.airag.retrieval.chroma import ChromaRetriever
from src.airag.retrieval.preprocessing import QueryPreprocessor


def create_preprocessor(config: Any) -> QueryPreprocessor:
    """Build a query preprocessor from retrieval settings on ``config``."""
    return QueryPreprocessor(
        max_tokens=getattr(config, "max_query_tokens", None),
        expansion_map=dict(getattr(config, "expansion_map", {}) or {}),
    )


def create_retriever(
    config: Any,
    *,
    embedder: Any | None = None,
    collection: Any | None = None,
    client: Any | None = None,
    preprocessor: QueryPreprocessor | None = None,
) -> ChromaRetriever:
    """Build a ``ChromaRetriever`` from ingestion/retrieval settings.

    Args:
        config: Settings object, normally ``IngestionConfig``.
        embedder: Optional embedder; default is a lazily loaded
            ``EmbeddingService`` using the configured model and batch size.
        collection: Optional pre-built Chroma collection (tests/injection).
        client: Optional Chroma client; ignored when ``collection`` is given.
        preprocessor: Optional preprocessor; default comes from
            ``max_query_tokens`` and ``expansion_map``.

    Returns:
        A retriever whose default ``top_k`` and ``score_threshold`` come from
        config and can be overridden per ``retrieve`` call.
    """
    if embedder is None:
        from src.airag.ingestion.embedding import EmbeddingService

        embedder = EmbeddingService(
            model_name=getattr(config, "embedding_model", "all-MiniLM-L6-v2"),
            batch_size=getattr(config, "embedding_batch_size", 32),
            cache_size=getattr(config, "cache_size", 1024),
        )

    return ChromaRetriever(
        embedder,
        collection,
        client=client,
        collection_name=getattr(config, "collection_name", "airag_chunks"),
        persist_directory=getattr(config, "persist_directory", None),
        preprocessor=preprocessor or create_preprocessor(config),
        default_top_k=getattr(config, "retrieval_top_k", 5),
        default_score_threshold=getattr(config, "score_threshold", None),
    )


__all__ = ["create_preprocessor", "create_retriever"]
