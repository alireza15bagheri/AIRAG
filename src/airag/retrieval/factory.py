"""
Configured retriever construction (steps 6.5 and 10.1).

``IngestionConfig`` is the single source for ingestion and retrieval settings.
``create_preprocessor`` and ``create_retriever`` turn those settings into the
objects used at query time, while still allowing tests/API callers to inject an
embedder, collection, client, preprocessor or sparse retriever.

``create_retriever`` returns the dense ``ChromaRetriever`` by default. Setting
``retrieval_strategy: hybrid`` composes it with a Chroma-backed BM25 retriever
and weighted score fusion; dense stays the default until 10.5 measures quality
on a real corpus.
"""

from __future__ import annotations

from typing import Any

from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import Retriever
from src.airag.retrieval.bm25 import ChromaBM25Retriever
from src.airag.retrieval.chroma import ChromaRetriever
from src.airag.retrieval.hybrid import HybridRetriever
from src.airag.retrieval.preprocessing import QueryPreprocessor

VALID_RETRIEVAL_STRATEGIES = ("dense", "hybrid")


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
    strategy: str | None = None,
    sparse_retriever: Retriever | None = None,
) -> Retriever:
    """Build a dense or hybrid retriever from ingestion/retrieval settings.

    Args:
        config: Settings object, normally ``IngestionConfig``.
        embedder: Optional embedder; default is a lazily loaded
            ``EmbeddingService`` using the configured model and batch size.
        collection: Optional pre-built Chroma collection (tests/injection).
        client: Optional Chroma client; ignored when ``collection`` is given.
        preprocessor: Optional preprocessor; default comes from
            ``max_query_tokens`` and ``expansion_map``.
        strategy: Optional ``dense``/``hybrid`` override; otherwise read from
            ``config.retrieval_strategy`` (default ``dense``).
        sparse_retriever: Optional BM25 retriever for hybrid mode
            (tests/injection); defaults to a Chroma-backed BM25 retriever.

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

    dense = ChromaRetriever(
        embedder,
        collection,
        client=client,
        collection_name=getattr(config, "collection_name", "airag_chunks"),
        persist_directory=getattr(config, "persist_directory", None),
        preprocessor=preprocessor or create_preprocessor(config),
        default_top_k=getattr(config, "retrieval_top_k", 5),
        default_score_threshold=getattr(config, "score_threshold", None),
    )

    resolved_strategy = strategy or getattr(config, "retrieval_strategy", "dense")
    if resolved_strategy not in VALID_RETRIEVAL_STRATEGIES:
        raise ValidationError(
            "retrieval_strategy must be one of "
            f"{', '.join(VALID_RETRIEVAL_STRATEGIES)}, got {resolved_strategy!r}"
        )
    if resolved_strategy == "dense":
        return dense

    sparse = sparse_retriever or ChromaBM25Retriever(dense.get_collection)
    return HybridRetriever(
        dense,
        sparse,
        dense_weight=getattr(config, "hybrid_dense_weight", 0.7),
        sparse_weight=getattr(config, "hybrid_sparse_weight", 0.3),
        candidate_multiplier=getattr(config, "hybrid_candidate_multiplier", 3),
        default_top_k=getattr(config, "retrieval_top_k", 5),
        default_score_threshold=getattr(config, "score_threshold", None),
    )


__all__ = ["create_preprocessor", "create_retriever"]
