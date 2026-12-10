"""
Configured retriever construction (steps 6.5, 10.1 and 10.2).

``IngestionConfig`` is the single source for ingestion and retrieval settings.
``create_preprocessor`` and ``create_retriever`` turn those settings into the
objects used at query time, while still allowing tests/API callers to inject an
embedder, collection, client, preprocessor, sparse retriever or reranker.

``create_retriever`` returns the dense ``ChromaRetriever`` by default. Setting
``retrieval_strategy: hybrid`` composes it with a Chroma-backed BM25 retriever
and weighted score fusion; enabling ``enable_reranking`` wraps either strategy
in a cross-encoder reranking retriever. Both features stay opt-in until 10.5
measures quality on a real corpus.
"""

from __future__ import annotations

from typing import Any

from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import Retriever
from src.airag.retrieval.bm25 import ChromaBM25Retriever
from src.airag.retrieval.chroma import ChromaRetriever
from src.airag.retrieval.hybrid import HybridRetriever
from src.airag.retrieval.preprocessing import QueryPreprocessor
from src.airag.retrieval.reranking import (
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_CANDIDATE_MULTIPLIER,
    DEFAULT_RERANKER_MODEL,
    CrossEncoderReranker,
    Reranker,
    RerankingRetriever,
)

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
    reranker: Reranker | None = None,
    enable_reranking: bool | None = None,
) -> Retriever:
    """Build a dense, hybrid and/or reranking retriever from settings.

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
        reranker: Optional reranker used when reranking is enabled
            (tests/injection); defaults to a lazy ``CrossEncoderReranker``.
        enable_reranking: Optional feature-flag override; otherwise read from
            ``config.enable_reranking`` (default ``False``).

    Returns:
        A retriever whose default ``top_k`` and ``score_threshold`` come from
        config and can be overridden per ``retrieve`` call. Reranked results
        expose cross-encoder probabilities as scores; the factory does not
        reuse the dense cosine threshold for the rerank stage.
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

    base: Retriever
    if resolved_strategy == "dense":
        base = dense
    else:
        sparse = sparse_retriever or ChromaBM25Retriever(dense.get_collection)
        base = HybridRetriever(
            dense,
            sparse,
            dense_weight=getattr(config, "hybrid_dense_weight", 0.7),
            sparse_weight=getattr(config, "hybrid_sparse_weight", 0.3),
            candidate_multiplier=getattr(
                config, "hybrid_candidate_multiplier", 3
            ),
            default_top_k=getattr(config, "retrieval_top_k", 5),
            default_score_threshold=getattr(config, "score_threshold", None),
        )

    resolved_reranking = (
        getattr(config, "enable_reranking", False)
        if enable_reranking is None
        else enable_reranking
    )
    if not isinstance(resolved_reranking, bool):
        raise ValidationError("enable_reranking must be a boolean")
    if not resolved_reranking:
        return base

    resolved_reranker = reranker or CrossEncoderReranker(
        model_name=getattr(
            config, "reranker_model", DEFAULT_RERANKER_MODEL
        ),
        batch_size=getattr(
            config, "reranker_batch_size", DEFAULT_RERANKER_BATCH_SIZE
        ),
    )
    return RerankingRetriever(
        base,
        resolved_reranker,
        candidate_multiplier=getattr(
            config,
            "reranker_candidate_multiplier",
            DEFAULT_RERANKER_CANDIDATE_MULTIPLIER,
        ),
        default_top_k=getattr(config, "retrieval_top_k", 5),
    )


__all__ = ["create_preprocessor", "create_retriever"]
