"""Retrieval package for querying stored chunks (Phase 6)."""

from __future__ import annotations

from src.airag.retrieval.base import (
    RetrievalResult,
    Retriever,
    validate_score_threshold,
    validate_top_k,
)
from src.airag.retrieval.bm25 import BM25Retriever, ChromaBM25Retriever
from src.airag.retrieval.chroma import ChromaRetriever
from src.airag.retrieval.factory import create_preprocessor, create_retriever
from src.airag.retrieval.hybrid import HybridRetriever
from src.airag.retrieval.parent_child import ParentExpandingRetriever
from src.airag.retrieval.preprocessing import QueryPreprocessor
from src.airag.retrieval.reranking import (
    CrossEncoderReranker,
    Reranker,
    RerankingRetriever,
)
from src.airag.retrieval.rewriting import (
    CachedQueryRewriter,
    MultiQueryRetriever,
    QueryCacheInfo,
    QueryRewriteCache,
    QueryRewriter,
    RuleBasedQueryRewriter,
)

_EVALUATION_NAMES = frozenset(
    {
        "DEFAULT_K",
        "EvaluationReport",
        "EvalCase",
        "EvalCaseResult",
        "FixtureRetriever",
        "evaluate",
        "format_report",
        "load_cases",
    }
)

_BENCHMARK_NAMES = frozenset(
    {
        "BenchmarkReport",
        "StrategyReport",
        "compare_configs",
        "compare_retrievers",
        "format_benchmark",
        "render_markdown",
    }
)


def __getattr__(name: str):
    """Lazily expose evaluation/benchmark helpers for clean module CLIs."""
    if name in _EVALUATION_NAMES:
        from src.airag.retrieval import evaluation

        value = getattr(evaluation, name)
        globals()[name] = value
        return value
    if name in _BENCHMARK_NAMES:
        from src.airag.retrieval import benchmark

        value = getattr(benchmark, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BM25Retriever",
    "CachedQueryRewriter",
    "ChromaBM25Retriever",
    "ChromaRetriever",
    "CrossEncoderReranker",
    "HybridRetriever",
    "MultiQueryRetriever",
    "ParentExpandingRetriever",
    "QueryCacheInfo",
    "QueryPreprocessor",
    "QueryRewriteCache",
    "QueryRewriter",
    "Reranker",
    "RerankingRetriever",
    "RuleBasedQueryRewriter",
    "create_preprocessor",
    "create_retriever",
    "DEFAULT_K",
    "EvaluationReport",
    "EvalCase",
    "EvalCaseResult",
    "FixtureRetriever",
    "evaluate",
    "format_report",
    "load_cases",
    "BenchmarkReport",
    "StrategyReport",
    "compare_configs",
    "compare_retrievers",
    "format_benchmark",
    "render_markdown",
    "RetrievalResult",
    "Retriever",
    "validate_score_threshold",
    "validate_top_k",
]
