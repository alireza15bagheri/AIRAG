"""
Weighted hybrid retrieval (step 10.1).

``HybridRetriever`` combines a dense retriever (semantic cosine similarity) and
a sparse retriever (BM25) over the same corpus. Each side retrieves a deeper
candidate pool than the final ``top_k``; scores are normalized by the best score
in that query and combined with configurable weights::

    fused = dense_share * normalized_dense + sparse_share * normalized_sparse

A result found by only one retriever contributes zero for the missing side.
The fused score is therefore relative to the query's candidate pool, so callers
enabling hybrid mode should recalibrate ``score_threshold`` and grounding
thresholds instead of reusing dense-only cosine thresholds unchanged.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import (
    RetrievalResult,
    Retriever,
    validate_score_threshold,
    validate_top_k,
)

DEFAULT_DENSE_WEIGHT = 0.7
DEFAULT_SPARSE_WEIGHT = 0.3
DEFAULT_CANDIDATE_MULTIPLIER = 3


def _validate_weight(name: str, value: Any) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValidationError(f"{name} must be a finite non-negative number")
    return float(value)


def _validate_multiplier(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError("candidate_multiplier must be a positive integer")
    return value


def _normalized(results: list[RetrievalResult]) -> dict[str, float]:
    scores = {result.chunk_id: max(0.0, result.score) for result in results}
    if not scores:
        return {}
    high = max(scores.values())
    if high <= 0:
        return {}
    return {chunk_id: score / high for chunk_id, score in scores.items()}


def _with_score(result: RetrievalResult, score: float) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=result.chunk_id,
        text=result.text,
        score=score,
        source=result.source,
        format=result.format,
        page=result.page,
        section=result.section,
        metadata=copy.deepcopy(result.metadata),
    )


class HybridRetriever:
    """Fuse dense and sparse rankings with normalized weighted scores."""

    def __init__(
        self,
        dense_retriever: Retriever,
        sparse_retriever: Retriever,
        *,
        dense_weight: float = DEFAULT_DENSE_WEIGHT,
        sparse_weight: float = DEFAULT_SPARSE_WEIGHT,
        candidate_multiplier: int = DEFAULT_CANDIDATE_MULTIPLIER,
        default_top_k: int = 5,
        default_score_threshold: float | None = None,
    ) -> None:
        """Initialize the hybrid retriever.

        Args:
            dense_retriever: Semantic retriever (e.g. ``ChromaRetriever``).
            sparse_retriever: Keyword retriever (e.g. ``BM25Retriever``).
            dense_weight: Non-negative weight for normalized dense scores.
            sparse_weight: Non-negative weight for normalized BM25 scores.
            candidate_multiplier: Candidate pool depth relative to ``top_k``.
            default_top_k: Top-k used when ``retrieve`` does not override it.
            default_score_threshold: Optional minimum fused score.
        """
        for name, retriever in (
            ("dense_retriever", dense_retriever),
            ("sparse_retriever", sparse_retriever),
        ):
            if not callable(getattr(retriever, "retrieve", None)):
                raise ValidationError(f"{name} must expose a retrieve() method")

        resolved_dense = _validate_weight("dense_weight", dense_weight)
        resolved_sparse = _validate_weight("sparse_weight", sparse_weight)
        total = resolved_dense + resolved_sparse
        if total <= 0:
            raise ValidationError("dense_weight and sparse_weight must not both be zero")

        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.dense_weight = resolved_dense
        self.sparse_weight = resolved_sparse
        self.dense_share = resolved_dense / total
        self.sparse_share = resolved_sparse / total
        self.candidate_multiplier = _validate_multiplier(candidate_multiplier)
        self.default_top_k = validate_top_k(default_top_k)
        self.default_score_threshold = validate_score_threshold(
            default_score_threshold
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        *,
        score_threshold: float | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """Return the fused top-k results for ``query``.

        The components retrieve ``top_k * candidate_multiplier`` candidates and
        are called without an explicit threshold; their own configured defaults
        still apply. ``score_threshold`` is applied to the fused score.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("query must be a non-empty string")
        resolved_top_k = self.default_top_k if top_k is None else top_k
        validate_top_k(resolved_top_k)
        threshold = validate_score_threshold(
            self.default_score_threshold
            if score_threshold is None
            else score_threshold
        )
        candidate_k = resolved_top_k * self.candidate_multiplier
        dense = self._retrieve_component(
            self.dense_retriever, query, candidate_k, where
        )
        sparse = self._retrieve_component(
            self.sparse_retriever, query, candidate_k, where
        )
        return self._fuse(dense, sparse, resolved_top_k, threshold)

    @staticmethod
    def _retrieve_component(
        retriever: Retriever,
        query: str,
        candidate_k: int,
        where: Mapping[str, Any] | None,
    ) -> list[RetrievalResult]:
        results = list(retriever.retrieve(query, candidate_k, where=dict(where) if where else None))
        for result in results:
            if not isinstance(result, RetrievalResult):
                raise ValidationError(
                    "hybrid component retrievers must return RetrievalResult objects"
                )
        return results

    def _fuse(
        self,
        dense: list[RetrievalResult],
        sparse: list[RetrievalResult],
        top_k: int,
        threshold: float | None,
    ) -> list[RetrievalResult]:
        dense_by_id = {result.chunk_id: result for result in dense}
        sparse_by_id = {result.chunk_id: result for result in sparse}
        dense_scores = _normalized(dense)
        sparse_scores = _normalized(sparse)
        ordered_ids = list(dense_by_id) + [
            chunk_id for chunk_id in sparse_by_id if chunk_id not in dense_by_id
        ]

        fused: list[RetrievalResult] = []
        for chunk_id in ordered_ids:
            score = (
                self.dense_share * dense_scores.get(chunk_id, 0.0)
                + self.sparse_share * sparse_scores.get(chunk_id, 0.0)
            )
            if threshold is not None and score < threshold:
                continue
            base = dense_by_id.get(chunk_id)
            if base is None:
                base = sparse_by_id[chunk_id]
            fused.append(_with_score(base, score))
        fused.sort(key=lambda result: -result.score)
        return fused[:top_k]


__all__ = [
    "DEFAULT_CANDIDATE_MULTIPLIER",
    "DEFAULT_DENSE_WEIGHT",
    "DEFAULT_SPARSE_WEIGHT",
    "HybridRetriever",
]
