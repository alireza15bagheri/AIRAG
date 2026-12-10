"""
Cross-encoder reranking (step 10.2).

``RerankingRetriever`` wraps any :class:`Retriever`, fetches a deeper candidate
pool than the final ``top_k`` and lets ``CrossEncoderReranker`` reorder those
candidates by scoring each ``(query, chunk_text)`` pair with a cross-encoder.

The default model is ``cross-encoder/ms-marco-MiniLM-L-6-v2``: a 6-layer
MiniLM trained on MS MARCO passage ranking. It is small enough for CPU
inference and the single-label output is passed through a sigmoid, so rerank
scores are relevance probabilities in ``[0, 1]``. The model is loaded lazily on
the first rerank call and can be replaced with an injected scorer in tests.
Because reranking changes the score scale and adds latency, the factory keeps
it behind the opt-in ``enable_reranking`` flag (default off) until step 10.5
measures quality on a real corpus.

Each reranked result keeps the original retrieval score under
``metadata["retrieval_score"]`` and exposes the cross-encoder probability as
``RetrievalResult.score``. Callers that enable reranking should recalibrate
``score_threshold``/grounding thresholds for the probability scale.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import (
    RetrievalResult,
    Retriever,
    validate_score_threshold,
    validate_top_k,
)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_BATCH_SIZE = 32
DEFAULT_RERANKER_CANDIDATE_MULTIPLIER = 3

Scorer = Callable[[Sequence[tuple[str, str]]], Sequence[float]]


def _validate_query(query: Any) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValidationError("query must be a non-empty string")
    return query


def _validate_positive_integer(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(f"{name} must be a positive integer")
    return value


def _validate_texts(texts: Any) -> list[str]:
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise ValidationError("texts must be a sequence of strings")
    items = list(texts)
    if any(not isinstance(text, str) or not text.strip() for text in items):
        raise ValidationError("texts must be a sequence of non-empty strings")
    return items


def _validate_results(results: Any) -> list[RetrievalResult]:
    if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
        raise ValidationError("results must be a sequence of RetrievalResult")
    items = list(results)
    if any(not isinstance(item, RetrievalResult) for item in items):
        raise ValidationError("results must contain RetrievalResult objects")
    return items


def _load_cross_encoder(model_name: str, batch_size: int) -> Scorer:
    """Build a lazy scorer around ``sentence_transformers.CrossEncoder``.

    The model and torch are imported here, never at module import time, so
    unit tests and the default (disabled) configuration stay model-free.
    """
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as e:
        raise ValidationError(
            "sentence-transformers is required for cross-encoder reranking"
        ) from e
    try:
        import torch
    except ImportError as e:
        raise ValidationError(
            "torch is required for cross-encoder reranking"
        ) from e
    try:
        model = CrossEncoder(model_name, activation_fn=torch.nn.Sigmoid())
    except Exception as e:
        raise ValidationError(
            f"Could not load reranker model {model_name!r}: {e}"
        ) from e

    def scorer(pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [
            float(score)
            for score in model.predict(list(pairs), batch_size=batch_size)
        ]

    return scorer


@runtime_checkable
class Reranker(Protocol):
    """Contract for reranking an existing candidate list."""

    def rerank(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Return ``results`` reordered by relevance, limited to ``top_k``."""
        ...


class CrossEncoderReranker:
    """Score query/chunk pairs with a cross-encoder and reorder candidates."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        scorer: Scorer | None = None,
        batch_size: int = DEFAULT_RERANKER_BATCH_SIZE,
    ) -> None:
        """Initialize the reranker without loading a model.

        Args:
            model_name: Sentence-transformers cross-encoder model name.
            scorer: Optional ``pairs -> scores`` callable (tests/injection);
                when omitted, the default cross-encoder loads on first use.
            batch_size: Pairs per cross-encoder prediction batch.
        """
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValidationError("model_name must be a non-empty string")
        if scorer is not None and not callable(scorer):
            raise ValidationError("scorer must be callable")
        self.model_name = model_name
        self.batch_size = _validate_positive_integer("batch_size", batch_size)
        self._scorer = scorer

    def _get_scorer(self) -> Scorer:
        if self._scorer is None:
            self._scorer = _load_cross_encoder(self.model_name, self.batch_size)
        return self._scorer

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return one relevance score per text for ``query``.

        Args:
            query: Non-empty query text.
            texts: Candidate chunk texts; an empty sequence returns ``[]``
                without loading the model.

        Raises:
            ValidationError: If inputs are malformed or the scorer output is
                not a matching sequence of finite numbers.
        """
        resolved_query = _validate_query(query)
        items = _validate_texts(texts)
        if not items:
            return []
        scorer = self._get_scorer()
        try:
            raw = scorer(
                [(resolved_query, text) for text in items]
            )
        except ValidationError:
            raise
        except Exception as e:
            raise ValidationError(f"Cross-encoder scoring failed: {e}") from e

        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            raise ValidationError("scorer must return a sequence of numbers")
        values = list(raw)
        if len(values) != len(items):
            raise ValidationError("scorer must return one score per text")

        scores: list[float] = []
        for value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValidationError("scorer scores must be finite numbers")
            scores.append(float(value))
        return scores

    def rerank(
        self,
        query: str,
        results: Sequence[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Return up to ``top_k`` results ordered by cross-encoder score.

        Ties keep their original candidate order. Metadata is deep-copied and
        the previous score is stored as ``metadata["retrieval_score"]``.
        """
        resolved_query = _validate_query(query)
        validate_top_k(top_k)
        items = _validate_results(results)
        if not items:
            return []

        scores = self.score(resolved_query, [item.text for item in items])
        order = sorted(
            range(len(items)),
            key=lambda index: (-scores[index], index),
        )
        return [
            _reranked_result(items[index], scores[index])
            for index in order[:top_k]
        ]


def _reranked_result(
    result: RetrievalResult, score: float
) -> RetrievalResult:
    metadata = copy.deepcopy(result.metadata)
    metadata["retrieval_score"] = result.score
    return RetrievalResult(
        chunk_id=result.chunk_id,
        text=result.text,
        score=score,
        source=result.source,
        format=result.format,
        page=result.page,
        section=result.section,
        metadata=metadata,
    )


class RerankingRetriever:
    """Fetch a deeper candidate pool from a retriever, then rerank it."""

    def __init__(
        self,
        base_retriever: Retriever,
        reranker: Reranker,
        *,
        candidate_multiplier: int = DEFAULT_RERANKER_CANDIDATE_MULTIPLIER,
        default_top_k: int = 5,
        default_score_threshold: float | None = None,
    ) -> None:
        """Initialize the wrapper.

        Args:
            base_retriever: Retriever supplying initial candidates.
            reranker: Object exposing ``rerank(query, results, top_k)``.
            candidate_multiplier: Candidate depth relative to ``top_k``.
            default_top_k: Top-k used when ``retrieve`` does not override it.
            default_score_threshold: Optional minimum rerank score.
        """
        if not callable(getattr(base_retriever, "retrieve", None)):
            raise ValidationError(
                "base_retriever must expose a retrieve() method"
            )
        if not callable(getattr(reranker, "rerank", None)):
            raise ValidationError("reranker must expose a rerank() method")

        self.base_retriever = base_retriever
        self.reranker = reranker
        self.candidate_multiplier = _validate_positive_integer(
            "candidate_multiplier", candidate_multiplier
        )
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
        """Return reranked results for ``query``.

        The base retriever is asked for ``top_k * candidate_multiplier``
        candidates and keeps its own configured threshold; ``score_threshold``
        here applies to rerank scores. An empty candidate list returns ``[]``
        without invoking the reranker.
        """
        resolved_query = _validate_query(query)
        resolved_top_k = self.default_top_k if top_k is None else top_k
        validate_top_k(resolved_top_k)
        threshold = validate_score_threshold(
            self.default_score_threshold
            if score_threshold is None
            else score_threshold
        )

        candidates = list(
            self.base_retriever.retrieve(
                resolved_query,
                resolved_top_k * self.candidate_multiplier,
                where=dict(where) if where else None,
            )
        )
        if any(
            not isinstance(item, RetrievalResult) for item in candidates
        ):
            raise ValidationError(
                "base retriever must return RetrievalResult objects"
            )
        if not candidates:
            return []

        reranked = list(
            self.reranker.rerank(
                resolved_query, candidates, resolved_top_k
            )
        )
        if any(
            not isinstance(item, RetrievalResult) for item in reranked
        ):
            raise ValidationError(
                "reranker must return RetrievalResult objects"
            )
        if threshold is not None:
            reranked = [
                item for item in reranked if item.score >= threshold
            ]
        return reranked[:resolved_top_k]


__all__ = [
    "CrossEncoderReranker",
    "DEFAULT_RERANKER_BATCH_SIZE",
    "DEFAULT_RERANKER_CANDIDATE_MULTIPLIER",
    "DEFAULT_RERANKER_MODEL",
    "Reranker",
    "RerankingRetriever",
]
