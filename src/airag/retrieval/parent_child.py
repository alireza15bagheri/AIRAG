"""
Parent expansion for parent-child retrieval (step 10.4).

Parent-child chunking indexes small child chunks but stores the surrounding
parent text in each child's metadata. ``ParentExpandingRetriever`` wraps any
retriever, fetches a deeper child-level candidate pool, replaces each child's
text with its parent text and keeps only the best-scoring child per parent.

Scores remain child-level (dense cosine, hybrid fused, multi-query best score or
cross-encoder probability), so ordering and thresholds keep their existing
meaning. The expanded result keeps the child ``chunk_id`` for traceability and
records ``child_chunk_id``/``child_score`` in metadata. Non-parent results pass
through unchanged.

The wrapper is applied by ``create_retriever`` only when
``IngestionConfig.chunker`` is ``parent_child``; it composes after reranking so
cross-encoders score the child passages that were actually retrieved.
"""

from __future__ import annotations

import copy
from typing import Any

from src.airag.ingestion.chunking.parent_child import (
    PARENT_ID_KEY,
    PARENT_TEXT_KEY,
)
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import (
    RetrievalResult,
    Retriever,
    validate_score_threshold,
    validate_top_k,
)

DEFAULT_PARENT_CANDIDATE_MULTIPLIER = 2


def _validate_query(query: Any) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValidationError("query must be a non-empty string")
    return query


def _validate_positive_integer(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(f"{name} must be a positive integer")
    return value


class ParentExpandingRetriever:
    """Expand retrieved child chunks to their surrounding parent text."""

    def __init__(
        self,
        base_retriever: Retriever,
        *,
        candidate_multiplier: int = DEFAULT_PARENT_CANDIDATE_MULTIPLIER,
        default_top_k: int = 5,
        default_score_threshold: float | None = None,
    ) -> None:
        """Initialize the wrapper.

        Args:
            base_retriever: Child-level retriever supplying candidates.
            candidate_multiplier: Child candidates fetched relative to
                ``top_k``; deeper pools compensate for children that collapse
                into the same parent.
            default_top_k: Top-k used when ``retrieve`` does not override it.
            default_score_threshold: Optional minimum child-level score.
        """
        if not callable(getattr(base_retriever, "retrieve", None)):
            raise ValidationError(
                "base_retriever must expose a retrieve() method"
            )
        self.base_retriever = base_retriever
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
        """Return up to ``top_k`` parent-expanded results, best first.

        The base retriever is asked for ``top_k * candidate_multiplier``
        candidates and keeps its own configured threshold. ``score_threshold``
        here applies to the final child-level score after expansion. Results
        without parent metadata are returned unchanged.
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
        if any(not isinstance(item, RetrievalResult) for item in candidates):
            raise ValidationError(
                "base retriever must return RetrievalResult objects"
            )

        expanded = self._expand(candidates)
        if threshold is not None:
            expanded = [item for item in expanded if item.score >= threshold]
        return expanded[:resolved_top_k]

    @staticmethod
    def _expand(candidates: list[RetrievalResult]) -> list[RetrievalResult]:
        """Deduplicate by parent, keeping the best-scoring child per parent."""
        ordered = sorted(
            enumerate(candidates),
            key=lambda item: (-item[1].score, item[0]),
        )
        seen: set[str] = set()
        expanded: list[RetrievalResult] = []
        for _, candidate in ordered:
            metadata = (
                candidate.metadata
                if isinstance(candidate.metadata, dict)
                else {}
            )
            parent_text = metadata.get(PARENT_TEXT_KEY)
            parent_id = metadata.get(PARENT_ID_KEY)
            if isinstance(parent_text, str) and parent_text.strip():
                expanded_result = _expanded_result(candidate, parent_text)
                key = (
                    parent_id
                    if isinstance(parent_id, str) and parent_id
                    else candidate.chunk_id
                )
            else:
                expanded_result = candidate
                key = candidate.chunk_id
            if key in seen:
                continue
            seen.add(key)
            expanded.append(expanded_result)
        return expanded


def _expanded_result(
    result: RetrievalResult, parent_text: str
) -> RetrievalResult:
    """Return ``result`` with parent text and child provenance metadata."""
    metadata = copy.deepcopy(result.metadata)
    metadata["parent_expanded"] = True
    metadata["child_chunk_id"] = result.chunk_id
    metadata["child_score"] = result.score
    return RetrievalResult(
        chunk_id=result.chunk_id,
        text=parent_text,
        score=result.score,
        source=result.source,
        format=result.format,
        page=result.page,
        section=result.section,
        metadata=metadata,
    )


__all__ = [
    "DEFAULT_PARENT_CANDIDATE_MULTIPLIER",
    "ParentExpandingRetriever",
]
