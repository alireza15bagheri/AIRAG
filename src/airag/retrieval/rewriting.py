"""
Query rewriting and multi-query retrieval (step 10.3).

``RuleBasedQueryRewriter`` turns configured phrase alternatives into additional
query formulations, ``CachedQueryRewriter`` memoizes them in a bounded LRU cache
and ``MultiQueryRetriever`` retrieves a deeper candidate pool for every variant
and fuses the rankings.

Fusion keeps the maximum original retrieval score per chunk instead of
normalizing or using reciprocal ranks. That preserves the base retriever's
score scale (dense cosine, hybrid fused or reranker probability), so retrieval
and grounding thresholds keep their usual meaning. Ties are broken by the best
rank across variants and then by first appearance. Each fused result records
how many variants found it under ``metadata["multi_query_hits"]``.

The feature is opt-in: ``enable_multi_query`` defaults to ``False`` and an
empty rewrite map makes the rewriter return the original query only. Rewriting
is deterministic and local; callers can inject any object implementing the
``QueryRewriter`` protocol (for example an LLM-backed implementation) and wrap
it in ``CachedQueryRewriter`` to avoid repeated generation cost.
"""

from __future__ import annotations

import copy
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import (
    RetrievalResult,
    Retriever,
    validate_score_threshold,
    validate_top_k,
)

DEFAULT_MAX_VARIANTS = 3
DEFAULT_MULTI_QUERY_CANDIDATE_MULTIPLIER = 2
DEFAULT_MULTI_QUERY_CACHE_SIZE = 256

_WHITESPACE_RE = re.compile(r"\s+")


def _validate_query(query: Any) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValidationError("query must be a non-empty string")
    return query


def _validate_positive_integer(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(f"{name} must be a positive integer")
    return value


def _validate_non_negative_integer(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"{name} must be a non-negative integer")
    return value


def _dedupe_key(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip()).casefold()


def _validate_variants(values: Any) -> list[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValidationError("rewriter must return a sequence of strings")
    variants: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValidationError("rewriter variants must be non-empty strings")
        variants.append(value)
    return variants


def _validate_rewrite_map(
    rewrite_map: Any,
) -> dict[str, tuple[str, ...]]:
    if not isinstance(rewrite_map, Mapping):
        raise ValidationError("rewrite_map must be a mapping")
    rules: dict[str, tuple[str, ...]] = {}
    for source, targets in rewrite_map.items():
        if not isinstance(source, str) or not source.strip():
            raise ValidationError("rewrite_map keys must be non-empty strings")
        if isinstance(targets, (str, bytes)) or not isinstance(
            targets, Sequence
        ):
            raise ValidationError(
                "rewrite_map values must be sequences of strings"
            )
        alternatives: list[str] = []
        for target in targets:
            if not isinstance(target, str) or not target.strip():
                raise ValidationError(
                    "rewrite_map values must be non-empty strings"
                )
            alternatives.append(target)
        if not alternatives:
            raise ValidationError("rewrite_map values must not be empty")
        rules[source] = tuple(alternatives)
    return rules


def _merge_variants(
    query: str, rewritten: Sequence[str], max_variants: int
) -> list[str]:
    merged = [query]
    seen = {_dedupe_key(query)}
    for variant in rewritten:
        if len(merged) >= max_variants:
            break
        key = _dedupe_key(variant)
        if key in seen:
            continue
        seen.add(key)
        merged.append(variant)
    return merged


@runtime_checkable
class QueryRewriter(Protocol):
    """Contract for producing alternative formulations of a query."""

    def rewrite(
        self, query: str, max_variants: int = DEFAULT_MAX_VARIANTS
    ) -> list[str]:
        """Return variants of ``query``, including the original when possible."""
        ...


class RuleBasedQueryRewriter:
    """Apply configured phrase alternatives to build additional queries."""

    def __init__(self, rewrite_map: Mapping[str, Sequence[str]] | None = None) -> None:
        """Initialize the rewriter.

        Args:
            rewrite_map: Mapping of phrases to alternative formulations. Each
                rule is applied independently to the original query; matching
                is case-insensitive and respects word boundaries.
        """
        self.rewrite_map = _validate_rewrite_map(
            rewrite_map if rewrite_map is not None else {}
        )
        self._rules = tuple(
            (
                re.compile(
                    r"(?<!\w)" + re.escape(source) + r"(?!\w)",
                    re.IGNORECASE,
                ),
                targets,
            )
            for source, targets in self.rewrite_map.items()
        )

    def rewrite(
        self, query: str, max_variants: int = DEFAULT_MAX_VARIANTS
    ) -> list[str]:
        """Return the original query followed by configured variants.

        Only one phrase is replaced per generated variant, which keeps the
        output deterministic and prevents combinatorial explosion when several
        rules match the same query.
        """
        resolved_query = _validate_query(query)
        resolved_max = _validate_positive_integer(
            "max_variants", max_variants
        )
        variants = [resolved_query]
        seen = {_dedupe_key(resolved_query)}
        for pattern, targets in self._rules:
            for target in targets:
                if len(variants) >= resolved_max:
                    return variants
                def replace(
                    _match: re.Match[str], replacement: str = target
                ) -> str:
                    return replacement

                candidate = pattern.sub(replace, resolved_query)
                key = _dedupe_key(candidate)
                if key in seen:
                    continue
                seen.add(key)
                variants.append(candidate)
        return variants


@dataclass(frozen=True, slots=True)
class QueryCacheInfo:
    """Counters and size for a rewrite cache."""

    hits: int
    misses: int
    evictions: int
    size: int
    maxsize: int


class QueryRewriteCache:
    """Bounded least-recently-used cache for rewritten query variants."""

    def __init__(self, maxsize: int = DEFAULT_MULTI_QUERY_CACHE_SIZE) -> None:
        """Initialize the cache; ``maxsize=0`` disables storage."""
        self.maxsize = _validate_non_negative_integer("maxsize", maxsize)
        self._entries: OrderedDict[str, tuple[str, ...]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @staticmethod
    def make_key(query: str, max_variants: int) -> str:
        """Return a normalized cache key for a query and variant limit."""
        resolved_query = _validate_query(query)
        resolved_max = _validate_positive_integer(
            "max_variants", max_variants
        )
        normalized = _WHITESPACE_RE.sub(" ", resolved_query.strip())
        return f"{resolved_max}\x00{normalized}"

    def get(self, query: str, max_variants: int) -> tuple[str, ...] | None:
        """Return cached variants (marking a hit) or ``None`` (a miss)."""
        key = self.make_key(query, max_variants)
        cached = self._entries.get(key)
        if cached is None:
            self._misses += 1
            return None
        self._hits += 1
        self._entries.move_to_end(key)
        return cached

    def put(
        self, query: str, max_variants: int, variants: Sequence[str]
    ) -> tuple[str, ...]:
        """Store variants and return them as an immutable tuple."""
        key = self.make_key(query, max_variants)
        items = tuple(_validate_variants(variants))
        if self.maxsize == 0:
            return items
        self._entries[key] = items
        self._entries.move_to_end(key)
        while len(self._entries) > self.maxsize:
            self._entries.popitem(last=False)
            self._evictions += 1
        return items

    def clear(self) -> None:
        """Drop entries and reset counters."""
        self._entries.clear()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def cache_info(self) -> QueryCacheInfo:
        """Return a snapshot of cache counters and size."""
        return QueryCacheInfo(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            size=len(self._entries),
            maxsize=self.maxsize,
        )


class CachedQueryRewriter:
    """Memoize another rewriter in a bounded LRU cache."""

    def __init__(
        self,
        rewriter: QueryRewriter,
        *,
        cache_size: int = DEFAULT_MULTI_QUERY_CACHE_SIZE,
    ) -> None:
        """Initialize the cache around ``rewriter``."""
        if not callable(getattr(rewriter, "rewrite", None)):
            raise ValidationError("rewriter must expose a rewrite() method")
        self.rewriter = rewriter
        self.cache = QueryRewriteCache(cache_size)

    def rewrite(
        self, query: str, max_variants: int = DEFAULT_MAX_VARIANTS
    ) -> list[str]:
        """Return cached variants or call the wrapped rewriter once."""
        resolved_query = _validate_query(query)
        resolved_max = _validate_positive_integer(
            "max_variants", max_variants
        )
        cached = self.cache.get(resolved_query, resolved_max)
        if cached is not None:
            return list(cached)
        variants = _validate_variants(
            self.rewriter.rewrite(resolved_query, resolved_max)
        )[:resolved_max]
        return list(
            self.cache.put(resolved_query, resolved_max, variants)
        )

    def cache_info(self) -> QueryCacheInfo:
        """Return the underlying cache counters."""
        return self.cache.cache_info()


class MultiQueryRetriever:
    """Retrieve for several query variants and fuse by maximum score."""

    def __init__(
        self,
        base_retriever: Retriever,
        rewriter: QueryRewriter,
        *,
        max_variants: int = DEFAULT_MAX_VARIANTS,
        candidate_multiplier: int = DEFAULT_MULTI_QUERY_CANDIDATE_MULTIPLIER,
        default_top_k: int = 5,
        default_score_threshold: float | None = None,
    ) -> None:
        """Initialize the multi-query wrapper.

        Args:
            base_retriever: Retriever called once per query variant.
            rewriter: Object exposing ``rewrite(query, max_variants)``.
            max_variants: Total variants per query, including the original.
            candidate_multiplier: Per-variant candidate depth relative to
                ``top_k``.
            default_top_k: Top-k used when ``retrieve`` does not override it.
            default_score_threshold: Optional minimum fused (max) score.
        """
        if not callable(getattr(base_retriever, "retrieve", None)):
            raise ValidationError(
                "base_retriever must expose a retrieve() method"
            )
        if not callable(getattr(rewriter, "rewrite", None)):
            raise ValidationError("rewriter must expose a rewrite() method")

        self.base_retriever = base_retriever
        self.rewriter = rewriter
        self.max_variants = _validate_positive_integer(
            "max_variants", max_variants
        )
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
        """Retrieve for every variant and return fused top-k results.

        Each variant requests ``top_k * candidate_multiplier`` candidates from
        the base retriever with the same metadata filter and its own configured
        threshold. A chunk's fused score is the maximum score it received
        across variants; ties use the best rank and then first appearance.
        ``score_threshold`` applies to the fused score.
        """
        resolved_query = _validate_query(query)
        resolved_top_k = self.default_top_k if top_k is None else top_k
        validate_top_k(resolved_top_k)
        threshold = validate_score_threshold(
            self.default_score_threshold
            if score_threshold is None
            else score_threshold
        )
        variants = _merge_variants(
            resolved_query,
            _validate_variants(
                self.rewriter.rewrite(resolved_query, self.max_variants)
            ),
            self.max_variants,
        )
        candidate_k = resolved_top_k * self.candidate_multiplier
        best: dict[str, RetrievalResult] = {}
        hits: dict[str, int] = {}
        best_rank: dict[str, int] = {}
        first_seen: dict[str, int] = {}

        for variant in variants:
            results = list(
                self.base_retriever.retrieve(
                    variant,
                    candidate_k,
                    where=dict(where) if where else None,
                )
            )
            if any(
                not isinstance(item, RetrievalResult) for item in results
            ):
                raise ValidationError(
                    "base retriever must return RetrievalResult objects"
                )
            for rank, result in enumerate(results, start=1):
                chunk_id = result.chunk_id
                if chunk_id not in first_seen:
                    first_seen[chunk_id] = len(first_seen)
                    best_rank[chunk_id] = rank
                else:
                    best_rank[chunk_id] = min(best_rank[chunk_id], rank)
                hits[chunk_id] = hits.get(chunk_id, 0) + 1
                current = best.get(chunk_id)
                if current is None or result.score > current.score:
                    best[chunk_id] = result

        fused: list[RetrievalResult] = []
        for chunk_id, result in best.items():
            if threshold is not None and result.score < threshold:
                continue
            metadata = copy.deepcopy(result.metadata)
            metadata["multi_query_hits"] = hits[chunk_id]
            fused.append(
                RetrievalResult(
                    chunk_id=result.chunk_id,
                    text=result.text,
                    score=result.score,
                    source=result.source,
                    format=result.format,
                    page=result.page,
                    section=result.section,
                    metadata=metadata,
                )
            )
        fused.sort(
            key=lambda item: (
                -item.score,
                best_rank[item.chunk_id],
                first_seen[item.chunk_id],
            )
        )
        return fused[:resolved_top_k]


__all__ = [
    "CachedQueryRewriter",
    "DEFAULT_MAX_VARIANTS",
    "DEFAULT_MULTI_QUERY_CACHE_SIZE",
    "DEFAULT_MULTI_QUERY_CANDIDATE_MULTIPLIER",
    "MultiQueryRetriever",
    "QueryCacheInfo",
    "QueryRewriteCache",
    "QueryRewriter",
    "RuleBasedQueryRewriter",
]
