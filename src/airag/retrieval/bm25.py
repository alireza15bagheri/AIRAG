"""
BM25 sparse retrieval (step 10.1).

``BM25Retriever`` scores an in-memory corpus with ``rank-bm25`` and returns the
same :class:`RetrievalResult` shape as the dense retriever. ``ChromaBM25Retriever``
loads its corpus from a ChromaDB collection on each query, so newly ingested or
deleted documents are visible immediately without maintaining a second index.
The corpus is fetched lazily and metadata filters are delegated to Chroma.

The sparse score is raw BM25 (higher is better). It is intentionally not
comparable to dense cosine similarity; :class:`HybridRetriever` normalizes both
sides before fusion.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from src.airag.ingestion.chunking.base import Chunk
from src.airag.ingestion.exceptions import ValidationError, VectorStoreError
from src.airag.retrieval.base import (
    RetrievalResult,
    validate_score_threshold,
    validate_top_k,
)
from src.airag.retrieval.filters import matches_where

TokenizeFn = Callable[[str], list[str]]
CollectionGetter = Callable[[], Any]

_TOKEN_RE = re.compile(r"\w+")
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75
DEFAULT_EPSILON = 0.25


def default_tokenize(text: str) -> list[str]:
    """Lowercase and split text into word tokens (Unicode aware)."""
    return _TOKEN_RE.findall(text.lower())


def _validate_parameters(k1: float, b: float, epsilon: float) -> None:
    if not _is_finite_number(k1) or k1 < 0:
        raise ValidationError("k1 must be a finite non-negative number")
    if not _is_finite_number(b) or not 0 <= b <= 1:
        raise ValidationError("b must be a finite number between 0 and 1")
    if not _is_finite_number(epsilon) or epsilon < 0:
        raise ValidationError("epsilon must be a finite non-negative number")


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_query(query: Any) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValidationError("query must be a non-empty string")
    return query


def _validate_where_shape(where: Mapping[str, Any] | None) -> None:
    # ``matches_where`` performs structural validation; the result is unused.
    matches_where({}, where)


class BM25Retriever:
    """Rank an in-memory corpus with BM25."""

    def __init__(
        self,
        documents: Sequence[RetrievalResult] = (),
        *,
        tokenizer: TokenizeFn | None = None,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        epsilon: float = DEFAULT_EPSILON,
    ) -> None:
        """Build a BM25 index over ``documents``.

        Args:
            documents: Corpus results; IDs must be unique and text non-empty.
            tokenizer: Optional ``text -> list[str]`` tokenizer (defaults to
                lowercase word tokens).
            k1: Term-frequency saturation parameter.
            b: Document-length normalization parameter (``0..1``).
            epsilon: Floor factor used by ``rank-bm25`` for negative IDF weights.
        """
        if isinstance(documents, (str, bytes)):
            raise ValidationError("documents must be a sequence of RetrievalResult")
        items = list(documents)
        for item in items:
            if not isinstance(item, RetrievalResult):
                raise ValidationError("documents must contain RetrievalResult objects")
        ids = [item.chunk_id for item in items]
        if len(ids) != len(set(ids)):
            raise ValidationError("BM25 corpus chunk IDs must be unique")
        if tokenizer is not None and not callable(tokenizer):
            raise ValidationError("tokenizer must be callable")
        _validate_parameters(k1, b, epsilon)

        self.documents = tuple(items)
        self.tokenizer = tokenizer or default_tokenize
        self.k1 = float(k1)
        self.b = float(b)
        self.epsilon = float(epsilon)
        self._corpus_tokens = [self._tokenize(item.text) for item in self.documents]
        self._index = self._build_index()

    def _tokenize(self, text: str) -> list[str]:
        tokens = self.tokenizer(text)
        if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
            raise ValidationError("tokenizer must return a sequence of strings")
        result = list(tokens)
        if any(not isinstance(token, str) for token in result):
            raise ValidationError("tokenizer must return a sequence of strings")
        return result

    def _build_index(self) -> Any | None:
        if not self.documents or not any(self._corpus_tokens):
            return None
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as e:
            raise ValidationError("rank-bm25 is required for BM25 retrieval") from e
        try:
            return BM25Okapi(
                self._corpus_tokens,
                k1=self.k1,
                b=self.b,
                epsilon=self.epsilon,
            )
        except Exception as e:
            raise ValidationError(f"Could not build BM25 index: {e}") from e

    def __len__(self) -> int:
        """Return the number of indexed documents."""
        return len(self.documents)

    def retrieve(
        self,
        query: str,
        top_k: int | None = 5,
        *,
        score_threshold: float | None = None,
        where: Mapping[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """Return up to ``top_k`` documents ranked by descending BM25 score.

        ``where`` is evaluated against each result's metadata. Missing metadata
        keys do not match comparison filters (see :func:`matches_where`).
        """
        _validate_query(query)
        if top_k is None:
            top_k = 5
        validate_top_k(top_k)
        threshold = validate_score_threshold(score_threshold)
        _validate_where_shape(where)
        if self._index is None:
            return []
        tokens = self._tokenize(query)
        if not tokens:
            return []

        scores = [float(score) for score in self._index.get_scores(tokens)]
        ranked: list[tuple[int, float]] = []
        for index, (document, score) in enumerate(
            zip(self.documents, scores, strict=True)
        ):
            # BM25 returns 0 for documents sharing no query terms; those are
            # not matches and would otherwise fill the candidate pool.
            if score <= 0:
                continue
            if not matches_where(document.metadata, where):
                continue
            if threshold is not None and score < threshold:
                continue
            ranked.append((index, score))
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return [
            replace(
                self.documents[index],
                score=score,
                metadata=copy.deepcopy(self.documents[index].metadata),
            )
            for index, score in ranked[:top_k]
        ]


class ChromaBM25Retriever:
    """BM25 retriever that refreshes its corpus from a Chroma collection."""

    def __init__(
        self,
        collection_getter: CollectionGetter,
        *,
        tokenizer: TokenizeFn | None = None,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        epsilon: float = DEFAULT_EPSILON,
    ) -> None:
        """Initialize with a lazy ``() -> collection`` getter.

        The getter is called on every ``retrieve`` call so the sparse index
        follows ingestion/deletion without explicit cache invalidation.
        """
        if not callable(collection_getter):
            raise ValidationError("collection_getter must be callable")
        _validate_parameters(k1, b, epsilon)
        self.collection_getter = collection_getter
        self.tokenizer = tokenizer
        self.k1 = float(k1)
        self.b = float(b)
        self.epsilon = float(epsilon)

    def retrieve(
        self,
        query: str,
        top_k: int | None = 5,
        *,
        score_threshold: float | None = None,
        where: Mapping[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """Fetch the current corpus and return BM25-ranked matches."""
        _validate_query(query)
        if top_k is None:
            top_k = 5
        validate_top_k(top_k)
        threshold = validate_score_threshold(score_threshold)
        _validate_where_shape(where)
        documents = self._load_documents(where)
        if not documents:
            return []
        return BM25Retriever(
            documents,
            tokenizer=self.tokenizer,
            k1=self.k1,
            b=self.b,
            epsilon=self.epsilon,
        ).retrieve(query, top_k, score_threshold=threshold)

    def _load_documents(
        self, where: Mapping[str, Any] | None
    ) -> list[RetrievalResult]:
        try:
            collection = self.collection_getter()
        except VectorStoreError:
            raise
        except Exception as e:
            raise VectorStoreError(
                f"Could not open vector collection for BM25 search: {e}"
            ) from e
        try:
            response = collection.get(
                where=where,
                include=["documents", "metadatas"],
            )
        except Exception as e:
            raise VectorStoreError(f"BM25 corpus lookup failed: {e}") from e

        ids = list(response.get("ids") or [])
        metadatas = list(response.get("metadatas") or [])
        documents = list(response.get("documents") or [])
        results: list[RetrievalResult] = []
        for index, (chunk_id, metadata, document) in enumerate(
            zip(ids, metadatas, documents, strict=True)
        ):
            if document is None:
                continue
            meta = dict(metadata or {})
            resolved_id = str(chunk_id or meta.get("chunk_id") or f"unknown:{index}")
            chunk = Chunk(
                text=str(document),
                metadata=meta,
                chunk_index=int(meta.get("chunk_index", 0) or 0),
            )
            results.append(
                RetrievalResult.from_chunk(chunk, resolved_id, score=0.0)
            )
        return results


__all__ = [
    "BM25Retriever",
    "ChromaBM25Retriever",
    "DEFAULT_B",
    "DEFAULT_EPSILON",
    "DEFAULT_K1",
    "default_tokenize",
]
