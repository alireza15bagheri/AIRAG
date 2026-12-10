"""
Metadata filter matching for sparse retrieval (step 10.1).

ChromaDB applies ``where`` filters inside the vector store, but BM25 runs over
an in-process corpus, so it needs the same operator semantics. This module
implements the commonly used Chroma metadata operators (``$eq``, ``$ne``,
``$in``, ``$nin``, ``$gt``, ``$gte``, ``$lt``, ``$lte``, ``$exists``) plus
``$and``/``$or``. Malformed filters raise :class:`ValidationError`; a missing
metadata key simply does not match a comparison.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from src.airag.ingestion.exceptions import ValidationError

_LOGICAL_OPERATORS = frozenset({"$and", "$or"})
_COMPARISON_OPERATORS = frozenset(
    {"$eq", "$ne", "$in", "$nin", "$gt", "$gte", "$lt", "$lte", "$exists"}
)
_MISSING = object()


def matches_where(metadata: Mapping[str, Any], where: Mapping[str, Any] | None) -> bool:
    """Return whether ``metadata`` satisfies a Chroma-style ``where`` filter.

    Args:
        metadata: Stored chunk metadata.
        where: Optional filter mapping. ``None`` or ``{}`` matches everything.

    Raises:
        ValidationError: If the metadata or filter structure is invalid.
    """
    if not isinstance(metadata, Mapping):
        raise ValidationError("metadata must be a mapping")
    if where is None:
        return True
    if not isinstance(where, Mapping):
        raise ValidationError("where must be a mapping")
    return all(_matches_clause(metadata, key, value) for key, value in where.items())


def _matches_clause(
    metadata: Mapping[str, Any], key: Any, condition: Any
) -> bool:
    if not isinstance(key, str):
        raise ValidationError("where keys must be strings")
    if key in _LOGICAL_OPERATORS:
        return _matches_logical(metadata, key, condition)
    if key.startswith("$"):
        raise ValidationError(f"Unsupported where operator: {key}")

    actual = metadata.get(key, _MISSING)
    if isinstance(condition, Mapping):
        if not condition:
            raise ValidationError(f"where condition for {key!r} must not be empty")
        return all(
            _compare(actual, operator, operand, key)
            for operator, operand in condition.items()
        )
    return actual is not _MISSING and actual == condition


def _matches_logical(
    metadata: Mapping[str, Any], operator: str, condition: Any
) -> bool:
    if (
        not isinstance(condition, Sequence)
        or isinstance(condition, (str, bytes))
        or not condition
    ):
        raise ValidationError(f"{operator} must be a non-empty list of filters")
    clauses: list[bool] = []
    for item in condition:
        if not isinstance(item, Mapping):
            raise ValidationError(f"{operator} entries must be mappings")
        clauses.append(all(_matches_clause(metadata, key, value) for key, value in item.items()))
    return all(clauses) if operator == "$and" else any(clauses)


def _compare(actual: Any, operator: Any, operand: Any, key: str) -> bool:
    if operator not in _COMPARISON_OPERATORS:
        raise ValidationError(f"Unsupported where operator: {operator}")
    if operator == "$exists":
        if not isinstance(operand, bool):
            raise ValidationError("$exists operand must be a boolean")
        return (actual is not _MISSING) is operand
    if actual is _MISSING:
        return False
    if operator == "$eq":
        return bool(actual == operand)
    if operator == "$ne":
        return bool(actual != operand)
    if operator in {"$in", "$nin"}:
        return _matches_membership(actual, operator, operand)
    if not _is_number(actual) or not _is_number(operand):
        return False
    if operator == "$gt":
        return bool(actual > operand)
    if operator == "$gte":
        return bool(actual >= operand)
    if operator == "$lt":
        return bool(actual < operand)
    return bool(actual <= operand)


def _matches_membership(actual: Any, operator: str, operand: Any) -> bool:
    if (
        not isinstance(operand, Sequence)
        or isinstance(operand, (str, bytes))
    ):
        raise ValidationError(f"{operator} operand must be a list")
    included = actual in operand
    return included if operator == "$in" else not included


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


__all__ = ["matches_where"]
