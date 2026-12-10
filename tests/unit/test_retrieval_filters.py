"""Unit tests for Chroma-style metadata filter matching (step 10.1)."""

from __future__ import annotations

from typing import Any

import pytest

from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.filters import matches_where


class TestEqualityFilters:
    def test_none_and_empty_filters_match(self) -> None:
        assert matches_where({"source": "a.md"}, None) is True
        assert matches_where({"source": "a.md"}, {}) is True

    def test_implicit_equality_and_missing_keys(self) -> None:
        metadata = {"source": "a.md", "page": 2}

        assert matches_where(metadata, {"source": "a.md"}) is True
        assert matches_where(metadata, {"source": "b.md"}) is False
        assert matches_where(metadata, {"missing": "x"}) is False

    @pytest.mark.parametrize(
        ("operator", "operand", "expected"),
        [
            ("$eq", "a.md", True),
            ("$eq", "b.md", False),
            ("$ne", "b.md", True),
            ("$ne", "a.md", False),
            ("$in", ["a.md", "c.md"], True),
            ("$in", ["b.md"], False),
            ("$nin", ["b.md"], True),
            ("$nin", ["a.md"], False),
            ("$in", [], False),
            ("$nin", [], True),
        ],
    )
    def test_string_operators(
        self, operator: str, operand: Any, expected: bool
    ) -> None:
        assert matches_where({"source": "a.md"}, {"source": {operator: operand}}) is expected

    @pytest.mark.parametrize(
        ("operator", "operand", "expected"),
        [
            ("$gt", 1, True),
            ("$gt", 2, False),
            ("$gte", 2, True),
            ("$lt", 3, True),
            ("$lt", 2, False),
            ("$lte", 2, True),
        ],
    )
    def test_numeric_comparisons(
        self, operator: str, operand: int, expected: bool
    ) -> None:
        assert matches_where({"page": 2}, {"page": {operator: operand}}) is expected

    def test_exists_operator(self) -> None:
        metadata = {"source": "a.md"}

        assert matches_where(metadata, {"source": {"$exists": True}}) is True
        assert matches_where(metadata, {"source": {"$exists": False}}) is False
        assert matches_where(metadata, {"page": {"$exists": False}}) is True
        assert matches_where(metadata, {"page": {"$exists": True}}) is False

    def test_missing_key_never_matches_comparisons(self) -> None:
        for condition in (
            {"$eq": 1},
            {"$ne": 1},
            {"$in": [1]},
            {"$nin": [1]},
            {"$gt": 0},
            {"$gte": 0},
            {"$lt": 0},
            {"$lte": 0},
        ):
            assert matches_where({}, {"page": condition}) is False

    def test_non_numeric_comparison_returns_false(self) -> None:
        assert matches_where({"page": "two"}, {"page": {"$gt": 1}}) is False
        assert matches_where({"page": 2}, {"page": {"$gt": "1"}}) is False
        assert matches_where({"page": True}, {"page": {"$gt": 0}}) is False
        assert matches_where({"page": 2}, {"page": {"$gt": float("nan")}}) is False


class TestLogicalFilters:
    def test_and_requires_every_clause(self) -> None:
        metadata = {"source": "a.md", "page": 2}

        assert matches_where(
            metadata,
            {"$and": [{"source": "a.md"}, {"page": {"$gte": 2}}]},
        ) is True
        assert matches_where(
            metadata,
            {"$and": [{"source": "a.md"}, {"page": {"$gt": 2}}]},
        ) is False

    def test_or_requires_one_clause(self) -> None:
        metadata = {"source": "a.md", "page": 2}

        assert matches_where(
            metadata,
            {"$or": [{"source": "missing.md"}, {"page": 2}]},
        ) is True
        assert matches_where(
            metadata,
            {"$or": [{"source": "missing.md"}, {"page": 3}]},
        ) is False

    def test_logical_and_plain_keys_combine(self) -> None:
        metadata = {"source": "a.md", "page": 2}

        assert matches_where(
            metadata,
            {"source": "a.md", "$or": [{"page": 1}, {"page": 2}]},
        ) is True


class TestInvalidFilters:
    def test_metadata_must_be_a_mapping(self) -> None:
        with pytest.raises(ValidationError, match="metadata must be a mapping"):
            matches_where(["not", "metadata"], {})  # type: ignore[arg-type]

    def test_where_must_be_a_mapping(self) -> None:
        with pytest.raises(ValidationError, match="where must be a mapping"):
            matches_where({}, ["source"])  # type: ignore[arg-type]

    def test_keys_must_be_strings(self) -> None:
        with pytest.raises(ValidationError, match="where keys must be strings"):
            matches_where({}, {1: "x"})  # type: ignore[dict-item]

    @pytest.mark.parametrize("operator", ["$and", "$or"])
    @pytest.mark.parametrize("condition", [None, "x", [], [1], {}])
    def test_logical_operator_requires_non_empty_mapping_list(
        self, operator: str, condition: Any
    ) -> None:
        with pytest.raises(ValidationError, match=f"\\{operator}"):
            matches_where({}, {operator: condition})

    def test_unknown_top_level_operator(self) -> None:
        with pytest.raises(ValidationError, match="Unsupported where operator"):
            matches_where({}, {"$foo": 1})

    def test_empty_nested_condition(self) -> None:
        with pytest.raises(ValidationError, match="must not be empty"):
            matches_where({}, {"source": {}})

    def test_unknown_nested_operator(self) -> None:
        with pytest.raises(ValidationError, match="Unsupported where operator"):
            matches_where({}, {"source": {"$foo": "a"}})

    def test_exists_requires_boolean(self) -> None:
        with pytest.raises(ValidationError, match="\\$exists operand must be a boolean"):
            matches_where({}, {"source": {"$exists": 1}})

    @pytest.mark.parametrize("operand", ["source", 1, {"a": 1}])
    def test_in_requires_a_sequence(self, operand: Any) -> None:
        with pytest.raises(ValidationError, match="operand must be a list"):
            matches_where({"source": "a"}, {"source": {"$in": operand}})
