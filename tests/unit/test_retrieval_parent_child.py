"""
Unit tests for parent expansion of parent-child retrieval (step 10.4).

Covers candidate depth, parent deduplication, child-level scores/thresholds,
metadata provenance, passthrough for non-parent chunks and validation.
"""

from __future__ import annotations

from typing import Any, cast

import pytest

from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import RetrievalResult
from src.airag.retrieval.parent_child import (
    DEFAULT_PARENT_CANDIDATE_MULTIPLIER,
    ParentExpandingRetriever,
)


def make_result(
    chunk_id: str,
    score: float,
    *,
    text: str = "child text",
    parent_id: str | None = None,
    parent_text: str | None = None,
    source: str = "doc.txt",
    page: int = 1,
) -> RetrievalResult:
    metadata: dict[str, Any] = {"source": source, "page": page}
    if parent_id is not None:
        metadata["parent_id"] = parent_id
    if parent_text is not None:
        metadata["parent_text"] = parent_text
    return RetrievalResult(
        chunk_id=chunk_id,
        text=text,
        score=score,
        source=source,
        page=page,
        metadata=metadata,
    )


class FakeRetriever:
    def __init__(self, results: list[Any] | None = None) -> None:
        self.results = results if results is not None else []
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        score_threshold: float | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[Any]:
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "score_threshold": score_threshold,
                "where": where,
            }
        )
        return self.results[:top_k]


class TestConstruction:
    def test_defaults(self) -> None:
        base = FakeRetriever()
        wrapper = ParentExpandingRetriever(base)

        assert wrapper.base_retriever is base
        assert (
            wrapper.candidate_multiplier
            == DEFAULT_PARENT_CANDIDATE_MULTIPLIER
            == 2
        )
        assert wrapper.default_top_k == 5
        assert wrapper.default_score_threshold is None

    def test_custom_values(self) -> None:
        wrapper = ParentExpandingRetriever(
            FakeRetriever(),
            candidate_multiplier=3,
            default_top_k=2,
            default_score_threshold=0.4,
        )

        assert wrapper.candidate_multiplier == 3
        assert wrapper.default_top_k == 2
        assert wrapper.default_score_threshold == 0.4

    def test_base_retriever_must_expose_retrieve(self) -> None:
        with pytest.raises(ValidationError, match="retrieve"):
            ParentExpandingRetriever(cast(Any, object()))

    @pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
    def test_candidate_multiplier_must_be_positive(self, value: Any) -> None:
        with pytest.raises(ValidationError, match="candidate_multiplier"):
            ParentExpandingRetriever(
                FakeRetriever(), candidate_multiplier=value
            )

    @pytest.mark.parametrize("value", [0, -1, True, 1.5])
    def test_default_top_k_must_be_positive(self, value: Any) -> None:
        with pytest.raises(ValidationError, match="top_k"):
            ParentExpandingRetriever(FakeRetriever(), default_top_k=value)

    @pytest.mark.parametrize("value", ["high", True, float("nan"), float("inf")])
    def test_default_threshold_must_be_finite(self, value: Any) -> None:
        with pytest.raises(ValidationError):
            ParentExpandingRetriever(
                FakeRetriever(), default_score_threshold=value
            )


class TestExpansion:
    def test_parent_text_replaces_child_and_duplicates_collapse(self) -> None:
        base = FakeRetriever(
            [
                make_result(
                    "c1",
                    0.9,
                    text="child one",
                    parent_id="p1",
                    parent_text="Parent one",
                ),
                make_result(
                    "c2",
                    0.8,
                    text="child two",
                    parent_id="p1",
                    parent_text="Parent one",
                ),
                make_result(
                    "c3",
                    0.7,
                    text="child three",
                    parent_id="p2",
                    parent_text="Parent two",
                ),
            ]
        )
        wrapper = ParentExpandingRetriever(base, default_top_k=2)

        results = wrapper.retrieve("query")

        assert [result.text for result in results] == [
            "Parent one",
            "Parent two",
        ]
        assert [result.chunk_id for result in results] == ["c1", "c3"]
        assert results[0].metadata["parent_expanded"] is True
        assert results[0].metadata["child_chunk_id"] == "c1"
        assert results[0].metadata["child_score"] == pytest.approx(0.9)
        assert results[0].metadata["parent_text"] == "Parent one"
        assert results[0].source == "doc.txt"
        assert results[0].page == 1
        assert base.calls == [
            {
                "query": "query",
                "top_k": 4,
                "score_threshold": None,
                "where": None,
            }
        ]

    def test_best_scoring_child_is_kept_for_each_parent(self) -> None:
        base = FakeRetriever(
            [
                make_result(
                    "c1",
                    0.5,
                    text="weaker child",
                    parent_id="p1",
                    parent_text="Parent one",
                ),
                make_result(
                    "c2",
                    0.9,
                    text="stronger child",
                    parent_id="p1",
                    parent_text="Parent one",
                ),
                make_result(
                    "c3",
                    0.8,
                    text="other child",
                    parent_id="p2",
                    parent_text="Parent two",
                ),
            ]
        )

        results = ParentExpandingRetriever(base, default_top_k=2).retrieve(
            "query"
        )

        assert [result.chunk_id for result in results] == ["c2", "c3"]
        assert results[0].metadata["child_chunk_id"] == "c2"
        assert results[0].metadata["child_score"] == pytest.approx(0.9)

    def test_non_parent_results_pass_through(self) -> None:
        first = make_result("a", 0.9, text="alpha")
        second = make_result("b", 0.8, text="beta")

        results = ParentExpandingRetriever(
            FakeRetriever([first, second]), default_top_k=2
        ).retrieve("query")

        assert [result.text for result in results] == ["alpha", "beta"]
        assert [result.chunk_id for result in results] == ["a", "b"]
        assert "parent_expanded" not in results[0].metadata

    def test_blank_parent_text_is_not_expanded(self) -> None:
        result = make_result(
            "c1",
            0.9,
            text="child",
            parent_id="p1",
            parent_text="   ",
        )

        expanded = ParentExpandingRetriever(
            FakeRetriever([result]), default_top_k=1
        ).retrieve("query")

        assert expanded[0].text == "child"
        assert "parent_expanded" not in expanded[0].metadata

    def test_non_string_parent_text_is_not_expanded(self) -> None:
        result = make_result("c1", 0.9, text="child")
        result.metadata["parent_text"] = 123

        expanded = ParentExpandingRetriever(
            FakeRetriever([result]), default_top_k=1
        ).retrieve("query")

        assert expanded[0].text == "child"

    def test_missing_or_non_string_parent_id_uses_child_id(self) -> None:
        for parent_id in (None, 123):
            result = make_result("c1", 0.9, text="child", parent_text="Parent")
            if parent_id is not None:
                result.metadata["parent_id"] = parent_id
            else:
                result.metadata.pop("parent_id", None)

            expanded = ParentExpandingRetriever(
                FakeRetriever([result]), default_top_k=1
            ).retrieve("query")

            assert expanded[0].text == "Parent"
            assert expanded[0].chunk_id == "c1"

    def test_non_dict_metadata_is_treated_as_child_only(self) -> None:
        result = RetrievalResult(
            chunk_id="c1",
            text="child",
            score=0.9,
            metadata=cast(Any, []),
        )

        expanded = ParentExpandingRetriever(
            FakeRetriever([result]), default_top_k=1
        ).retrieve("query")

        assert expanded[0].text == "child"

    def test_duplicate_non_parent_ids_are_deduplicated(self) -> None:
        first = make_result("same", 0.9, text="first")
        second = make_result("same", 0.8, text="second")

        expanded = ParentExpandingRetriever(
            FakeRetriever([first, second]), default_top_k=2
        ).retrieve("query")

        assert [result.text for result in expanded] == ["first"]

    def test_ties_preserve_first_appearance(self) -> None:
        first = make_result("first", 0.9, text="first")
        second = make_result("second", 0.9, text="second")

        expanded = ParentExpandingRetriever(
            FakeRetriever([first, second]), default_top_k=2
        ).retrieve("query")

        assert [result.text for result in expanded] == ["first", "second"]

    def test_threshold_applies_to_child_scores(self) -> None:
        base = FakeRetriever(
            [
                make_result(
                    "c1",
                    0.9,
                    parent_id="p1",
                    parent_text="Parent one",
                ),
                make_result(
                    "c2",
                    0.6,
                    parent_id="p2",
                    parent_text="Parent two",
                ),
            ]
        )
        wrapper = ParentExpandingRetriever(base, default_top_k=2)

        results = wrapper.retrieve("query", score_threshold=0.8)

        assert [result.text for result in results] == ["Parent one"]

    def test_default_threshold_is_used(self) -> None:
        wrapper = ParentExpandingRetriever(
            FakeRetriever(
                [
                    make_result(
                        "c1",
                        0.9,
                        parent_id="p1",
                        parent_text="Parent one",
                    ),
                    make_result(
                        "c2",
                        0.6,
                        parent_id="p2",
                        parent_text="Parent two",
                    ),
                ]
            ),
            default_top_k=2,
            default_score_threshold=0.8,
        )

        assert [
            result.text for result in wrapper.retrieve("query")
        ] == ["Parent one"]

    def test_explicit_top_k_and_where_are_forwarded(self) -> None:
        base = FakeRetriever([])
        wrapper = ParentExpandingRetriever(base, default_top_k=5)

        assert wrapper.retrieve(
            "query", top_k=3, where={"source": "a.txt"}
        ) == []
        assert base.calls[0]["top_k"] == 6
        assert base.calls[0]["where"] == {"source": "a.txt"}

    def test_default_top_k_is_used_when_omitted(self) -> None:
        base = FakeRetriever([])
        ParentExpandingRetriever(base, default_top_k=3).retrieve("query")
        assert base.calls[0]["top_k"] == 6

    @pytest.mark.parametrize("query", ["", "   ", None])
    def test_invalid_query_is_rejected(self, query: Any) -> None:
        with pytest.raises(ValidationError, match="query"):
            ParentExpandingRetriever(FakeRetriever()).retrieve(query)

    def test_invalid_top_k_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="top_k"):
            ParentExpandingRetriever(FakeRetriever()).retrieve(
                "query", top_k=0
            )

    def test_base_must_return_retrieval_results(self) -> None:
        with pytest.raises(ValidationError, match="RetrievalResult"):
            ParentExpandingRetriever(
                FakeRetriever([object()])
            ).retrieve("query")

    def test_empty_candidate_list(self) -> None:
        assert (
            ParentExpandingRetriever(FakeRetriever()).retrieve("query")
            == []
        )


class TestPackageExport:
    def test_package_reexport(self) -> None:
        from src.airag.retrieval import ParentExpandingRetriever as Exported

        assert Exported is ParentExpandingRetriever
