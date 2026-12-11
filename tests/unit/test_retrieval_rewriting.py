"""Unit tests for query rewriting and multi-query retrieval (step 10.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import src.airag.retrieval as retrieval_package
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval import (
    CachedQueryRewriter,
    FixtureRetriever,
    MultiQueryRetriever,
    QueryCacheInfo,
    QueryRewriteCache,
    QueryRewriter,
    RetrievalResult,
    Retriever,
    RuleBasedQueryRewriter,
    evaluate,
    load_cases,
)
from src.airag.retrieval.rewriting import (
    DEFAULT_MAX_VARIANTS,
    DEFAULT_MULTI_QUERY_CACHE_SIZE,
    DEFAULT_MULTI_QUERY_CANDIDATE_MULTIPLIER,
)

FIXTURE = Path("tests/fixtures/queries.jsonl")
_DEFAULT = object()


def make_result(
    chunk_id: str,
    score: float = 0.5,
    *,
    text: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        text=text or f"Text for {chunk_id}",
        score=score,
        source="guide.md",
        metadata=metadata or {"source": "guide.md"},
    )


class FakeBaseRetriever:
    def __init__(
        self,
        responses: Any = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.responses = responses if responses is not None else {}
        self.error = error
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
        if self.error is not None:
            raise self.error
        if isinstance(self.responses, dict):
            items = self.responses.get(query, [])
        else:
            items = self.responses
        return list(items)[:top_k]


class FakeRewriter:
    def __init__(
        self,
        variants: Any = _DEFAULT,
        *,
        error: Exception | None = None,
    ) -> None:
        self.variants = variants
        self.error = error
        self.calls: list[tuple[str, int]] = []

    def rewrite(
        self, query: str, max_variants: int = DEFAULT_MAX_VARIANTS
    ) -> Any:
        self.calls.append((query, max_variants))
        if self.error is not None:
            raise self.error
        if self.variants is _DEFAULT:
            return [query]
        return self.variants


def ids(results: list[RetrievalResult]) -> list[str]:
    return [result.chunk_id for result in results]


class TestRuleBasedRewriterConstruction:
    def test_defaults_and_protocol(self) -> None:
        rewriter = RuleBasedQueryRewriter()

        assert isinstance(rewriter, QueryRewriter)
        assert rewriter.rewrite_map == {}

    def test_rules_are_stored_as_tuples(self) -> None:
        rewriter = RuleBasedQueryRewriter(
            {"faq": ["frequently asked questions", "help"]}
        )

        assert rewriter.rewrite_map == {
            "faq": ("frequently asked questions", "help")
        }

    @pytest.mark.parametrize(
        ("rewrite_map", "message"),
        [
            ("faq", "rewrite_map must be a mapping"),
            (["faq"], "rewrite_map must be a mapping"),
            ({"": ["x"]}, "rewrite_map keys"),
            ({1: ["x"]}, "rewrite_map keys"),
            ({"faq": "help"}, "rewrite_map values must be sequences"),
            ({"faq": []}, "rewrite_map values must not be empty"),
            ({"faq": [""]}, "rewrite_map values must be non-empty"),
            ({"faq": [1]}, "rewrite_map values must be non-empty"),
        ],
    )
    def test_invalid_rewrite_maps(
        self, rewrite_map: Any, message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            RuleBasedQueryRewriter(rewrite_map)


class TestRuleBasedRewrite:
    def test_without_rules_returns_original(self) -> None:
        assert RuleBasedQueryRewriter().rewrite("What is RAG?") == [
            "What is RAG?"
        ]

    def test_rule_generates_variant_case_insensitively(self) -> None:
        rewriter = RuleBasedQueryRewriter(
            {"rag": ["retrieval augmented generation"]}
        )

        assert rewriter.rewrite("What is RAG?") == [
            "What is RAG?",
            "What is retrieval augmented generation?",
        ]

    def test_word_boundaries_are_respected(self) -> None:
        rewriter = RuleBasedQueryRewriter({"rag": ["x"]})

        assert rewriter.rewrite("ragged") == ["ragged"]
        assert rewriter.rewrite("ragged rag") == ["ragged rag", "ragged x"]

    def test_phrase_rules_match_spaces(self) -> None:
        rewriter = RuleBasedQueryRewriter({"set up": ["configure"]})

        assert rewriter.rewrite("how to set up") == [
            "how to set up",
            "how to configure",
        ]

    def test_multiple_alternatives_are_returned(self) -> None:
        rewriter = RuleBasedQueryRewriter(
            {"faq": ["frequently asked questions", "help"]}
        )

        assert rewriter.rewrite("faq") == [
            "faq",
            "frequently asked questions",
            "help",
        ]

    def test_rules_apply_independently_to_original(self) -> None:
        rewriter = RuleBasedQueryRewriter(
            {"alpha": ["a"], "beta": ["b"]}
        )

        assert rewriter.rewrite("alpha beta") == [
            "alpha beta",
            "a beta",
            "alpha b",
        ]

    def test_duplicate_variants_are_removed(self) -> None:
        rewriter = RuleBasedQueryRewriter(
            {"rag": ["retrieval", "retrieval"]}
        )

        assert rewriter.rewrite("rag") == ["rag", "retrieval"]

    def test_replacement_text_is_literal(self) -> None:
        rewriter = RuleBasedQueryRewriter({"rag": [r"r\1"]})

        assert rewriter.rewrite("rag") == ["rag", r"r\1"]

    def test_special_characters_in_phrases_are_literal(self) -> None:
        rewriter = RuleBasedQueryRewriter({"c++": ["cpp"]})

        assert rewriter.rewrite("learn c++") == ["learn c++", "learn cpp"]

    def test_max_variants_caps_output(self) -> None:
        rewriter = RuleBasedQueryRewriter(
            {"faq": ["one", "two", "three"]}
        )

        assert rewriter.rewrite("faq", max_variants=2) == ["faq", "one"]

    def test_max_variants_one_returns_original(self) -> None:
        rewriter = RuleBasedQueryRewriter({"faq": ["one"]})

        assert rewriter.rewrite("faq", max_variants=1) == ["faq"]

    @pytest.mark.parametrize("query", ["", "   ", 1, None])
    def test_invalid_query(self, query: Any) -> None:
        with pytest.raises(ValidationError, match="non-empty string"):
            RuleBasedQueryRewriter().rewrite(query)

    @pytest.mark.parametrize("max_variants", [0, -1, True, 1.5, "3"])
    def test_invalid_max_variants(self, max_variants: Any) -> None:
        with pytest.raises(ValidationError, match="max_variants"):
            RuleBasedQueryRewriter().rewrite(
                "query", max_variants=max_variants
            )


class TestQueryRewriteCache:
    def test_starts_empty(self) -> None:
        cache = QueryRewriteCache(maxsize=4)

        assert cache.cache_info() == QueryCacheInfo(
            hits=0, misses=0, evictions=0, size=0, maxsize=4
        )

    def test_miss_then_hit(self) -> None:
        cache = QueryRewriteCache()

        assert cache.get("query", 2) is None
        stored = cache.put("query", 2, ["query", "expanded"])

        assert stored == ("query", "expanded")
        assert cache.get("query", 2) == ("query", "expanded")
        info = cache.cache_info()
        assert (info.hits, info.misses, info.size) == (1, 1, 1)

    def test_key_normalizes_whitespace(self) -> None:
        cache = QueryRewriteCache()

        cache.put("  a   b  ", 2, ["a b"])
        assert cache.get("a b", 2) == ("a b",)

    def test_key_includes_max_variants(self) -> None:
        cache = QueryRewriteCache()

        cache.put("query", 2, ["one"])
        cache.put("query", 3, ["two"])

        assert cache.get("query", 2) == ("one",)
        assert cache.get("query", 3) == ("two",)
        assert cache.cache_info().size == 2

    def test_put_replaces_existing_entry(self) -> None:
        cache = QueryRewriteCache()

        cache.put("query", 2, ["one"])
        cache.put("query", 2, ["two"])

        assert cache.get("query", 2) == ("two",)
        assert cache.cache_info().size == 1

    def test_lru_eviction(self) -> None:
        cache = QueryRewriteCache(maxsize=2)
        cache.put("one", 2, ["one"])
        cache.put("two", 2, ["two"])
        cache.get("one", 2)

        cache.put("three", 2, ["three"])

        assert cache.get("two", 2) is None
        assert cache.get("one", 2) == ("one",)
        assert cache.get("three", 2) == ("three",)
        assert cache.cache_info().evictions == 1

    def test_zero_maxsize_disables_storage(self) -> None:
        cache = QueryRewriteCache(maxsize=0)

        assert cache.put("query", 2, ["query"]) == ("query",)
        assert cache.get("query", 2) is None
        assert cache.cache_info().size == 0
        assert cache.cache_info().evictions == 0

    def test_clear_resets_entries_and_counters(self) -> None:
        cache = QueryRewriteCache(maxsize=1)
        cache.get("miss", 2)
        cache.put("query", 2, ["query"])
        cache.get("query", 2)

        cache.clear()

        assert cache.cache_info() == QueryCacheInfo(
            hits=0, misses=0, evictions=0, size=0, maxsize=1
        )

    @pytest.mark.parametrize("maxsize", [-1, True, 1.5, "2", None])
    def test_invalid_maxsize(self, maxsize: Any) -> None:
        with pytest.raises(ValidationError, match="maxsize"):
            QueryRewriteCache(maxsize=maxsize)

    @pytest.mark.parametrize("query", ["", "   ", 1, None])
    def test_invalid_query(self, query: Any) -> None:
        cache = QueryRewriteCache()

        with pytest.raises(ValidationError, match="non-empty string"):
            cache.get(query, 2)
        with pytest.raises(ValidationError, match="non-empty string"):
            cache.put(query, 2, ["x"])

    @pytest.mark.parametrize("max_variants", [0, -1, True, 1.5])
    def test_invalid_max_variants(self, max_variants: Any) -> None:
        cache = QueryRewriteCache()

        with pytest.raises(ValidationError, match="max_variants"):
            cache.get("query", max_variants)
        with pytest.raises(ValidationError, match="max_variants"):
            cache.put("query", max_variants, ["x"])

    @pytest.mark.parametrize(
        "variants", [None, "text", 123, [""], [1], [(1, 2)]]
    )
    def test_invalid_variants(self, variants: Any) -> None:
        with pytest.raises(ValidationError, match="nonzero|non-empty|sequence"):
            QueryRewriteCache().put("query", 2, variants)


class TestCachedQueryRewriter:
    def test_defaults_and_protocol(self) -> None:
        rewriter = FakeRewriter()
        cached = CachedQueryRewriter(rewriter)

        assert isinstance(cached, QueryRewriter)
        assert cached.rewriter is rewriter
        assert cached.cache.maxsize == DEFAULT_MULTI_QUERY_CACHE_SIZE

    @pytest.mark.parametrize("rewriter", [None, object(), "rewriter"])
    def test_rewriter_is_required(self, rewriter: Any) -> None:
        with pytest.raises(ValidationError, match="rewrite\\(\\) method"):
            CachedQueryRewriter(rewriter)

    def test_second_call_is_served_from_cache(self) -> None:
        underlying = FakeRewriter(["query", "expanded"])
        cached = CachedQueryRewriter(underlying)

        first = cached.rewrite("query", max_variants=3)
        second = cached.rewrite("query", 3)

        assert first == ["query", "expanded"]
        assert second == ["query", "expanded"]
        assert underlying.calls == [("query", 3)]
        info = cached.cache_info()
        assert (info.hits, info.misses, info.size) == (1, 1, 1)

    def test_returned_list_is_a_copy(self) -> None:
        cached = CachedQueryRewriter(FakeRewriter(["query", "expanded"]))

        first = cached.rewrite("query", 2)
        first.append("mutated")

        assert cached.rewrite("query", 2) == ["query", "expanded"]

    def test_output_is_capped_by_max_variants(self) -> None:
        cached = CachedQueryRewriter(
            FakeRewriter(["query", "one", "two", "three"])
        )

        assert cached.rewrite("query", 2) == ["query", "one"]

    def test_max_variants_is_part_of_the_key(self) -> None:
        underlying = FakeRewriter(["query", "expanded"])
        cached = CachedQueryRewriter(underlying)

        cached.rewrite("query", 2)
        cached.rewrite("query", 3)

        assert underlying.calls == [("query", 2), ("query", 3)]

    def test_clear_resets_cache(self) -> None:
        underlying = FakeRewriter(["query"])
        cached = CachedQueryRewriter(underlying)
        cached.rewrite("query")
        cached.cache.clear()

        cached.rewrite("query")

        assert len(underlying.calls) == 2

    @pytest.mark.parametrize(
        "output", [None, "text", 123, [""], [1], [(1, 2)]]
    )
    def test_invalid_rewriter_output(self, output: Any) -> None:
        with pytest.raises(ValidationError, match="nonzero|non-empty|sequence"):
            CachedQueryRewriter(FakeRewriter(output)).rewrite("query")

    @pytest.mark.parametrize("query", ["", "   ", 1, None])
    def test_invalid_query_does_not_call_rewriter(self, query: Any) -> None:
        underlying = FakeRewriter()

        with pytest.raises(ValidationError, match="non-empty string"):
            CachedQueryRewriter(underlying).rewrite(query)

        assert underlying.calls == []

    @pytest.mark.parametrize("max_variants", [0, -1, True, 1.5])
    def test_invalid_max_variants(self, max_variants: Any) -> None:
        underlying = FakeRewriter()

        with pytest.raises(ValidationError, match="max_variants"):
            CachedQueryRewriter(underlying).rewrite(
                "query", max_variants=max_variants
            )

        assert underlying.calls == []

    def test_rewriter_errors_propagate(self) -> None:
        cached = CachedQueryRewriter(
            FakeRewriter(error=RuntimeError("rewrite down"))
        )

        with pytest.raises(RuntimeError, match="rewrite down"):
            cached.rewrite("query")

    def test_empty_output_is_cached(self) -> None:
        underlying = FakeRewriter([])
        cached = CachedQueryRewriter(underlying)

        assert cached.rewrite("query") == []
        assert cached.rewrite("query") == []
        assert len(underlying.calls) == 1


class TestMultiQueryConstruction:
    def test_defaults_and_protocol(self) -> None:
        base = FakeBaseRetriever()
        rewriter = FakeRewriter()
        retriever = MultiQueryRetriever(base, rewriter)

        assert isinstance(retriever, Retriever)
        assert retriever.base_retriever is base
        assert retriever.rewriter is rewriter
        assert retriever.max_variants == DEFAULT_MAX_VARIANTS
        assert (
            retriever.candidate_multiplier
            == DEFAULT_MULTI_QUERY_CANDIDATE_MULTIPLIER
        )
        assert retriever.default_top_k == 5
        assert retriever.default_score_threshold is None

    def test_base_retriever_is_required(self) -> None:
        with pytest.raises(ValidationError, match="base_retriever"):
            MultiQueryRetriever(object(), FakeRewriter())

    def test_rewriter_is_required(self) -> None:
        with pytest.raises(ValidationError, match="rewriter"):
            MultiQueryRetriever(FakeBaseRetriever(), object())

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"max_variants": 0}, "max_variants"),
            ({"max_variants": True}, "max_variants"),
            ({"max_variants": 1.5}, "max_variants"),
            ({"candidate_multiplier": 0}, "candidate_multiplier"),
            ({"candidate_multiplier": True}, "candidate_multiplier"),
            ({"candidate_multiplier": 1.5}, "candidate_multiplier"),
            ({"default_top_k": 0}, "top_k"),
            ({"default_score_threshold": float("nan")}, "finite"),
        ],
    )
    def test_invalid_options(
        self, kwargs: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            MultiQueryRetriever(
                FakeBaseRetriever(), FakeRewriter(), **kwargs
            )


class TestMultiQueryRetrieval:
    def test_retrieves_each_variant_and_fuses_by_score(self) -> None:
        base = FakeBaseRetriever(
            {
                "query": [make_result("original", 0.5)],
                "expanded": [make_result("expanded", 0.6)],
            }
        )
        rewriter = FakeRewriter(["expanded"])
        retriever = MultiQueryRetriever(
            base, rewriter, candidate_multiplier=2, default_top_k=2
        )

        results = retriever.retrieve("query", where={"source": "a.md"})

        assert ids(results) == ["expanded", "original"]
        assert rewriter.calls == [("query", 3)]
        assert base.calls == [
            {
                "query": "query",
                "top_k": 4,
                "score_threshold": None,
                "where": {"source": "a.md"},
            },
            {
                "query": "expanded",
                "top_k": 4,
                "score_threshold": None,
                "where": {"source": "a.md"},
            },
        ]

    def test_max_score_wins_for_duplicate_chunks(self) -> None:
        base = FakeBaseRetriever(
            {
                "query": [
                    make_result("a", 0.9),
                    make_result("b", 0.5),
                ],
                "expanded": [
                    make_result("a", 0.2),
                    make_result("b", 0.8),
                ],
            }
        )
        retriever = MultiQueryRetriever(
            base, FakeRewriter(["expanded"])
        )

        results = retriever.retrieve("query", top_k=2)

        assert ids(results) == ["a", "b"]
        assert results[0].score == pytest.approx(0.9)
        assert results[1].score == pytest.approx(0.8)
        assert results[0].metadata["multi_query_hits"] == 2
        assert results[1].metadata["multi_query_hits"] == 2

    def test_threshold_applies_to_fused_score(self) -> None:
        base = FakeBaseRetriever(
            {
                "query": [
                    make_result("a", 0.9),
                    make_result("b", 0.4),
                ]
            }
        )
        retriever = MultiQueryRetriever(
            base, FakeRewriter(), default_score_threshold=0.5
        )

        assert ids(retriever.retrieve("query")) == ["a"]
        assert ids(
            retriever.retrieve("query", score_threshold=0.95)
        ) == []

    def test_empty_results_return_empty(self) -> None:
        retriever = MultiQueryRetriever(
            FakeBaseRetriever(), FakeRewriter()
        )

        assert retriever.retrieve("query") == []

    def test_original_query_is_prepended_when_omitted(self) -> None:
        base = FakeBaseRetriever(
            {
                "query": [make_result("original")],
                "expanded": [make_result("expanded")],
            }
        )
        retriever = MultiQueryRetriever(
            base, FakeRewriter(["expanded"]), candidate_multiplier=1
        )

        results = retriever.retrieve("query")

        assert ids(results) == ["original", "expanded"]
        assert [call["query"] for call in base.calls] == [
            "query",
            "expanded",
        ]

    def test_duplicate_variants_are_removed_case_insensitively(self) -> None:
        base = FakeBaseRetriever()
        retriever = MultiQueryRetriever(
            base, FakeRewriter(["QUERY", " query ", "expanded"])
        )

        retriever.retrieve("query")

        assert [call["query"] for call in base.calls] == [
            "query",
            "expanded",
        ]

    def test_max_variants_limits_base_calls(self) -> None:
        base = FakeBaseRetriever()
        retriever = MultiQueryRetriever(
            base,
            FakeRewriter(["one", "two", "three"]),
            max_variants=2,
        )

        retriever.retrieve("query")

        assert [call["query"] for call in base.calls] == ["query", "one"]

    def test_empty_rewriter_output_uses_original(self) -> None:
        base = FakeBaseRetriever({"query": [make_result("original")]})
        retriever = MultiQueryRetriever(base, FakeRewriter([]))

        results = retriever.retrieve("query")

        assert ids(results) == ["original"]
        assert [call["query"] for call in base.calls] == ["query"]

    def test_equal_scores_use_best_rank(self) -> None:
        base = FakeBaseRetriever(
            {
                "query": [
                    make_result("a", 0.5),
                    make_result("c", 0.5),
                ],
                "expanded": [make_result("b", 0.5)],
            }
        )
        retriever = MultiQueryRetriever(
            base, FakeRewriter(["expanded"])
        )

        assert ids(retriever.retrieve("query", top_k=3)) == [
            "a",
            "b",
            "c",
        ]

    def test_equal_rank_uses_first_seen(self) -> None:
        base = FakeBaseRetriever(
            {
                "query": [
                    make_result("a", 0.5),
                    make_result("b", 0.5),
                ],
                "expanded": [make_result("b", 0.5)],
            }
        )
        retriever = MultiQueryRetriever(
            base, FakeRewriter(["expanded"])
        )

        assert ids(retriever.retrieve("query", top_k=2)) == ["a", "b"]

    def test_metadata_is_deep_copied(self) -> None:
        original = make_result(
            "a", 0.5, metadata={"source": "guide.md", "tags": ["x"]}
        )
        retriever = MultiQueryRetriever(
            FakeBaseRetriever({"query": [original]}), FakeRewriter()
        )

        result = retriever.retrieve("query")[0]
        result.metadata["tags"].append("y")

        assert original.metadata["tags"] == ["x"]
        assert result.metadata["multi_query_hits"] == 1

    def test_where_is_forwarded_and_empty_where_is_none(self) -> None:
        base = FakeBaseRetriever()
        retriever = MultiQueryRetriever(base, FakeRewriter())

        retriever.retrieve("query", where={"source": "a.md"})
        retriever.retrieve("query", where={})

        assert base.calls[0]["where"] == {"source": "a.md"}
        assert base.calls[1]["where"] is None

    def test_invalid_query_does_not_call_rewriter(self) -> None:
        rewriter = FakeRewriter()

        with pytest.raises(ValidationError, match="non-empty string"):
            MultiQueryRetriever(
                FakeBaseRetriever(), rewriter
            ).retrieve("")

        assert rewriter.calls == []

    @pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "3"])
    def test_invalid_top_k_does_not_call_rewriter(self, top_k: Any) -> None:
        rewriter = FakeRewriter()

        with pytest.raises(ValidationError, match="top_k"):
            MultiQueryRetriever(
                FakeBaseRetriever(), rewriter
            ).retrieve("query", top_k=top_k)

        assert rewriter.calls == []

    @pytest.mark.parametrize("threshold", ["high", True, float("nan")])
    def test_invalid_threshold(self, threshold: Any) -> None:
        with pytest.raises(ValidationError):
            MultiQueryRetriever(
                FakeBaseRetriever(), FakeRewriter()
            ).retrieve("query", score_threshold=threshold)

    @pytest.mark.parametrize(
        "output", [None, "text", 123, [""], [1], [(1, 2)]]
    )
    def test_invalid_rewriter_output(self, output: Any) -> None:
        base = FakeBaseRetriever()

        with pytest.raises(ValidationError, match="nonzero|non-empty|sequence"):
            MultiQueryRetriever(
                base, FakeRewriter(output)
            ).retrieve("query")

        assert base.calls == []

    def test_invalid_base_results_are_rejected(self) -> None:
        retriever = MultiQueryRetriever(
            FakeBaseRetriever([object()]), FakeRewriter()
        )

        with pytest.raises(ValidationError, match="RetrievalResult"):
            retriever.retrieve("query")

    def test_base_errors_propagate(self) -> None:
        retriever = MultiQueryRetriever(
            FakeBaseRetriever(error=RuntimeError("base down")),
            FakeRewriter(),
        )

        with pytest.raises(RuntimeError, match="base down"):
            retriever.retrieve("query")

    def test_rewriter_errors_propagate(self) -> None:
        retriever = MultiQueryRetriever(
            FakeBaseRetriever(),
            FakeRewriter(error=RuntimeError("rewrite down")),
        )

        with pytest.raises(RuntimeError, match="rewrite down"):
            retriever.retrieve("query")


class SuffixRewriter:
    """Append a stable suffix to every query (deterministic benchmark helper)."""

    def rewrite(
        self, query: str, max_variants: int = DEFAULT_MAX_VARIANTS
    ) -> list[str]:
        return [query, f"{query} expanded"][:max_variants]


class ScriptedRetriever:
    """Return explicit ranked results for scripted query variants."""

    def __init__(self, rankings: dict[str, list[tuple[str, float]]]) -> None:
        self.rankings = rankings
        self.calls: list[str] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        score_threshold: float | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        self.calls.append(query)
        return [
            make_result(chunk_id, score)
            for chunk_id, score in self.rankings.get(query, [])[:top_k]
        ]


class TestStageBBenchmark:
    """Deterministic A/B check over the Stage B labelled query set.

    The scripted retriever gives the original query a distractor-first ranking
    and the expanded variant a relevant-first ranking. This verifies the
    multi-query fusion and evaluation path without a model or a live corpus;
    real query-rewrite quality is measured in step 10.5.
    """

    def test_multi_query_improves_stage_b_mrr(self) -> None:
        cases = load_cases(FIXTURE)
        rankings: dict[str, list[tuple[str, float]]] = {}
        for case in cases:
            scores = (0.9, 0.5, 0.4)
            rankings[case.query] = [
                (chunk_id, scores[index])
                for index, chunk_id in enumerate(case.candidates)
            ]
            expanded = f"{case.query} expanded"
            if case.query == "what is chunking?":
                rankings[expanded] = [("chunk:0", 0.95), ("other:0", 0.3)]
            else:
                rankings[expanded] = list(rankings[case.query])

        base = ScriptedRetriever(rankings)
        rewritten = MultiQueryRetriever(
            base,
            SuffixRewriter(),
            max_variants=2,
            candidate_multiplier=2,
            default_top_k=3,
        )

        baseline_report = evaluate(base, cases, k=3)
        rewritten_report = evaluate(rewritten, cases, k=3)

        assert baseline_report.mrr == pytest.approx(0.8333333333333334)
        assert rewritten_report.mrr == pytest.approx(1.0)
        assert rewritten_report.mrr > baseline_report.mrr

    def test_fixture_retriever_still_works_with_new_evaluation(self) -> None:
        cases = load_cases(FIXTURE)

        report = evaluate(FixtureRetriever.from_cases(cases), cases, k=3)

        assert report.mrr == pytest.approx(0.8333333333333334)


class TestPackageExports:
    def test_reexports(self) -> None:
        assert (
            retrieval_package.CachedQueryRewriter
            is CachedQueryRewriter
        )
        assert (
            retrieval_package.MultiQueryRetriever
            is MultiQueryRetriever
        )
        assert retrieval_package.QueryCacheInfo is QueryCacheInfo
        assert (
            retrieval_package.QueryRewriteCache
            is QueryRewriteCache
        )
        assert retrieval_package.QueryRewriter is QueryRewriter
        assert (
            retrieval_package.RuleBasedQueryRewriter
            is RuleBasedQueryRewriter
        )
        for name in (
            "CachedQueryRewriter",
            "MultiQueryRetriever",
            "QueryCacheInfo",
            "QueryRewriteCache",
            "QueryRewriter",
            "RuleBasedQueryRewriter",
        ):
            assert name in retrieval_package.__all__
