"""Unit tests for cross-encoder reranking (step 10.2)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import src.airag.retrieval as retrieval_package
import src.airag.retrieval.reranking as reranking_module
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval import (
    CrossEncoderReranker,
    FixtureRetriever,
    Reranker,
    RerankingRetriever,
    RetrievalResult,
    Retriever,
    evaluate,
    load_cases,
)
from src.airag.retrieval.reranking import (
    DEFAULT_RERANKER_BATCH_SIZE,
    DEFAULT_RERANKER_CANDIDATE_MULTIPLIER,
    DEFAULT_RERANKER_MODEL,
    _load_cross_encoder,
)

FIXTURE = Path("tests/fixtures/queries.jsonl")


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


class FakeScorer:
    def __init__(
        self,
        scores: Any = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.scores = scores if scores is not None else []
        self.error = error
        self.calls: list[list[tuple[str, str]]] = []

    def __call__(
        self, pairs: list[tuple[str, str]]
    ) -> Any:
        self.calls.append(list(pairs))
        if self.error is not None:
            raise self.error
        return self.scores


class FakeBaseRetriever:
    def __init__(
        self,
        results: list[RetrievalResult] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.results = results or []
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        score_threshold: float | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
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
        return self.results[:top_k]


class FakeReranker:
    def __init__(
        self,
        results: list[RetrievalResult] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.results = results
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        self.calls.append(
            {
                "query": query,
                "ids": [result.chunk_id for result in results],
                "top_k": top_k,
            }
        )
        if self.error is not None:
            raise self.error
        source = self.results if self.results is not None else results
        return list(source)[:top_k]


class TestConstruction:
    def test_defaults_and_protocol(self) -> None:
        reranker = CrossEncoderReranker()

        assert isinstance(reranker, Reranker)
        assert reranker.model_name == DEFAULT_RERANKER_MODEL
        assert reranker.batch_size == DEFAULT_RERANKER_BATCH_SIZE
        assert reranker._scorer is None

    def test_injected_scorer_is_used(self) -> None:
        scorer = FakeScorer([0.4])

        reranker = CrossEncoderReranker("custom", scorer=scorer, batch_size=8)

        assert reranker.model_name == "custom"
        assert reranker.batch_size == 8
        assert reranker.score("query", ["text"]) == [0.4]
        assert scorer.calls == [[("query", "text")]]

    @pytest.mark.parametrize("model_name", ["", "   ", 1, None])
    def test_invalid_model_name(self, model_name: Any) -> None:
        with pytest.raises(ValidationError, match="non-empty string"):
            CrossEncoderReranker(model_name)

    def test_scorer_must_be_callable(self) -> None:
        with pytest.raises(ValidationError, match="scorer must be callable"):
            CrossEncoderReranker(scorer="nope")  # type: ignore[arg-type]

    @pytest.mark.parametrize("batch_size", [0, -1, True, 1.5, None])
    def test_invalid_batch_size(self, batch_size: Any) -> None:
        with pytest.raises(ValidationError, match="batch_size"):
            CrossEncoderReranker(batch_size=batch_size)


class TestScore:
    def test_scores_each_pair(self) -> None:
        scorer = FakeScorer([0.1, 0.9])
        reranker = CrossEncoderReranker(scorer=scorer)

        assert reranker.score("query", ["a", "b"]) == [0.1, 0.9]
        assert scorer.calls == [[("query", "a"), ("query", "b")]]

    def test_empty_texts_skip_the_loader(self) -> None:
        scorer = FakeScorer([0.5])
        reranker = CrossEncoderReranker(scorer=scorer)

        assert reranker.score("query", []) == []
        assert scorer.calls == []

    @pytest.mark.parametrize("query", ["", "   ", 123, None])
    def test_invalid_query(self, query: Any) -> None:
        scorer = FakeScorer([0.5])

        with pytest.raises(ValidationError, match="non-empty string"):
            CrossEncoderReranker(scorer=scorer).score(query, ["text"])

        assert scorer.calls == []

    @pytest.mark.parametrize(
        "texts",
        ["text", 123, None, ["ok", ""], ["ok", 1]],
    )
    def test_invalid_texts(self, texts: Any) -> None:
        with pytest.raises(ValidationError, match="texts must be"):
            CrossEncoderReranker(scorer=FakeScorer()).score("query", texts)

    @pytest.mark.parametrize(
        "raw",
        ["scores", 0.5, None, [0.5], [0.5, "high"], [0.5, True], [0.5, float("nan")]],
    )
    def test_invalid_scorer_output(self, raw: Any) -> None:
        with pytest.raises(ValidationError, match="scorer"):
            CrossEncoderReranker(scorer=FakeScorer(raw)).score(
                "query", ["a", "b"]
            )

    def test_scorer_errors_are_wrapped(self) -> None:
        scorer = FakeScorer(error=RuntimeError("model down"))

        with pytest.raises(ValidationError, match="Cross-encoder scoring failed"):
            CrossEncoderReranker(scorer=scorer).score("query", ["a"])

    def test_validation_errors_are_preserved(self) -> None:
        scorer = FakeScorer(error=ValidationError("already typed"))

        with pytest.raises(ValidationError, match="already typed"):
            CrossEncoderReranker(scorer=scorer).score("query", ["a"])

    def test_loader_is_called_once_and_cached(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[tuple[str, int]] = []

        def loader(model_name: str, batch_size: int) -> Any:
            calls.append((model_name, batch_size))
            return lambda pairs: [0.5 for _ in pairs]

        monkeypatch.setattr(reranking_module, "_load_cross_encoder", loader)
        reranker = CrossEncoderReranker("cached-model", batch_size=4)

        assert reranker.score("q1", ["a"]) == [0.5]
        assert reranker.score("q2", ["b"]) == [0.5]
        assert calls == [("cached-model", 4)]


class TestDefaultLoader:
    def test_import_error_is_wrapped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)

        with pytest.raises(
            ValidationError, match="sentence-transformers is required"
        ):
            CrossEncoderReranker().score("query", ["text"])

    def test_torch_import_error_is_wrapped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_st = types.ModuleType("sentence_transformers")
        fake_st.CrossEncoder = object  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
        monkeypatch.setitem(sys.modules, "torch", None)

        with pytest.raises(ValidationError, match="torch is required"):
            CrossEncoderReranker().score("query", ["text"])

    def test_model_load_error_is_wrapped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_st = types.ModuleType("sentence_transformers")

        def boom(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("no weights")

        fake_st.CrossEncoder = boom  # type: ignore[attr-defined]
        fake_torch = types.ModuleType("torch")
        fake_torch.nn = SimpleNamespace(Sigmoid=lambda: object())  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

        with pytest.raises(
            ValidationError, match="Could not load reranker model"
        ):
            CrossEncoderReranker("missing-model").score("query", ["text"])

    def test_default_loader_uses_sigmoid_and_batch_size(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created: dict[str, Any] = {}
        sigmoid = object()

        class FakeCrossEncoder:
            def __init__(
                self, model_name: str, *, activation_fn: Any = None
            ) -> None:
                created["model_name"] = model_name
                created["activation"] = activation_fn

            def predict(
                self, pairs: list[tuple[str, str]], batch_size: int = 32
            ) -> list[float]:
                created["pairs"] = pairs
                created["batch_size"] = batch_size
                return [0.2 for _ in pairs]

        fake_st = types.ModuleType("sentence_transformers")
        fake_st.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
        fake_torch = types.ModuleType("torch")
        fake_torch.nn = SimpleNamespace(Sigmoid=lambda: sigmoid)  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

        scorer = _load_cross_encoder("fake-ce", 7)

        assert scorer([("q", "a"), ("q", "b")]) == [0.2, 0.2]
        assert created == {
            "model_name": "fake-ce",
            "activation": sigmoid,
            "pairs": [("q", "a"), ("q", "b")],
            "batch_size": 7,
        }


class TestRerank:
    def test_reorders_by_descending_score(self) -> None:
        scorer = FakeScorer([0.1, 0.9, 0.5])
        results = [
            make_result("a"),
            make_result("b"),
            make_result("c"),
        ]

        reranked = CrossEncoderReranker(scorer=scorer).rerank(
            "query", results, top_k=3
        )

        assert [result.chunk_id for result in reranked] == ["b", "c", "a"]
        assert [result.score for result in reranked] == pytest.approx(
            [0.9, 0.5, 0.1]
        )

    def test_top_k_limits_results(self) -> None:
        scorer = FakeScorer([0.3, 0.9, 0.5])

        reranked = CrossEncoderReranker(scorer=scorer).rerank(
            "query", [make_result("a"), make_result("b"), make_result("c")],
            top_k=2,
        )

        assert [result.chunk_id for result in reranked] == ["b", "c"]

    def test_ties_preserve_candidate_order(self) -> None:
        scorer = FakeScorer([0.5, 0.5, 0.5])

        reranked = CrossEncoderReranker(scorer=scorer).rerank(
            "query", [make_result("a"), make_result("b"), make_result("c")],
            top_k=3,
        )

        assert [result.chunk_id for result in reranked] == ["a", "b", "c"]

    def test_scores_and_metadata_are_recorded(self) -> None:
        scorer = FakeScorer([0.8])
        source = make_result(
            "a",
            score=0.42,
            metadata={"source": "guide.md", "tags": ["x"]},
        )

        result = CrossEncoderReranker(scorer=scorer).rerank(
            "query", [source], top_k=1
        )[0]

        assert result.score == pytest.approx(0.8)
        assert result.metadata["retrieval_score"] == pytest.approx(0.42)
        assert result.source == "guide.md"
        result.metadata["tags"].append("y")
        assert source.metadata["tags"] == ["x"]

    def test_empty_results_skip_the_scorer(self) -> None:
        scorer = FakeScorer([0.5])

        assert (
            CrossEncoderReranker(scorer=scorer).rerank("query", [], top_k=3)
            == []
        )
        assert scorer.calls == []

    @pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "3"])
    def test_invalid_top_k(self, top_k: Any) -> None:
        scorer = FakeScorer([0.5])

        with pytest.raises(ValidationError, match="positive integer"):
            CrossEncoderReranker(scorer=scorer).rerank(
                "query", [make_result("a")], top_k=top_k
            )

        assert scorer.calls == []

    @pytest.mark.parametrize(
        "results",
        [
            "results",
            123,
            None,
            ["not a result"],
        ],
    )
    def test_invalid_results(self, results: Any) -> None:
        with pytest.raises(ValidationError, match="results"):
            CrossEncoderReranker(scorer=FakeScorer()).rerank(
                "query", results, top_k=1
            )


class TestRerankingRetrieverConstruction:
    def test_defaults_and_protocol(self) -> None:
        base = FakeBaseRetriever()
        reranker = FakeReranker()

        retriever = RerankingRetriever(base, reranker)

        assert isinstance(retriever, Retriever)
        assert retriever.base_retriever is base
        assert retriever.reranker is reranker
        assert (
            retriever.candidate_multiplier
            == DEFAULT_RERANKER_CANDIDATE_MULTIPLIER
        )
        assert retriever.default_top_k == 5
        assert retriever.default_score_threshold is None

    def test_base_retriever_is_required(self) -> None:
        with pytest.raises(ValidationError, match="base_retriever"):
            RerankingRetriever(object(), FakeReranker())

    def test_reranker_is_required(self) -> None:
        with pytest.raises(ValidationError, match="reranker"):
            RerankingRetriever(FakeBaseRetriever(), object())

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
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
            RerankingRetriever(
                FakeBaseRetriever(), FakeReranker(), **kwargs
            )


class TestRerankingRetriever:
    def test_fetches_a_deeper_candidate_pool_and_reranks(self) -> None:
        base = FakeBaseRetriever(
            [make_result(f"id-{index}", score=1.0) for index in range(10)]
        )
        reranker = FakeReranker()
        retriever = RerankingRetriever(
            base, reranker, candidate_multiplier=2
        )

        results = retriever.retrieve("query", top_k=2)

        assert [result.chunk_id for result in results] == ["id-0", "id-1"]
        assert base.calls == [
            {
                "query": "query",
                "top_k": 4,
                "score_threshold": None,
                "where": None,
            }
        ]
        assert reranker.calls == [
            {
                "query": "query",
                "ids": ["id-0", "id-1", "id-2", "id-3"],
                "top_k": 2,
            }
        ]

    def test_reranker_output_is_truncated_to_top_k(self) -> None:
        class OverReturningReranker(FakeReranker):
            def rerank(
                self,
                query: str,
                results: list[RetrievalResult],
                top_k: int = 5,
            ) -> list[RetrievalResult]:
                self.calls.append(
                    {"query": query, "top_k": top_k}
                )
                return list(results)

        base = FakeBaseRetriever(
            [make_result(f"id-{index}") for index in range(6)]
        )
        retriever = RerankingRetriever(
            base, OverReturningReranker(), candidate_multiplier=2
        )

        results = retriever.retrieve("query", top_k=2)

        assert [result.chunk_id for result in results] == ["id-0", "id-1"]

    def test_default_top_k_is_used(self) -> None:
        base = FakeBaseRetriever(
            [make_result(f"id-{index}") for index in range(10)]
        )
        reranker = FakeReranker()
        retriever = RerankingRetriever(
            base, reranker, candidate_multiplier=3, default_top_k=2
        )

        retriever.retrieve("query")

        assert base.calls[0]["top_k"] == 6
        assert reranker.calls[0]["top_k"] == 2

    def test_real_reranker_orders_by_cross_encoder_score(self) -> None:
        base = FakeBaseRetriever(
            [
                make_result("low", score=0.9, text="low"),
                make_result("high", score=0.1, text="high"),
            ]
        )
        reranker = CrossEncoderReranker(scorer=FakeScorer([0.2, 0.8]))
        retriever = RerankingRetriever(base, reranker)

        results = retriever.retrieve("query", top_k=2)

        assert [result.chunk_id for result in results] == ["high", "low"]
        assert results[0].metadata["retrieval_score"] == pytest.approx(0.1)

    def test_where_is_forwarded(self) -> None:
        base = FakeBaseRetriever([make_result("a")])
        retriever = RerankingRetriever(base, FakeReranker())

        retriever.retrieve("query", where={"source": "a.md"})
        retriever.retrieve("query", where={})

        assert base.calls[0]["where"] == {"source": "a.md"}
        assert base.calls[1]["where"] is None

    def test_threshold_applies_to_rerank_scores(self) -> None:
        base = FakeBaseRetriever(
            [make_result("a"), make_result("b"), make_result("c")]
        )
        reranker = CrossEncoderReranker(scorer=FakeScorer([0.9, 0.4, 0.2]))
        retriever = RerankingRetriever(base, reranker)

        results = retriever.retrieve("query", top_k=3, score_threshold=0.5)

        assert [result.chunk_id for result in results] == ["a"]

    def test_default_threshold_is_applied(self) -> None:
        base = FakeBaseRetriever([make_result("a"), make_result("b")])
        reranker = CrossEncoderReranker(scorer=FakeScorer([0.8, 0.3]))
        retriever = RerankingRetriever(
            base, reranker, default_score_threshold=0.5
        )

        assert [
            result.chunk_id for result in retriever.retrieve("query")
        ] == ["a"]

    def test_empty_candidates_skip_the_reranker(self) -> None:
        reranker = FakeReranker()
        retriever = RerankingRetriever(FakeBaseRetriever(), reranker)

        assert retriever.retrieve("query") == []
        assert reranker.calls == []

    def test_invalid_query_does_not_call_the_base(self) -> None:
        base = FakeBaseRetriever()
        retriever = RerankingRetriever(base, FakeReranker())

        with pytest.raises(ValidationError, match="non-empty string"):
            retriever.retrieve("")

        assert base.calls == []

    @pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "3"])
    def test_invalid_top_k(self, top_k: Any) -> None:
        base = FakeBaseRetriever()
        retriever = RerankingRetriever(base, FakeReranker())

        with pytest.raises(ValidationError, match="positive integer"):
            retriever.retrieve("query", top_k=top_k)

        assert base.calls == []

    @pytest.mark.parametrize("threshold", ["high", True, float("nan")])
    def test_invalid_threshold(self, threshold: Any) -> None:
        with pytest.raises(ValidationError):
            RerankingRetriever(
                FakeBaseRetriever(), FakeReranker()
            ).retrieve("query", score_threshold=threshold)

    def test_base_errors_propagate(self) -> None:
        base = FakeBaseRetriever(error=RuntimeError("base down"))
        retriever = RerankingRetriever(base, FakeReranker())

        with pytest.raises(RuntimeError, match="base down"):
            retriever.retrieve("query")

    def test_reranker_errors_propagate(self) -> None:
        reranker = FakeReranker(error=RuntimeError("rerank down"))
        retriever = RerankingRetriever(
            FakeBaseRetriever([make_result("a")]), reranker
        )

        with pytest.raises(RuntimeError, match="rerank down"):
            retriever.retrieve("query")

    def test_invalid_base_results_are_rejected(self) -> None:
        class BadBase(FakeBaseRetriever):
            def retrieve(
                self,
                query: str,
                top_k: int = 5,
                *,
                score_threshold: float | None = None,
                where: dict[str, Any] | None = None,
            ) -> list[Any]:
                return [object()]

        with pytest.raises(ValidationError, match="RetrievalResult"):
            RerankingRetriever(BadBase(), FakeReranker()).retrieve("query")

    def test_invalid_reranker_results_are_rejected(self) -> None:
        reranker = FakeReranker(results=[object()])  # type: ignore[list-item]

        with pytest.raises(ValidationError, match="RetrievalResult"):
            RerankingRetriever(
                FakeBaseRetriever([make_result("a")]), reranker
            ).retrieve("query")


class TestStageBBenchmark:
    """Deterministic A/B check over the Stage B labelled query set.

    The base retriever replays fixture-recorded rankings; a fake scorer marks
    only labelled-relevant candidates as relevant. This verifies reranking
    wiring and the evaluation path without downloading a model. Real
    cross-encoder quality on a corpus is measured in step 10.5.
    """

    def test_reranking_improves_stage_b_mrr(self) -> None:
        cases = load_cases(FIXTURE)
        relevant = {
            case.query: set(case.relevant_ids) for case in cases
        }
        texts = {
            f"Fixture chunk {chunk_id}": chunk_id
            for case in cases
            for chunk_id in case.candidates
        }

        def scorer(pairs: list[tuple[str, str]]) -> list[float]:
            query = pairs[0][0] if pairs else ""
            return [
                1.0 if texts[text] in relevant.get(query, set()) else 0.0
                for _, text in pairs
            ]

        base = FixtureRetriever.from_cases(cases)
        reranked = RerankingRetriever(
            base,
            CrossEncoderReranker(scorer=scorer),
            candidate_multiplier=3,
            default_top_k=3,
        )

        baseline_report = evaluate(base, cases, k=3)
        reranked_report = evaluate(reranked, cases, k=3)

        assert baseline_report.mrr == pytest.approx(0.8333333333333334)
        assert reranked_report.mrr == pytest.approx(1.0)
        assert reranked_report.mrr > baseline_report.mrr


class TestPackageExports:
    def test_reexports(self) -> None:
        assert retrieval_package.CrossEncoderReranker is CrossEncoderReranker
        assert retrieval_package.RerankingRetriever is RerankingRetriever
        assert retrieval_package.Reranker is Reranker
        assert "CrossEncoderReranker" in retrieval_package.__all__
        assert "RerankingRetriever" in retrieval_package.__all__
        assert "Reranker" in retrieval_package.__all__
