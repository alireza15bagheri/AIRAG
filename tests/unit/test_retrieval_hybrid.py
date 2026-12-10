"""Unit tests for weighted dense + BM25 hybrid retrieval (step 10.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import src.airag.retrieval as retrieval_package
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval import (
    BM25Retriever,
    HybridRetriever,
    RetrievalResult,
    Retriever,
    evaluate,
    load_cases,
)
from src.airag.retrieval.hybrid import (
    DEFAULT_CANDIDATE_MULTIPLIER,
    DEFAULT_DENSE_WEIGHT,
    DEFAULT_SPARSE_WEIGHT,
)

FIXTURE = Path("tests/fixtures/queries.jsonl")


def make_result(
    chunk_id: str,
    score: float,
    *,
    text: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> RetrievalResult:
    meta = metadata or {"source": "guide.md"}
    return RetrievalResult(
        chunk_id=chunk_id,
        text=text or f"Text for {chunk_id}",
        score=score,
        source=str(meta.get("source", "")),
        page=meta.get("page"),
        metadata=meta,
    )


class FakeRetriever:
    def __init__(
        self,
        results: list[RetrievalResult] | None = None,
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


def fusion_fixture() -> tuple[FakeRetriever, FakeRetriever]:
    dense = FakeRetriever(
        [
            make_result("a", 0.9, text="dense a"),
            make_result("b", 0.8, text="dense b"),
            make_result("x", 0.1, text="dense x"),
        ]
    )
    sparse = FakeRetriever(
        [
            make_result("b", 10.0, text="sparse b"),
            make_result("c", 5.0, text="sparse c"),
        ]
    )
    return dense, sparse


class TestConstruction:
    def test_defaults_and_protocol(self) -> None:
        dense, sparse = fusion_fixture()

        retriever = HybridRetriever(dense, sparse)

        assert isinstance(retriever, Retriever)
        assert retriever.dense_weight == DEFAULT_DENSE_WEIGHT
        assert retriever.sparse_weight == DEFAULT_SPARSE_WEIGHT
        assert retriever.dense_share == pytest.approx(0.7)
        assert retriever.sparse_share == pytest.approx(0.3)
        assert retriever.candidate_multiplier == DEFAULT_CANDIDATE_MULTIPLIER
        assert retriever.default_top_k == 5
        assert retriever.default_score_threshold is None

    def test_weights_are_normalized(self) -> None:
        dense, sparse = fusion_fixture()

        retriever = HybridRetriever(
            dense,
            sparse,
            dense_weight=2,
            sparse_weight=1,
        )

        assert retriever.dense_share == pytest.approx(2 / 3)
        assert retriever.sparse_share == pytest.approx(1 / 3)

    @pytest.mark.parametrize("name", ["dense_retriever", "sparse_retriever"])
    def test_retrievers_are_required(self, name: str) -> None:
        dense, sparse = fusion_fixture()
        kwargs = {"dense_retriever": dense, "sparse_retriever": sparse}
        kwargs[name] = None

        with pytest.raises(ValidationError, match=f"{name} must expose"):
            HybridRetriever(**kwargs)  # type: ignore[arg-type]

    def test_retriever_without_retrieve_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="retrieve"):
            HybridRetriever(object(), object())  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"dense_weight": -1}, "dense_weight"),
            ({"dense_weight": float("nan")}, "dense_weight"),
            ({"dense_weight": True}, "dense_weight"),
            ({"sparse_weight": -0.1}, "sparse_weight"),
            ({"sparse_weight": float("inf")}, "sparse_weight"),
            ({"dense_weight": 0, "sparse_weight": 0}, "must not both be zero"),
            ({"candidate_multiplier": 0}, "candidate_multiplier"),
            ({"candidate_multiplier": True}, "candidate_multiplier"),
            ({"candidate_multiplier": 1.5}, "candidate_multiplier"),
            ({"default_top_k": 0}, "top_k"),
            ({"default_score_threshold": float("nan")}, "finite"),
        ],
    )
    def test_invalid_options(self, kwargs: dict[str, Any], message: str) -> None:
        dense, sparse = fusion_fixture()

        with pytest.raises(ValidationError, match=message):
            HybridRetriever(dense, sparse, **kwargs)


class TestFusion:
    def test_combines_and_ranks_both_sources(self) -> None:
        dense, sparse = fusion_fixture()
        retriever = HybridRetriever(dense, sparse)

        results = retriever.retrieve("query", top_k=4)

        assert [result.chunk_id for result in results] == ["b", "a", "c", "x"]
        scores = {result.chunk_id: result.score for result in results}
        assert scores["a"] == pytest.approx(0.7)
        assert scores["b"] == pytest.approx(0.7 * (0.8 / 0.9) + 0.3)
        assert scores["c"] == pytest.approx(0.3 * 0.5)
        assert scores["x"] == pytest.approx(0.7 * (0.1 / 0.9))

    def test_sparse_only_and_dense_only_results_are_included(self) -> None:
        dense, sparse = fusion_fixture()
        retriever = HybridRetriever(dense, sparse)

        results = retriever.retrieve("query", top_k=10)
        ids = [result.chunk_id for result in results]

        assert "x" in ids
        assert "c" in ids

    def test_duplicate_results_prefer_dense_metadata(self) -> None:
        dense = FakeRetriever(
            [make_result("b", 1.0, text="dense text", metadata={"source": "dense.md"})]
        )
        sparse = FakeRetriever(
            [make_result("b", 5.0, text="sparse text", metadata={"source": "sparse.md"})]
        )

        results = HybridRetriever(dense, sparse).retrieve("query")

        assert results[0].text == "dense text"
        assert results[0].source == "dense.md"

    def test_result_metadata_is_isolated(self) -> None:
        dense = FakeRetriever(
            [make_result("a", 1.0, metadata={"source": "guide.md", "tags": ["x"]})]
        )
        retriever = HybridRetriever(dense, FakeRetriever())

        result = retriever.retrieve("query")[0]
        result.metadata["tags"].append("y")

        assert dense.results[0].metadata["tags"] == ["x"]

    def test_single_result_normalizes_to_one(self) -> None:
        dense = FakeRetriever([make_result("a", 0.2)])
        sparse = FakeRetriever()

        results = HybridRetriever(dense, sparse).retrieve("query")

        assert results[0].score == pytest.approx(0.7)

    def test_equal_scores_normalize_to_one(self) -> None:
        dense = FakeRetriever(
            [make_result("a", 0.5), make_result("b", 0.5)]
        )
        sparse = FakeRetriever()

        results = HybridRetriever(dense, sparse).retrieve("query")

        assert [result.score for result in results] == pytest.approx([0.7, 0.7])

    def test_non_positive_scores_contribute_zero(self) -> None:
        dense = FakeRetriever(
            [make_result("a", 0.0), make_result("b", -0.5)]
        )
        sparse = FakeRetriever([make_result("c", 1.0)])

        results = HybridRetriever(dense, sparse).retrieve("query", top_k=3)

        assert [result.chunk_id for result in results] == ["c", "a", "b"]
        assert results[0].score == pytest.approx(0.3)
        assert results[1].score == pytest.approx(0.0)
        assert results[2].score == pytest.approx(0.0)

    def test_empty_sources_return_empty(self) -> None:
        retriever = HybridRetriever(FakeRetriever(), FakeRetriever())

        assert retriever.retrieve("query") == []

    def test_top_k_limits_fused_results(self) -> None:
        dense, sparse = fusion_fixture()
        retriever = HybridRetriever(dense, sparse)

        assert len(retriever.retrieve("query", top_k=2)) == 2

    def test_fused_threshold_filters_results(self) -> None:
        dense, sparse = fusion_fixture()
        retriever = HybridRetriever(dense, sparse)

        results = retriever.retrieve("query", top_k=4, score_threshold=0.7)

        assert [result.chunk_id for result in results] == ["b", "a"]

    def test_default_threshold_is_applied(self) -> None:
        dense, sparse = fusion_fixture()
        retriever = HybridRetriever(dense, sparse, default_score_threshold=0.8)

        assert [result.chunk_id for result in retriever.retrieve("query")] == ["b"]

    def test_component_retrievers_receive_the_deeper_candidate_pool(self) -> None:
        dense, sparse = fusion_fixture()
        retriever = HybridRetriever(
            dense, sparse, candidate_multiplier=2, default_top_k=3
        )

        retriever.retrieve("query", where={"source": "guide.md"})

        assert dense.calls == [
            {
                "query": "query",
                "top_k": 6,
                "score_threshold": None,
                "where": {"source": "guide.md"},
            }
        ]
        assert sparse.calls == dense.calls

    def test_empty_where_is_passed_as_none(self) -> None:
        dense, sparse = fusion_fixture()
        retriever = HybridRetriever(dense, sparse)

        retriever.retrieve("query", where={})

        assert dense.calls[0]["where"] is None

    def test_invalid_component_results_are_rejected(self) -> None:
        class BadRetriever:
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
            HybridRetriever(BadRetriever(), FakeRetriever()).retrieve("query")


class TestValidation:
    @pytest.mark.parametrize("query", ["", "   ", 123, None])
    def test_invalid_query(self, query: Any) -> None:
        dense, sparse = fusion_fixture()
        retriever = HybridRetriever(dense, sparse)

        with pytest.raises(ValidationError, match="non-empty string"):
            retriever.retrieve(query)

        assert dense.calls == []
        assert sparse.calls == []

    @pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "3"])
    def test_invalid_top_k(self, top_k: Any) -> None:
        dense, sparse = fusion_fixture()
        retriever = HybridRetriever(dense, sparse)

        with pytest.raises(ValidationError, match="positive integer"):
            retriever.retrieve("query", top_k=top_k)

        assert dense.calls == []

    @pytest.mark.parametrize("threshold", ["high", True, float("nan")])
    def test_invalid_threshold(self, threshold: Any) -> None:
        with pytest.raises(ValidationError):
            HybridRetriever(*fusion_fixture()).retrieve(
                "query", score_threshold=threshold
            )

    def test_component_errors_propagate(self) -> None:
        dense = FakeRetriever(error=RuntimeError("dense down"))
        retriever = HybridRetriever(dense, FakeRetriever())

        with pytest.raises(RuntimeError, match="dense down"):
            retriever.retrieve("query")


class TestStageBBenchmark:
    """Deterministic A/B check over the Stage B labelled query set.

    The dense side replays the fixture's recorded candidate rankings; BM25 runs
    over a small in-memory corpus with matching chunk IDs. This verifies the
    fusion wiring and produces a reproducible comparison without a model or
    ChromaDB. Real corpus quality is measured in step 10.5.
    """

    corpus = {
        "setup:0": "RAG setup installs dependencies and configures the pipeline.",
        "intro:0": "Introduction to retrieval augmented generation.",
        "setup:1": "RAG setup also configures embeddings and vector storage.",
        "other:0": "Deployment notes that are unrelated to this question.",
        "chunk:0": "Chunking splits documents into smaller passages.",
        "other:1": "Miscellaneous operational notes.",
        "embed:0": "The embedding model used is all-MiniLM-L6-v2.",
    }

    def _corpus_results(self) -> list[RetrievalResult]:
        return [
            make_result(
                chunk_id,
                score=0.0,
                text=text,
                metadata={"source": "stage-b.md", "page": 1},
            )
            for chunk_id, text in self.corpus.items()
        ]

    def test_hybrid_improves_stage_b_mrr(self) -> None:
        cases = load_cases(FIXTURE)
        rankings = {case.query: list(case.candidates) for case in cases}
        texts = dict(self.corpus)

        class FixtureDense(Retriever):
            def retrieve(
                self,
                query: str,
                top_k: int = 5,
                *,
                score_threshold: float | None = None,
                where: dict[str, Any] | None = None,
            ) -> list[RetrievalResult]:
                ids = rankings.get(query, [])[:top_k]
                return [
                    RetrievalResult(
                        chunk_id=chunk_id,
                        text=texts[chunk_id],
                        score=1.0 - index * 0.1,
                    )
                    for index, chunk_id in enumerate(ids)
                ]

        corpus = self._corpus_results()
        dense = FixtureDense()
        hybrid = HybridRetriever(
            dense,
            BM25Retriever(corpus),
            candidate_multiplier=3,
            default_top_k=3,
        )

        dense_report = evaluate(dense, cases, k=3)
        hybrid_report = evaluate(hybrid, cases, k=3)

        assert dense_report.mrr == pytest.approx(0.8333333333333334)
        assert hybrid_report.mrr == pytest.approx(1.0)
        assert hybrid_report.mean_recall_at_k == pytest.approx(1.0)
        assert hybrid_report.mrr > dense_report.mrr


class TestPackageExports:
    def test_reexports(self) -> None:
        assert retrieval_package.HybridRetriever is HybridRetriever
        assert "HybridRetriever" in retrieval_package.__all__
