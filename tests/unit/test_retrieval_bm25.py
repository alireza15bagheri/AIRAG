"""Unit tests for BM25 sparse retrieval (step 10.1)."""

from __future__ import annotations

import builtins
from typing import Any

import pytest

import src.airag.retrieval as retrieval_package
from src.airag.ingestion.exceptions import ValidationError, VectorStoreError
from src.airag.retrieval import (
    BM25Retriever,
    ChromaBM25Retriever,
    RetrievalResult,
    Retriever,
)
from src.airag.retrieval.bm25 import default_tokenize


def make_result(
    chunk_id: str,
    text: str,
    *,
    metadata: dict[str, Any] | None = None,
    score: float = 0.0,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        text=text,
        score=score,
        source=str((metadata or {}).get("source", "")),
        page=(metadata or {}).get("page"),
        metadata=metadata or {},
    )


def sample_corpus() -> list[RetrievalResult]:
    return [
        make_result(
            "setup:0",
            "RAG setup installs dependencies and configures the pipeline.",
            metadata={"source": "guide.md", "page": 1},
        ),
        make_result(
            "chunk:0",
            "Chunking splits long documents into smaller passages.",
            metadata={"source": "guide.md", "page": 2},
        ),
        make_result(
            "embed:0",
            "The embedding model converts text into vectors.",
            metadata={"source": "manual.pdf", "page": 5},
        ),
        make_result(
            "setup:1",
            "RAG setup also configures the retrieval and generation stages.",
            metadata={"source": "manual.pdf", "page": 6},
        ),
        make_result(
            "extra:0",
            "Unrelated deployment notes for the local service.",
            metadata={"source": "other.md", "page": 1},
        ),
        make_result(
            "extra:1",
            "Licensing and acknowledgements for third-party tools.",
            metadata={"source": "other.md", "page": 2},
        ),
    ]


class FakeCollection:
    def __init__(self, response: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        self.response = response if response is not None else {
            "ids": [],
            "metadatas": [],
            "documents": [],
        }
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def get(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class TestTokenizer:
    def test_default_tokenizer_lowercases_words(self) -> None:
        assert default_tokenize("RAG, Setup! all-MiniLM_L6-v2") == [
            "rag",
            "setup",
            "all",
            "minilm_l6",
            "v2",
        ]

    def test_custom_tokenizer_is_used(self) -> None:
        calls: list[str] = []

        def tokenizer(text: str) -> list[str]:
            calls.append(text)
            return text.split()

        retriever = BM25Retriever(sample_corpus(), tokenizer=tokenizer)

        results = retriever.retrieve("RAG setup", top_k=2)

        assert len(calls) == len(sample_corpus()) + 1
        assert calls[-1] == "RAG setup"
        assert results

    @pytest.mark.parametrize(
        "tokenizer",
        [
            lambda text: text,
            lambda text: 1,
            lambda text: ["ok", 1],
        ],
    )
    def test_invalid_tokenizer_output_is_rejected(self, tokenizer: Any) -> None:
        with pytest.raises(ValidationError, match="sequence of strings"):
            BM25Retriever(sample_corpus(), tokenizer=tokenizer)

    def test_tokenizer_must_be_callable(self) -> None:
        with pytest.raises(ValidationError, match="tokenizer must be callable"):
            BM25Retriever(sample_corpus(), tokenizer="nope")  # type: ignore[arg-type]

    def test_query_without_tokens_returns_empty(self) -> None:
        retriever = BM25Retriever(sample_corpus())

        assert retriever.retrieve("!!!") == []


class TestCorpus:
    def test_len_and_protocol(self) -> None:
        retriever = BM25Retriever(sample_corpus())

        assert len(retriever) == 6
        assert isinstance(retriever, Retriever)

    def test_documents_must_not_be_a_string(self) -> None:
        with pytest.raises(ValidationError, match="sequence of RetrievalResult"):
            BM25Retriever("not a corpus")  # type: ignore[arg-type]

    def test_documents_must_contain_results(self) -> None:
        with pytest.raises(ValidationError, match="RetrievalResult"):
            BM25Retriever(["text"])  # type: ignore[list-item]

    def test_duplicate_ids_are_rejected(self) -> None:
        corpus = [
            make_result("dup", "alpha"),
            make_result("dup", "beta"),
        ]

        with pytest.raises(ValidationError, match="unique"):
            BM25Retriever(corpus)

    def test_empty_corpus_returns_no_results(self) -> None:
        assert BM25Retriever().retrieve("anything") == []

    def test_tokenless_corpus_returns_no_results(self) -> None:
        assert BM25Retriever([make_result("id", "!!!")]).retrieve("anything") == []

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"k1": -1}, "k1"),
            ({"k1": float("nan")}, "k1"),
            ({"b": -0.1}, "b"),
            ({"b": 1.1}, "b"),
            ({"b": float("inf")}, "b"),
            ({"epsilon": -1}, "epsilon"),
            ({"epsilon": True}, "epsilon"),
        ],
    )
    def test_invalid_parameters(self, kwargs: dict[str, Any], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            BM25Retriever(sample_corpus(), **kwargs)

    def test_rank_bm25_import_error_is_wrapped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_import = builtins.__import__

        def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "rank_bm25":
                raise ImportError("blocked")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(ValidationError, match="rank-bm25 is required"):
            BM25Retriever(sample_corpus())

    def test_index_build_error_is_wrapped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import rank_bm25

        def boom(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("index failed")

        monkeypatch.setattr(rank_bm25, "BM25Okapi", boom)
        with pytest.raises(ValidationError, match="Could not build BM25 index"):
            BM25Retriever(sample_corpus())


class TestRetrieve:
    def test_ranks_keyword_matches(self) -> None:
        retriever = BM25Retriever(sample_corpus())

        results = retriever.retrieve("embedding vectors", top_k=2)

        assert results
        assert results[0].chunk_id == "embed:0"
        assert results[0].text.startswith("The embedding model")
        assert results[0].score > 0

    def test_top_k_limits_results(self) -> None:
        retriever = BM25Retriever(sample_corpus())

        assert len(retriever.retrieve("setup", top_k=1)) == 1
        assert len(retriever.retrieve("setup", top_k=3)) <= 3

    def test_top_k_none_uses_five(self) -> None:
        corpus = [
            make_result(f"id-{index}", "needle document")
            for index in range(5)
        ] + [
            make_result(f"other-{index}", "other document")
            for index in range(6)
        ]
        retriever = BM25Retriever(corpus)

        assert len(retriever.retrieve("needle", top_k=None)) == 5

    def test_metadata_filter_is_applied(self) -> None:
        retriever = BM25Retriever(sample_corpus())

        results = retriever.retrieve("setup", where={"source": "manual.pdf"})

        assert [result.chunk_id for result in results] == ["setup:1"]

    def test_nested_metadata_filter_is_applied(self) -> None:
        retriever = BM25Retriever(sample_corpus())

        results = retriever.retrieve(
            "setup",
            where={"$and": [{"source": "guide.md"}, {"page": {"$gte": 1}}]},
        )

        assert [result.chunk_id for result in results] == ["setup:0"]

    def test_score_threshold_filters_results(self) -> None:
        retriever = BM25Retriever(sample_corpus())
        all_results = retriever.retrieve("setup", top_k=4)
        assert len(all_results) > 1

        filtered = retriever.retrieve(
            "setup", top_k=4, score_threshold=all_results[0].score
        )

        assert [result.chunk_id for result in filtered] == [all_results[0].chunk_id]

    def test_ties_preserve_corpus_order(self) -> None:
        retriever = BM25Retriever(
            [
                make_result("a", "alpha"),
                make_result("b", "beta"),
                make_result("c", "gamma"),
                make_result("d", "delta"),
            ]
        )

        assert [result.chunk_id for result in retriever.retrieve("alpha beta")] == [
            "a",
            "b",
        ]

    def test_result_metadata_is_isolated_from_the_corpus(self) -> None:
        corpus = [
            make_result("a", "alpha", metadata={"tags": ["x"]}),
            make_result("b", "beta"),
            make_result("c", "gamma"),
            make_result("d", "delta"),
        ]

        results = BM25Retriever(corpus).retrieve("alpha")
        results[0].metadata["tags"].append("y")

        assert corpus[0].metadata["tags"] == ["x"]

    def test_zero_score_documents_are_not_matches(self) -> None:
        retriever = BM25Retriever(
            [
                make_result("a", "alpha"),
                make_result("b", "beta"),
            ]
        )

        assert retriever.retrieve("missing") == []

    @pytest.mark.parametrize("query", ["", "   ", 123, None])
    def test_invalid_query(self, query: Any) -> None:
        with pytest.raises(ValidationError, match="non-empty string"):
            BM25Retriever(sample_corpus()).retrieve(query)

    @pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "3"])
    def test_invalid_top_k(self, top_k: Any) -> None:
        with pytest.raises(ValidationError, match="positive integer"):
            BM25Retriever(sample_corpus()).retrieve("query", top_k=top_k)

    @pytest.mark.parametrize("threshold", ["high", True, float("nan")])
    def test_invalid_threshold(self, threshold: Any) -> None:
        with pytest.raises(ValidationError):
            BM25Retriever(sample_corpus()).retrieve(
                "query", score_threshold=threshold
            )

    def test_invalid_where_is_rejected_even_with_empty_corpus(self) -> None:
        with pytest.raises(ValidationError, match="where must be a mapping"):
            BM25Retriever().retrieve("query", where=["source"])  # type: ignore[arg-type]


class TestChromaBM25Retriever:
    def sample_response(self) -> dict[str, Any]:
        return {
            "ids": ["setup:0", "chunk:0", "other:0"],
            "metadatas": [
                {"source": "guide.md", "page": 1, "chunk_index": 0},
                {"source": "guide.md", "page": 2, "chunk_index": 1},
                {"source": "guide.md", "page": 3, "chunk_index": 2},
            ],
            "documents": [
                "RAG setup installs dependencies.",
                "Chunking splits documents.",
                "Unrelated deployment notes.",
            ],
        }

    def test_loads_corpus_and_ranks(self) -> None:
        collection = FakeCollection(self.sample_response())
        retriever = ChromaBM25Retriever(lambda: collection)

        results = retriever.retrieve("setup", top_k=1, where={"source": "guide.md"})

        assert [result.chunk_id for result in results] == ["setup:0"]
        assert collection.calls == [
            {"where": {"source": "guide.md"}, "include": ["documents", "metadatas"]}
        ]

    def test_top_k_none_uses_five(self) -> None:
        collection = FakeCollection(self.sample_response())
        retriever = ChromaBM25Retriever(lambda: collection)

        results = retriever.retrieve("setup", top_k=None)

        assert [result.chunk_id for result in results] == ["setup:0"]

    def test_refreshes_the_corpus_on_every_call(self) -> None:
        collection = FakeCollection(self.sample_response())
        retriever = ChromaBM25Retriever(lambda: collection)

        retriever.retrieve("setup")
        retriever.retrieve("setup")

        assert len(collection.calls) == 2

    def test_empty_collection_returns_empty(self) -> None:
        retriever = ChromaBM25Retriever(lambda: FakeCollection())

        assert retriever.retrieve("setup") == []

    def test_missing_documents_are_skipped(self) -> None:
        response = {
            "ids": ["a", "b", "c", "d"],
            "metadatas": [{}, {}, {}, {}],
            "documents": ["alpha", None, "gamma", "delta"],
        }

        results = ChromaBM25Retriever(lambda: FakeCollection(response)).retrieve("alpha")

        assert [result.chunk_id for result in results] == ["a"]

    def test_missing_fields_and_metadata_defaults(self) -> None:
        response = {
            "ids": ["a", "b", "c"],
            "metadatas": [None, None, None],
            "documents": ["alpha", "beta", "gamma"],
        }

        results = ChromaBM25Retriever(lambda: FakeCollection(response)).retrieve("alpha")

        assert results[0].chunk_id == "a"
        assert results[0].metadata == {}
        assert results[0].source == ""

    def test_where_is_passed_to_chroma_and_threshold_applied(self) -> None:
        collection = FakeCollection(self.sample_response())
        retriever = ChromaBM25Retriever(lambda: collection)

        results = retriever.retrieve(
            "setup", top_k=1, where={"source": "guide.md"}, score_threshold=1e9
        )

        assert results == []
        assert collection.calls[0]["where"] == {"source": "guide.md"}

    def test_invalid_arguments_do_not_touch_the_collection(self) -> None:
        calls: list[bool] = []

        def getter() -> Any:
            calls.append(True)
            return FakeCollection()

        retriever = ChromaBM25Retriever(getter)

        with pytest.raises(ValidationError, match="non-empty string"):
            retriever.retrieve("")
        with pytest.raises(ValidationError, match="positive integer"):
            retriever.retrieve("query", top_k=0)
        with pytest.raises(ValidationError):
            retriever.retrieve("query", score_threshold=float("nan"))
        with pytest.raises(ValidationError):
            retriever.retrieve("query", where=[])

        assert calls == []

    def test_collection_getter_must_be_callable(self) -> None:
        with pytest.raises(ValidationError, match="collection_getter must be callable"):
            ChromaBM25Retriever(None)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"k1": -1}, "k1"),
            ({"b": 2}, "b"),
            ({"epsilon": -1}, "epsilon"),
        ],
    )
    def test_invalid_parameters(self, kwargs: dict[str, Any], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            ChromaBM25Retriever(lambda: FakeCollection(), **kwargs)

    def test_generic_open_error_is_wrapped(self) -> None:
        def boom() -> Any:
            raise RuntimeError("db down")

        with pytest.raises(VectorStoreError, match="Could not open vector collection"):
            ChromaBM25Retriever(boom).retrieve("query")

    def test_vector_store_open_error_is_preserved(self) -> None:
        def boom() -> Any:
            raise VectorStoreError("already typed")

        with pytest.raises(VectorStoreError, match="already typed"):
            ChromaBM25Retriever(boom).retrieve("query")

    def test_lookup_error_is_wrapped(self) -> None:
        collection = FakeCollection(error=RuntimeError("lookup failed"))

        with pytest.raises(VectorStoreError, match="BM25 corpus lookup failed"):
            ChromaBM25Retriever(lambda: collection).retrieve("query")

    def test_protocol(self) -> None:
        assert isinstance(ChromaBM25Retriever(lambda: FakeCollection()), Retriever)


class TestPackageExports:
    def test_reexports(self) -> None:
        assert retrieval_package.BM25Retriever is BM25Retriever
        assert retrieval_package.ChromaBM25Retriever is ChromaBM25Retriever
        assert "BM25Retriever" in retrieval_package.__all__
        assert "ChromaBM25Retriever" in retrieval_package.__all__
