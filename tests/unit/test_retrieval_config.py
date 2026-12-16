"""
Unit tests for retrieval configuration wiring (step 6.5).

Covers the retrieval fields on ``IngestionConfig``, the env-to-config bridge,
layered YAML/JSON loading, preprocessor/retriever factories and the evaluation
CLI's config-derived defaults.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import src.airag.retrieval as retrieval_package
from src.airag.ingestion.config import IngestionConfig, load_config
from src.airag.ingestion.embedding import EmbeddingService
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval import (
    BM25Retriever,
    CachedQueryRewriter,
    ChromaBM25Retriever,
    ChromaRetriever,
    CrossEncoderReranker,
    HybridRetriever,
    MultiQueryRetriever,
    ParentExpandingRetriever,
    QueryPreprocessor,
    RerankingRetriever,
    RetrievalResult,
    Retriever,
    RuleBasedQueryRewriter,
    create_preprocessor,
    create_retriever,
    evaluation,
)
from src.airag.retrieval.evaluation import main


class FakeEmbedder:
    def __init__(self, vectors: list[list[float]] | None = None) -> None:
        self.vectors = vectors if vectors is not None else [[0.9, 0.1]]
        self.calls: list[list[str]] = []

    def embed(self, texts: str | list[str]) -> list[list[float]]:
        self.calls.append([texts] if isinstance(texts, str) else texts)
        return self.vectors


class FakeCollection:
    def __init__(self, response: dict[str, Any] | None = None) -> None:
        self.response = response or {
            "ids": [["a:0", "b:0"]],
            "distances": [[0.1, 0.4]],
            "metadatas": [[{"source": "a.md"}, {"source": "b.md"}]],
            "documents": [["Alpha", "Beta"]],
        }
        self.calls: list[dict[str, Any]] = []
        self.get_response: dict[str, Any] = {
            "ids": ["a:0", "b:0"],
            "metadatas": [
                {"source": "a.md", "chunk_index": 0},
                {"source": "b.md", "chunk_index": 1},
            ],
            "documents": ["Alpha", "Beta"],
        }
        self.get_calls: list[dict[str, Any]] = []

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return self.response

    def get(self, **kwargs: Any) -> dict[str, Any]:
        self.get_calls.append(kwargs)
        return self.get_response


class FakeClient:
    def __init__(self, collection: FakeCollection | None = None) -> None:
        self.collection = collection or FakeCollection()
        self.names: list[str] = []

    def get_or_create_collection(self, name: str) -> FakeCollection:
        self.names.append(name)
        return self.collection


class FakeQueryRewriter:
    def __init__(self, suffix: str = " expanded") -> None:
        self.suffix = suffix
        self.calls: list[tuple[str, int]] = []

    def rewrite(
        self, query: str, max_variants: int = 3
    ) -> list[str]:
        self.calls.append((query, max_variants))
        return [query, f"{query}{self.suffix}"][:max_variants]


class FakeReranker:
    def __init__(self, *, reverse: bool = False) -> None:
        self.reverse = reverse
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
        ordered = list(reversed(results)) if self.reverse else list(results)
        return ordered[:top_k]


class TestRetrievalFields:
    def test_defaults(self) -> None:
        config = IngestionConfig()

        assert config.retrieval_top_k == 5
        assert config.score_threshold is None
        assert config.max_query_tokens is None
        assert config.expansion_map == {}
        assert config.retrieval_strategy == "dense"
        assert config.hybrid_dense_weight == 0.7
        assert config.hybrid_sparse_weight == 0.3
        assert config.hybrid_candidate_multiplier == 3
        assert config.enable_reranking is False
        assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert config.reranker_candidate_multiplier == 3
        assert config.reranker_batch_size == 32
        assert config.enable_multi_query is False
        assert config.multi_query_max_variants == 3
        assert config.multi_query_candidate_multiplier == 2
        assert config.multi_query_cache_size == 256
        assert config.query_rewrites == {}
        assert config.parent_chunk_size == 2000
        assert config.parent_candidate_multiplier == 2
        assert config.generation == {}

    def test_generation_section_round_trips(self) -> None:
        config = IngestionConfig(generation={"model": "llama3.2:3b", "timeout": 30})

        rebuilt = IngestionConfig(**config.to_dict())

        assert rebuilt.generation == {"model": "llama3.2:3b", "timeout": 30}

    @pytest.mark.parametrize(
        ("values", "message"),
        [
            ({"generation": ["model"]}, "generation must be a mapping"),
            ({"generation": {1: "x"}}, "generation keys must be strings"),
        ],
    )
    def test_generation_validation(self, values: dict[str, Any], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            IngestionConfig(**values)

    def test_to_dict_round_trip(self) -> None:
        config = IngestionConfig(
            retrieval_top_k=3,
            score_threshold=0.4,
            max_query_tokens=64,
            expansion_map={"faq": "frequently asked questions"},
            retrieval_strategy="hybrid",
            hybrid_dense_weight=0.6,
            hybrid_sparse_weight=0.4,
            hybrid_candidate_multiplier=2,
            enable_reranking=True,
            reranker_model="fake-cross-encoder",
            reranker_candidate_multiplier=4,
            reranker_batch_size=8,
            enable_multi_query=True,
            multi_query_max_variants=4,
            multi_query_candidate_multiplier=3,
            multi_query_cache_size=32,
            query_rewrites={"faq": ["help", "questions"]},
            parent_chunk_size=4000,
            parent_candidate_multiplier=3,
        )

        rebuilt = IngestionConfig(**config.to_dict())

        assert rebuilt == config

    @pytest.mark.parametrize(
        ("values", "message"),
        [
            ({"retrieval_top_k": 0}, "retrieval_top_k must be a positive"),
            ({"retrieval_top_k": True}, "retrieval_top_k must be a positive"),
            ({"retrieval_top_k": 2.5}, "retrieval_top_k must be a positive"),
            ({"score_threshold": "high"}, "score_threshold must be a number"),
            ({"score_threshold": float("nan")}, "score_threshold must be finite"),
            ({"max_query_tokens": 0}, "max_query_tokens must be a positive"),
            ({"max_query_tokens": False}, "max_query_tokens must be a positive"),
            ({"expansion_map": []}, "expansion_map must be a mapping"),
            ({"expansion_map": {"a": 1}}, "expansion_map keys and values"),
            ({"retrieval_strategy": "semantic"}, "retrieval_strategy must be one of"),
            ({"hybrid_dense_weight": -0.1}, "hybrid_dense_weight"),
            ({"hybrid_dense_weight": True}, "hybrid_dense_weight"),
            ({"hybrid_sparse_weight": float("nan")}, "hybrid_sparse_weight"),
            (
                {"hybrid_dense_weight": 0, "hybrid_sparse_weight": 0},
                "must not both be zero",
            ),
            ({"hybrid_candidate_multiplier": 0}, "positive integer"),
            ({"hybrid_candidate_multiplier": True}, "positive integer"),
            ({"hybrid_candidate_multiplier": 1.5}, "positive integer"),
            ({"enable_reranking": "yes"}, "enable_reranking must be a boolean"),
            ({"reranker_model": ""}, "reranker_model must be a non-empty"),
            ({"reranker_model": 1}, "reranker_model must be a non-empty"),
            ({"reranker_candidate_multiplier": 0}, "positive integer"),
            ({"reranker_candidate_multiplier": True}, "positive integer"),
            ({"reranker_candidate_multiplier": 1.5}, "positive integer"),
            ({"reranker_batch_size": 0}, "positive integer"),
            ({"reranker_batch_size": True}, "positive integer"),
            ({"reranker_batch_size": 1.5}, "positive integer"),
            ({"enable_multi_query": "yes"}, "enable_multi_query"),
            ({"multi_query_max_variants": 0}, "positive integer"),
            ({"multi_query_max_variants": True}, "positive integer"),
            ({"multi_query_max_variants": 1.5}, "positive integer"),
            ({"multi_query_candidate_multiplier": 0}, "positive integer"),
            ({"multi_query_candidate_multiplier": True}, "positive integer"),
            ({"multi_query_candidate_multiplier": 1.5}, "positive integer"),
            ({"multi_query_cache_size": -1}, "non-negative integer"),
            ({"multi_query_cache_size": True}, "non-negative integer"),
            ({"multi_query_cache_size": 1.5}, "non-negative integer"),
            ({"query_rewrites": []}, "query_rewrites must be a mapping"),
            ({"query_rewrites": {"": ["x"]}}, "query_rewrites keys"),
            ({"query_rewrites": {1: ["x"]}}, "query_rewrites keys"),
            ({"query_rewrites": {"faq": "help"}}, "query_rewrites values"),
            ({"query_rewrites": {"faq": []}}, "query_rewrites values"),
            ({"query_rewrites": {"faq": [""]}}, "query_rewrites values"),
            ({"query_rewrites": {"faq": [1]}}, "query_rewrites values"),
            ({"parent_chunk_size": 0}, "parent_chunk_size must be a positive"),
            ({"parent_chunk_size": True}, "parent_chunk_size must be a positive"),
            ({"parent_chunk_size": 1.5}, "parent_chunk_size must be a positive"),
            (
                {"chunker": "parent_child", "chunk_size": 500,
                 "parent_chunk_size": 500},
                "parent_chunk_size must be greater",
            ),
            (
                {"parent_candidate_multiplier": 0},
                "parent_candidate_multiplier must be a positive",
            ),
            (
                {"parent_candidate_multiplier": True},
                "parent_candidate_multiplier must be a positive",
            ),
            (
                {"parent_candidate_multiplier": 1.5},
                "parent_candidate_multiplier must be a positive",
            ),
        ],
    )
    def test_validation(self, values: dict[str, Any], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            IngestionConfig(**values)


class TestFromSettings:
    def test_maps_environment_names(self) -> None:
        settings = SimpleNamespace(
            chunk_strategy="sentence_aware",
            chunk_size=200,
            chunk_overlap=20,
            embedding_model="mini",
            embedding_batch_size=8,
            embedding_cache_size=512,
            embedding_max_retries=4,
            embedding_retry_backoff=0.25,
            embedding_max_retry_backoff=3.0,
            chroma_collection_name="env_chunks",
            chroma_persist_dir="./env_chroma",
            top_k=7,
            similarity_threshold=0.55,
            max_query_tokens=128,
            query_expansion={"ai": "artificial intelligence"},
            retrieval_strategy="hybrid",
            hybrid_dense_weight=0.8,
            hybrid_sparse_weight=0.2,
            hybrid_candidate_multiplier=4,
            enable_reranking=True,
            reranker_model="env-cross-encoder",
            reranker_candidate_multiplier=5,
            reranker_batch_size=16,
            enable_multi_query=True,
            multi_query_max_variants=4,
            multi_query_candidate_multiplier=3,
            multi_query_cache_size=64,
            query_rewrites={"faq": ["help"]},
            parent_chunk_size=3000,
            parent_candidate_multiplier=4,
        )

        config = IngestionConfig.from_settings(settings)

        assert config.chunker == "sentence"
        assert config.chunk_size == 200
        assert config.overlap == 20
        assert config.embedding_model == "mini"
        assert config.embedding_batch_size == 8
        assert config.cache_size == 512
        assert config.embedding_max_retries == 4
        assert config.embedding_retry_backoff == 0.25
        assert config.embedding_max_retry_backoff == 3.0
        assert config.collection_name == "env_chunks"
        assert config.persist_directory == "./env_chroma"
        assert config.retrieval_top_k == 7
        assert config.score_threshold == 0.55
        assert config.max_query_tokens == 128
        assert config.expansion_map == {"ai": "artificial intelligence"}
        assert config.retrieval_strategy == "hybrid"
        assert config.hybrid_dense_weight == 0.8
        assert config.hybrid_sparse_weight == 0.2
        assert config.hybrid_candidate_multiplier == 4
        assert config.enable_reranking is True
        assert config.reranker_model == "env-cross-encoder"
        assert config.reranker_candidate_multiplier == 5
        assert config.reranker_batch_size == 16
        assert config.enable_multi_query is True
        assert config.multi_query_max_variants == 4
        assert config.multi_query_candidate_multiplier == 3
        assert config.multi_query_cache_size == 64
        assert config.query_rewrites == {"faq": ["help"]}
        assert config.parent_chunk_size == 3000
        assert config.parent_candidate_multiplier == 4

    def test_unmapped_strategy_is_passed_through(self) -> None:
        config = IngestionConfig.from_settings(
            SimpleNamespace(chunk_strategy="semantic")
        )
        assert config.chunker == "semantic"

    def test_missing_optional_attributes_use_defaults(self) -> None:
        config = IngestionConfig.from_settings(SimpleNamespace())

        assert config.chunker == "fixed"
        assert config.retrieval_top_k == 5
        assert config.cache_size == 1024
        assert config.max_query_tokens is None
        assert config.expansion_map == {}
        assert config.enable_multi_query is False
        assert config.query_rewrites == {}
        assert config.parent_chunk_size == 2000
        assert config.parent_candidate_multiplier == 2

    def test_default_uses_application_settings(self) -> None:
        config = IngestionConfig.from_settings()
        assert config.retrieval_top_k >= 1
        assert config.chunker in {
            "fixed",
            "sentence",
            "semantic",
            "parent_child",
        }


class TestLayeredLoading:
    def test_base_is_returned_without_path(self) -> None:
        base = IngestionConfig(retrieval_top_k=9)
        assert load_config(None, base=base) is base

    def test_file_overrides_base_and_keeps_omitted_values(self, tmp_path: Path) -> None:
        path = tmp_path / "retrieval.yaml"
        path.write_text("retrieval_top_k: 2\nscore_threshold: 0.25\n", encoding="utf-8")
        base = IngestionConfig(
            chunk_size=180,
            overlap=18,
            max_query_tokens=32,
            expansion_map={"faq": "help"},
        )

        config = load_config(path, base=base)

        assert config.retrieval_top_k == 2
        assert config.score_threshold == 0.25
        assert config.chunk_size == 180
        assert config.overlap == 18
        assert config.max_query_tokens == 32
        assert config.expansion_map == {"faq": "help"}

    def test_unknown_key_still_rejected_with_base(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("not_a_field: 1\n", encoding="utf-8")
        with pytest.raises(ValidationError, match="Unknown config key"):
            load_config(path, base=IngestionConfig())

    def test_sample_config_contains_retrieval_defaults(self) -> None:
        config = load_config(Path("config/ingestion.yaml"))
        assert config.retrieval_top_k == 5
        assert config.score_threshold is None
        assert config.max_query_tokens is None
        assert config.expansion_map == {}
        assert config.retrieval_strategy == "dense"
        assert config.hybrid_dense_weight == 0.7
        assert config.hybrid_sparse_weight == 0.3
        assert config.hybrid_candidate_multiplier == 3
        assert config.enable_reranking is False
        assert config.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert config.reranker_candidate_multiplier == 3
        assert config.reranker_batch_size == 32
        assert config.enable_multi_query is False
        assert config.multi_query_max_variants == 3
        assert config.multi_query_candidate_multiplier == 2
        assert config.multi_query_cache_size == 256
        assert config.query_rewrites == {}
        assert config.parent_chunk_size == 2000
        assert config.parent_candidate_multiplier == 2

    def test_sample_config_carries_generation_section(self) -> None:
        config = load_config(Path("config/ingestion.yaml"))

        assert config.generation["model"] == "llama3.2:3b"
        assert config.generation["timeout"] == 120


class TestFactories:
    def test_create_preprocessor_from_config(self) -> None:
        config = IngestionConfig(
            max_query_tokens=32,
            expansion_map={"faq": "frequently asked questions"},
        )

        preprocessor = create_preprocessor(config)

        assert isinstance(preprocessor, QueryPreprocessor)
        assert preprocessor.max_tokens == 32
        assert preprocessor.expansion_map == {"faq": "frequently asked questions"}
        assert preprocessor.preprocess("FAQ   here") == "frequently asked questions here"

    def test_create_retriever_uses_configured_defaults(self) -> None:
        collection = FakeCollection()
        config = IngestionConfig(
            collection_name="wired_chunks",
            retrieval_top_k=2,
            score_threshold=0.7,
        )

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=collection,
        )

        assert isinstance(retriever, ChromaRetriever)
        assert isinstance(retriever, Retriever)
        assert retriever.collection_name == "wired_chunks"
        assert retriever.default_top_k == 2
        assert retriever.default_score_threshold == 0.7

        results = retriever.retrieve("query")

        assert [result.chunk_id for result in results] == ["a:0"]
        assert collection.calls[0]["n_results"] == 2

    def test_create_retriever_builds_default_embedder(self) -> None:
        config = IngestionConfig(
            embedding_model="fake-model",
            embedding_batch_size=4,
            embedding_max_retries=5,
            embedding_retry_backoff=0.25,
            embedding_max_retry_backoff=2.0,
            cache_size=0,
        )

        retriever = create_retriever(config, collection=FakeCollection())

        assert isinstance(retriever.embedder, EmbeddingService)
        assert retriever.embedder.model_name == "fake-model"
        assert retriever.embedder.batch_size == 4
        assert retriever.embedder.cache_size == 0
        assert retriever.embedder.max_retries == 5
        assert retriever.embedder.retry_backoff == 0.25
        assert retriever.embedder.max_retry_backoff == 2.0

    def test_create_retriever_injects_client_and_preprocessor(self) -> None:
        client = FakeClient()
        preprocessor = QueryPreprocessor(lowercase=True)
        config = IngestionConfig(collection_name="client_chunks")

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            client=client,
            preprocessor=preprocessor,
        )
        retriever.retrieve("QUERY")

        assert client.names == ["client_chunks"]
        assert retriever.preprocessor is preprocessor
        assert retriever.embedder.calls == [["query"]]

    def test_package_reexports_factories(self) -> None:
        assert retrieval_package.create_retriever is create_retriever
        assert retrieval_package.create_preprocessor is create_preprocessor
        assert "create_retriever" in retrieval_package.__all__


class TestHybridFactory:
    def test_hybrid_strategy_wires_dense_and_sparse(self) -> None:
        collection = FakeCollection()
        config = IngestionConfig(
            retrieval_top_k=2,
            score_threshold=0.5,
            retrieval_strategy="hybrid",
            hybrid_dense_weight=0.6,
            hybrid_sparse_weight=0.4,
            hybrid_candidate_multiplier=2,
        )

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=collection,
        )

        assert isinstance(retriever, HybridRetriever)
        assert isinstance(retriever, Retriever)
        assert isinstance(retriever.dense_retriever, ChromaRetriever)
        assert isinstance(retriever.sparse_retriever, ChromaBM25Retriever)
        assert retriever.dense_share == pytest.approx(0.6)
        assert retriever.sparse_share == pytest.approx(0.4)
        assert retriever.candidate_multiplier == 2
        assert retriever.default_top_k == 2
        assert retriever.default_score_threshold == 0.5

    def test_hybrid_retrieval_reads_the_same_collection(self) -> None:
        collection = FakeCollection()
        config = IngestionConfig(retrieval_strategy="hybrid")

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=collection,
        )

        results = retriever.retrieve("alpha", top_k=2)

        assert [result.chunk_id for result in results] == ["a:0", "b:0"]
        assert collection.calls[0]["n_results"] == 6
        assert collection.get_calls == [
            {
                "where": None,
                "include": ["documents", "metadatas"],
            }
        ]

    def test_injected_sparse_retriever_is_used(self) -> None:
        sparse = BM25Retriever(
            [RetrievalResult(chunk_id="a:0", text="Alpha", score=0.0)]
        )
        config = IngestionConfig(retrieval_strategy="hybrid")

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            sparse_retriever=sparse,
        )

        assert retriever.sparse_retriever is sparse

    def test_strategy_override_forces_hybrid(self) -> None:
        sparse = BM25Retriever(
            [RetrievalResult(chunk_id="a:0", text="Alpha", score=0.0)]
        )

        retriever = create_retriever(
            IngestionConfig(retrieval_strategy="dense"),
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            strategy="hybrid",
            sparse_retriever=sparse,
        )

        assert isinstance(retriever, HybridRetriever)

    def test_unknown_strategy_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="retrieval_strategy must be one of"):
            create_retriever(
                IngestionConfig(),
                embedder=FakeEmbedder(),
                collection=FakeCollection(),
                strategy="lexical",
            )


class TestRerankingFactory:
    def test_reranking_is_disabled_by_default(self) -> None:
        retriever = create_retriever(
            IngestionConfig(),
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
        )

        assert isinstance(retriever, ChromaRetriever)
        assert not isinstance(retriever, RerankingRetriever)

    def test_config_enables_reranking_with_configured_defaults(self) -> None:
        config = IngestionConfig(
            retrieval_top_k=4,
            enable_reranking=True,
            reranker_model="fake-cross-encoder",
            reranker_candidate_multiplier=2,
            reranker_batch_size=8,
        )

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
        )

        assert isinstance(retriever, RerankingRetriever)
        assert isinstance(retriever.base_retriever, ChromaRetriever)
        assert isinstance(retriever.reranker, CrossEncoderReranker)
        assert retriever.reranker.model_name == "fake-cross-encoder"
        assert retriever.reranker.batch_size == 8
        assert retriever.candidate_multiplier == 2
        assert retriever.default_top_k == 4

    def test_injected_reranker_is_used(self) -> None:
        reranker = FakeReranker()
        config = IngestionConfig(enable_reranking=True)

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            reranker=reranker,
        )

        assert retriever.reranker is reranker

    def test_reranking_override_wraps_a_dense_retriever(self) -> None:
        reranker = FakeReranker(reverse=True)
        retriever = create_retriever(
            IngestionConfig(retrieval_top_k=2),
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            reranker=reranker,
            enable_reranking=True,
        )

        assert isinstance(retriever, RerankingRetriever)
        results = retriever.retrieve("alpha", top_k=2)

        assert [result.chunk_id for result in results] == ["b:0", "a:0"]
        assert reranker.calls[0]["top_k"] == 2

    def test_override_disables_configured_reranking(self) -> None:
        retriever = create_retriever(
            IngestionConfig(enable_reranking=True),
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            enable_reranking=False,
        )

        assert isinstance(retriever, ChromaRetriever)
        assert not isinstance(retriever, RerankingRetriever)

    def test_hybrid_strategy_can_be_reranked(self) -> None:
        config = IngestionConfig(
            retrieval_strategy="hybrid",
            enable_reranking=True,
        )

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            reranker=FakeReranker(),
        )

        assert isinstance(retriever, RerankingRetriever)
        assert isinstance(retriever.base_retriever, HybridRetriever)

    @pytest.mark.parametrize("value", ["yes", 1])
    def test_invalid_reranking_override_is_rejected(self, value: Any) -> None:
        with pytest.raises(ValidationError, match="enable_reranking"):
            create_retriever(
                IngestionConfig(),
                embedder=FakeEmbedder(),
                collection=FakeCollection(),
                enable_reranking=value,
            )


class TestMultiQueryFactory:
    def test_multi_query_is_disabled_by_default(self) -> None:
        retriever = create_retriever(
            IngestionConfig(),
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
        )

        assert isinstance(retriever, ChromaRetriever)
        assert not isinstance(retriever, MultiQueryRetriever)

    def test_config_enables_cached_rule_based_rewriter(self) -> None:
        config = IngestionConfig(
            retrieval_top_k=2,
            enable_multi_query=True,
            multi_query_max_variants=4,
            multi_query_candidate_multiplier=2,
            multi_query_cache_size=8,
            query_rewrites={"faq": ["help", "questions"]},
        )

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
        )

        assert isinstance(retriever, MultiQueryRetriever)
        assert isinstance(retriever.base_retriever, ChromaRetriever)
        assert isinstance(retriever.rewriter, CachedQueryRewriter)
        assert isinstance(
            retriever.rewriter.rewriter, RuleBasedQueryRewriter
        )
        assert retriever.rewriter.rewriter.rewrite_map == {
            "faq": ("help", "questions")
        }
        assert retriever.max_variants == 4
        assert retriever.candidate_multiplier == 2
        assert retriever.default_top_k == 2
        assert retriever.rewriter.cache.maxsize == 8

    def test_injected_rewriter_is_used(self) -> None:
        rewriter = FakeQueryRewriter()
        config = IngestionConfig(enable_multi_query=True)

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            rewriter=rewriter,
        )

        assert isinstance(retriever, MultiQueryRetriever)
        assert retriever.rewriter is rewriter

    def test_override_enables_multi_query(self) -> None:
        retriever = create_retriever(
            IngestionConfig(),
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            rewriter=FakeQueryRewriter(),
            enable_multi_query=True,
        )

        assert isinstance(retriever, MultiQueryRetriever)

    def test_override_disables_configured_multi_query(self) -> None:
        retriever = create_retriever(
            IngestionConfig(enable_multi_query=True),
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            enable_multi_query=False,
        )

        assert isinstance(retriever, ChromaRetriever)
        assert not isinstance(retriever, MultiQueryRetriever)

    def test_hybrid_strategy_can_be_multi_query(self) -> None:
        config = IngestionConfig(
            retrieval_strategy="hybrid",
            enable_multi_query=True,
        )

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            rewriter=FakeQueryRewriter(),
        )

        assert isinstance(retriever, MultiQueryRetriever)
        assert isinstance(retriever.base_retriever, HybridRetriever)

    def test_reranking_wraps_multi_query(self) -> None:
        reranker = FakeReranker()
        config = IngestionConfig(
            enable_multi_query=True,
            enable_reranking=True,
        )

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            rewriter=FakeQueryRewriter(),
            reranker=reranker,
        )

        assert isinstance(retriever, RerankingRetriever)
        assert isinstance(retriever.base_retriever, MultiQueryRetriever)
        assert isinstance(
            retriever.base_retriever.base_retriever, ChromaRetriever
        )
        assert retriever.reranker is reranker

    def test_multi_query_retrieval_uses_rewritten_variants(self) -> None:
        rewriter = FakeQueryRewriter()
        config = IngestionConfig(
            retrieval_top_k=2,
            enable_multi_query=True,
        )
        collection = FakeCollection()

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=collection,
            rewriter=rewriter,
        )
        results = retriever.retrieve("alpha")

        assert [result.chunk_id for result in results] == ["a:0", "b:0"]
        assert rewriter.calls == [("alpha", 3)]
        assert [call["n_results"] for call in collection.calls] == [4, 4]

    @pytest.mark.parametrize("value", ["yes", 1])
    def test_invalid_multi_query_override_is_rejected(
        self, value: Any
    ) -> None:
        with pytest.raises(ValidationError, match="enable_multi_query"):
            create_retriever(
                IngestionConfig(),
                embedder=FakeEmbedder(),
                collection=FakeCollection(),
                enable_multi_query=value,
            )


class TestParentChildFactory:
    def test_parent_child_config_wraps_dense_retriever(self) -> None:
        config = IngestionConfig(
            chunker="parent_child",
            chunk_size=100,
            parent_chunk_size=500,
            retrieval_top_k=2,
            parent_candidate_multiplier=3,
        )

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
        )

        assert isinstance(retriever, ParentExpandingRetriever)
        assert isinstance(retriever.base_retriever, ChromaRetriever)
        assert retriever.candidate_multiplier == 3
        assert retriever.default_top_k == 2

    def test_non_parent_chunking_is_not_wrapped(self) -> None:
        retriever = create_retriever(
            IngestionConfig(chunker="fixed"),
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
        )

        assert isinstance(retriever, ChromaRetriever)
        assert not isinstance(retriever, ParentExpandingRetriever)

    def test_parent_expansion_uses_stored_parent_metadata(self) -> None:
        collection = FakeCollection(
            response={
                "ids": [["a:0", "a:1", "b:0"]],
                "distances": [[0.1, 0.2, 0.3]],
                "metadatas": [
                    [
                        {
                            "source": "a.md",
                            "page": 1,
                            "chunk_index": 0,
                            "parent_id": "p1",
                            "parent_text": "Parent A",
                        },
                        {
                            "source": "a.md",
                            "page": 1,
                            "chunk_index": 1,
                            "parent_id": "p1",
                            "parent_text": "Parent A",
                        },
                        {
                            "source": "b.md",
                            "page": 2,
                            "chunk_index": 0,
                            "parent_id": "p2",
                            "parent_text": "Parent B",
                        },
                    ]
                ],
                "documents": [["child a0", "child a1", "child b0"]],
            }
        )
        config = IngestionConfig(
            chunker="parent_child",
            chunk_size=100,
            parent_chunk_size=500,
            retrieval_top_k=2,
            parent_candidate_multiplier=2,
        )

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=collection,
        )
        results = retriever.retrieve("query")

        assert [result.text for result in results] == [
            "Parent A",
            "Parent B",
        ]
        assert [result.chunk_id for result in results] == ["a:0", "b:0"]
        assert collection.calls[0]["n_results"] == 4

    def test_parent_child_composes_after_reranking(self) -> None:
        config = IngestionConfig(
            chunker="parent_child",
            chunk_size=100,
            parent_chunk_size=500,
            enable_reranking=True,
        )

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            reranker=FakeReranker(),
        )

        assert isinstance(retriever, ParentExpandingRetriever)
        assert isinstance(retriever.base_retriever, RerankingRetriever)
        assert isinstance(
            retriever.base_retriever.base_retriever, ChromaRetriever
        )

    def test_parent_child_composes_after_multi_query(self) -> None:
        config = IngestionConfig(
            chunker="parent_child",
            chunk_size=100,
            parent_chunk_size=500,
            enable_multi_query=True,
        )

        retriever = create_retriever(
            config,
            embedder=FakeEmbedder(),
            collection=FakeCollection(),
            rewriter=FakeQueryRewriter(),
        )

        assert isinstance(retriever, ParentExpandingRetriever)
        assert isinstance(retriever.base_retriever, MultiQueryRetriever)


class TestConfiguredChromaDefaults:
    def test_invalid_default_top_k_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="top_k"):
            ChromaRetriever(FakeEmbedder(), FakeCollection(), default_top_k=0)

    def test_invalid_default_threshold_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="finite"):
            ChromaRetriever(
                FakeEmbedder(),
                FakeCollection(),
                default_score_threshold=float("inf"),
            )

    def test_per_call_top_k_overrides_default(self) -> None:
        collection = FakeCollection()
        retriever = ChromaRetriever(
            FakeEmbedder(), collection, default_top_k=1
        )

        retriever.retrieve("query", top_k=2)

        assert collection.calls[0]["n_results"] == 2

    def test_per_call_threshold_overrides_default(self) -> None:
        retriever = ChromaRetriever(
            FakeEmbedder(),
            FakeCollection(),
            default_score_threshold=0.95,
        )

        results = retriever.retrieve("query", score_threshold=0.5)

        assert len(results) == 2

    def test_from_config_reads_retrieval_defaults(self) -> None:
        class Config:
            collection_name = "from_config"
            persist_directory = None
            retrieval_top_k = 2
            score_threshold = 0.3

        retriever = ChromaRetriever.from_config(
            FakeEmbedder(), Config()
        )

        assert retriever.default_top_k == 2
        assert retriever.default_score_threshold == 0.3


class TestEvaluationConfigDefaults:
    def test_parser_defaults(self) -> None:
        args = evaluation.create_parser().parse_args([])
        assert args.k is None
        assert args.config is None

    def test_settings_set_default_k_without_config(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(
            evaluation.IngestionConfig,
            "from_settings",
            classmethod(lambda cls, settings=None: cls(retrieval_top_k=2)),
        )

        assert main(["--json"]) == 0

        assert json.loads(capsys.readouterr().out)["k"] == 2

    def test_config_sets_default_k(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config_path = tmp_path / "eval.yaml"
        config_path.write_text("retrieval_top_k: 1\n", encoding="utf-8")

        assert main(["--config", str(config_path), "--json"]) == 0

        payload = json.loads(capsys.readouterr().out)
        assert payload["k"] == 1
        assert payload["mrr"] == pytest.approx(2 / 3)

    def test_explicit_k_overrides_config(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config_path = tmp_path / "eval.yaml"
        config_path.write_text("retrieval_top_k: 1\n", encoding="utf-8")

        assert main(["--config", str(config_path), "--k", "3", "--json"]) == 0

        payload = json.loads(capsys.readouterr().out)
        assert payload["k"] == 3
        assert payload["mrr"] == pytest.approx(0.8333333333333334)

    def test_invalid_config_exits_one(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config_path = tmp_path / "eval.yaml"
        config_path.write_text("retrieval_top_k: 0\n", encoding="utf-8")

        assert main(["--config", str(config_path)]) == 1
        assert "retrieval_top_k" in capsys.readouterr().err
