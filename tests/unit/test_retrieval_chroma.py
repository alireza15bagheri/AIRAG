"""
Unit tests for the ChromaDB retriever (step 6.2).

Uses an injected fake collection for contract tests plus one real ephemeral
ChromaDB integration test with deterministic embeddings (no model download).
"""

from __future__ import annotations

from typing import Any

import pytest

import src.airag.retrieval as retrieval_package
from src.airag.ingestion.exceptions import (
    EmbeddingError,
    ValidationError,
    VectorStoreError,
)
from src.airag.retrieval import (
    ChromaRetriever,
    Retriever,
)


class FakeEmbedder:
    def __init__(self, vectors: list[list[float]] | None = None, error: Exception | None = None) -> None:
        self.vectors = vectors if vectors is not None else [[0.9, 0.1]]
        self.error = error
        self.calls: list[list[str]] = []

    def embed(self, texts: str | list[str]) -> list[list[float]]:
        self.calls.append([texts] if isinstance(texts, str) else texts)
        if self.error is not None:
            raise self.error
        return self.vectors


class FakeCollection:
    def __init__(self, response: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        self.response = response if response is not None else {
            "ids": [[]],
            "distances": [[]],
            "metadatas": [[]],
            "documents": [[]],
        }
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, collection: FakeCollection | None = None) -> None:
        self.collection = collection or FakeCollection()
        self.names: list[str] = []

    def get_or_create_collection(self, name: str) -> FakeCollection:
        self.names.append(name)
        return self.collection


def sample_response() -> dict[str, Any]:
    return {
        "ids": [["hash-a:0", "hash-b:1"]],
        "distances": [[0.1, 0.4]],
        "metadatas": [
            [
                {
                    "source": "guide.md",
                    "format": "md",
                    "page": 2,
                    "section": "Setup",
                    "chunk_index": 0,
                },
                {
                    "source": "manual.pdf",
                    "format": "pdf",
                    "page": "5",
                    "chunk_index": 1,
                },
            ]
        ],
        "documents": [["Alpha chunk text", "Beta chunk text"]],
    }


class TestChromaRetriever:
    def test_maps_chroma_response_to_results(self) -> None:
        embedder = FakeEmbedder()
        collection = FakeCollection(sample_response())
        retriever = ChromaRetriever(embedder, collection)

        results = retriever.retrieve("where is setup?", top_k=2)

        assert [result.chunk_id for result in results] == ["hash-a:0", "hash-b:1"]
        assert [result.text for result in results] == [
            "Alpha chunk text",
            "Beta chunk text",
        ]
        assert results[0].score == pytest.approx(0.9)
        assert results[1].score == pytest.approx(0.6)
        assert results[0].source == "guide.md"
        assert results[0].format == "md"
        assert results[0].page == 2
        assert results[0].section == "Setup"
        assert results[1].page == 5
        assert results[1].section is None

        call = collection.calls[0]
        assert call["query_embeddings"] == [[0.9, 0.1]]
        assert call["n_results"] == 2
        assert call["where"] is None
        assert call["include"] == ["documents", "metadatas", "distances"]
        assert embedder.calls == [["where is setup?"]]

    def test_conforms_to_retriever_protocol(self) -> None:
        retriever = ChromaRetriever(FakeEmbedder(), FakeCollection())
        assert isinstance(retriever, Retriever)

    def test_score_threshold_filters_low_scores(self) -> None:
        retriever = ChromaRetriever(FakeEmbedder(), FakeCollection(sample_response()))
        results = retriever.retrieve("query", top_k=2, score_threshold=0.7)
        assert len(results) == 1
        assert results[0].chunk_id == "hash-a:0"

    def test_metadata_filter_is_passed_through(self) -> None:
        collection = FakeCollection(sample_response())
        retriever = ChromaRetriever(FakeEmbedder(), collection)
        retriever.retrieve("query", where={"source": "guide.md"})
        assert collection.calls[0]["where"] == {"source": "guide.md"}

    def test_empty_response_returns_empty_list(self) -> None:
        retriever = ChromaRetriever(FakeEmbedder(), FakeCollection())
        assert retriever.retrieve("nothing") == []

    @pytest.mark.parametrize("query", ["", "   ", 123, None])
    def test_invalid_query(self, query: Any) -> None:
        retriever = ChromaRetriever(FakeEmbedder(), FakeCollection())
        with pytest.raises(ValidationError, match="non-empty string"):
            retriever.retrieve(query)

    def test_invalid_top_k(self) -> None:
        retriever = ChromaRetriever(FakeEmbedder(), FakeCollection())
        with pytest.raises(ValidationError, match="positive integer"):
            retriever.retrieve("query", top_k=0)

    def test_invalid_threshold(self) -> None:
        retriever = ChromaRetriever(FakeEmbedder(), FakeCollection())
        with pytest.raises(ValidationError, match="finite"):
            retriever.retrieve("query", score_threshold=float("nan"))

    def test_embedding_failure_is_wrapped(self) -> None:
        embedder = FakeEmbedder(error=RuntimeError("model down"))
        retriever = ChromaRetriever(embedder, FakeCollection())
        with pytest.raises(EmbeddingError, match="Query embedding failed"):
            retriever.retrieve("query")

    def test_empty_embedding_vector_is_rejected(self) -> None:
        retriever = ChromaRetriever(FakeEmbedder(vectors=[]), FakeCollection())
        with pytest.raises(EmbeddingError, match="returned no vector"):
            retriever.retrieve("query")

    def test_collection_query_failure_is_wrapped(self) -> None:
        collection = FakeCollection(error=RuntimeError("db down"))
        retriever = ChromaRetriever(FakeEmbedder(), collection)
        with pytest.raises(VectorStoreError, match="Vector search failed"):
            retriever.retrieve("query")

    def test_client_injection_opens_named_collection(self) -> None:
        client = FakeClient()
        retriever = ChromaRetriever(
            FakeEmbedder(), client=client, collection_name="my_chunks"
        )
        retriever.retrieve("query")
        assert client.names == ["my_chunks"]

    def test_from_config_uses_collection_settings(self) -> None:
        class Config:
            collection_name = "config_chunks"
            persist_directory = None

        client = FakeClient()
        retriever = ChromaRetriever.from_config(
            FakeEmbedder(), Config(), client=client
        )
        assert retriever.collection_name == "config_chunks"
        retriever.retrieve("query")
        assert client.names == ["config_chunks"]

    def test_client_collection_open_failure_is_wrapped(self) -> None:
        class BadClient:
            def get_or_create_collection(self, name: str) -> Any:
                raise RuntimeError("no collection")

        retriever = ChromaRetriever(FakeEmbedder(), client=BadClient())
        with pytest.raises(VectorStoreError, match="Could not open vector collection"):
            retriever.retrieve("query")

    def test_default_client_creation_ephemeral(self) -> None:
        pytest.importorskip("chromadb")
        retriever = ChromaRetriever(FakeEmbedder(), collection_name="auto_created")
        assert retriever.retrieve("query") == []
        assert retriever._collection is not None

    def test_default_client_creation_persistent(self, tmp_path: Any) -> None:
        pytest.importorskip("chromadb")
        directory = tmp_path / "chroma"
        retriever = ChromaRetriever(
            FakeEmbedder(),
            collection_name="persisted",
            persist_directory=directory,
        )
        assert retriever.retrieve("query") == []
        assert directory.exists()

    def test_chromadb_import_error_is_wrapped(self, monkeypatch: Any) -> None:
        import builtins

        real_import = builtins.__import__

        def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "chromadb":
                raise ImportError("blocked")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(VectorStoreError, match="chromadb is required"):
            ChromaRetriever(FakeEmbedder()).retrieve("query")

    def test_default_client_creation_failure(self, monkeypatch: Any) -> None:
        chromadb = pytest.importorskip("chromadb")

        def boom() -> Any:
            raise RuntimeError("client failed")

        monkeypatch.setattr(chromadb, "EphemeralClient", boom)
        with pytest.raises(VectorStoreError, match="Could not open vector collection"):
            ChromaRetriever(FakeEmbedder()).retrieve("query")

    def test_missing_document_rows_are_skipped(self) -> None:
        response = {
            "ids": [["id-0", "id-1"]],
            "distances": [[0.1, 0.2]],
            "metadatas": [[{}, {}]],
            "documents": [["text", None]],
        }
        results = ChromaRetriever(FakeEmbedder(), FakeCollection(response)).retrieve(
            "query"
        )
        assert len(results) == 1
        assert results[0].chunk_id == "id-0"

    def test_real_ephemeral_chromadb(self) -> None:
        chromadb = pytest.importorskip("chromadb")
        client = chromadb.EphemeralClient()
        collection = client.create_collection(name="retriever_smoke")
        collection.upsert(
            ids=["alpha:0", "beta:0"],
            embeddings=[[1.0, 0.0], [0.0, 1.0]],
            documents=["Alpha document", "Beta document"],
            metadatas=[
                {"source": "a.txt", "format": "txt", "page": 1},
                {"source": "b.md", "format": "md", "page": 2},
            ],
        )
        embedder = FakeEmbedder(vectors=[[1.0, 0.0]])
        retriever = ChromaRetriever(embedder, collection=collection)

        results = retriever.retrieve("alpha", top_k=2)

        assert len(results) == 2
        assert results[0].chunk_id == "alpha:0"
        assert results[0].text == "Alpha document"
        assert results[0].source == "a.txt"
        assert results[0].score >= results[1].score

    def test_package_reexport(self) -> None:
        assert retrieval_package.ChromaRetriever is ChromaRetriever
        assert "ChromaRetriever" in retrieval_package.__all__
