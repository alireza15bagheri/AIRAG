"""
ChromaDB-backed retriever (step 6.2).

Maps ChromaDB's column-wise ``query()`` response into ``RetrievalResult``
objects. Chroma returns cosine *distance* (lower is better), so scores are
exposed as ``1 - distance`` (cosine similarity, higher is better).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.airag.ingestion.chunking.base import Chunk
from src.airag.ingestion.exceptions import (
    EmbeddingError,
    ValidationError,
    VectorStoreError,
)
from src.airag.retrieval.base import (
    RetrievalResult,
    validate_score_threshold,
    validate_top_k,
)
from src.airag.retrieval.preprocessing import QueryPreprocessor


class ChromaRetriever:
    """Retrieve stored chunks from a ChromaDB collection."""

    def __init__(
        self,
        embedder: Any,
        collection: Any | None = None,
        *,
        client: Any | None = None,
        collection_name: str = "airag_chunks",
        persist_directory: str | Path | None = None,
        preprocessor: QueryPreprocessor | None = None,
        default_top_k: int = 5,
        default_score_threshold: float | None = None,
    ) -> None:
        """Initialize with an embedder and an optional collection/client.

        Args:
            embedder: Object exposing ``embed(texts) -> list[list[float]]``.
            collection: Pre-built Chroma-compatible collection (for tests/injection).
            client: Chroma-compatible client used to open ``collection_name``.
            collection_name: Collection name when a client is used or created.
            persist_directory: Directory for a persistent client; ``None`` uses
                an ephemeral in-memory client.
            preprocessor: Optional query preprocessor; a default whitespace
                normalizer is used when omitted.
            default_top_k: Top-k used when ``retrieve`` is not given one.
            default_score_threshold: Threshold used when ``retrieve`` is not
                given one; ``None`` keeps all results.
        """
        self.embedder = embedder
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.preprocessor = preprocessor or QueryPreprocessor()
        self.default_top_k = validate_top_k(default_top_k)
        self.default_score_threshold = validate_score_threshold(
            default_score_threshold
        )
        self._client = client
        self._collection = collection

    @classmethod
    def from_config(
        cls,
        embedder: Any,
        config: Any,
        *,
        client: Any | None = None,
        preprocessor: QueryPreprocessor | None = None,
    ) -> ChromaRetriever:
        """Build a retriever using an ingestion config's settings."""
        return cls(
            embedder,
            client=client,
            collection_name=config.collection_name,
            persist_directory=config.persist_directory,
            preprocessor=preprocessor,
            default_top_k=getattr(config, "retrieval_top_k", 5),
            default_score_threshold=getattr(config, "score_threshold", None),
        )

    def get_collection(self) -> Any:
        """Return (opening lazily if needed) the underlying collection."""
        return self._get_collection()

    def _get_collection(self) -> Any:
        if self._collection is not None:
            return self._collection
        if self._client is not None:
            try:
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name
                )
            except Exception as e:
                raise VectorStoreError(f"Could not open vector collection: {e}") from e
            return self._collection

        try:
            import chromadb
        except ImportError as e:
            raise VectorStoreError("chromadb is required for ChromaRetriever") from e
        try:
            if self.persist_directory is not None:
                self._client = chromadb.PersistentClient(
                    path=str(self.persist_directory)
                )
            else:
                self._client = chromadb.EphemeralClient()
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name
            )
        except Exception as e:
            raise VectorStoreError(f"Could not open vector collection: {e}") from e
        return self._collection

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        *,
        score_threshold: float | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """Return up to ``top_k`` relevant chunks, best first.

        Args:
            query: Natural-language query text.
            top_k: Maximum number of candidates; ``None`` uses
                ``default_top_k`` from config.
            score_threshold: Minimum cosine similarity to keep; ``None`` uses
                ``default_score_threshold`` from config.
            where: ChromaDB metadata filter, e.g. ``{"source": "guide.md"}``.

        Returns:
            A list of results; an empty list when nothing matches.

        The query is normalized by the configured preprocessor before embedding.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("query must be a non-empty string")
        resolved_top_k = self.default_top_k if top_k is None else top_k
        validate_top_k(resolved_top_k)
        threshold = validate_score_threshold(
            self.default_score_threshold
            if score_threshold is None
            else score_threshold
        )
        processed_query = self.preprocessor.preprocess(query)

        try:
            vectors = self.embedder.embed([processed_query])
        except Exception as e:
            raise EmbeddingError(f"Query embedding failed: {e}") from e
        if not vectors or not vectors[0]:
            raise EmbeddingError("Query embedder returned no vector")

        collection = self._get_collection()
        try:
            response = collection.query(
                query_embeddings=[list(vectors[0])],
                n_results=resolved_top_k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            raise VectorStoreError(f"Vector search failed: {e}") from e

        ids = (response.get("ids") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]
        documents = (response.get("documents") or [[]])[0]

        results: list[RetrievalResult] = []
        for index, (chunk_id, distance, metadata, document) in enumerate(
            zip(ids, distances, metadatas, documents, strict=True)
        ):
            if document is None:
                continue
            meta = dict(metadata or {})
            score = 1.0 - float(distance)
            if threshold is not None and score < threshold:
                continue
            resolved_id = str(chunk_id or meta.get("chunk_id") or f"unknown:{index}")
            chunk = Chunk(
                text=str(document),
                metadata=meta,
                chunk_index=int(meta.get("chunk_index", 0) or 0),
            )
            results.append(RetrievalResult.from_chunk(chunk, resolved_id, score))
        return results


__all__ = ["ChromaRetriever"]
