"""
YAML/JSON configuration for the ingestion CLI (step 2.5.2).

``IngestionConfig`` holds settings for chunking, embedding, vector storage and
loader options. ``load_config`` reads a YAML or JSON file, and
``create_components`` builds the chunker and ``EmbeddingPipeline`` from it.

The plan also names ``config/ingestion.yaml``; a documented sample lives there.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

from src.airag.ingestion.exceptions import ValidationError

VALID_CHUNKERS = ("fixed", "sentence", "semantic", "parent_child")
VALID_LENGTH_UNITS = ("char", "token")
VALID_RETRIEVAL_STRATEGIES = ("dense", "hybrid")


@dataclass(slots=True)
class IngestionConfig:
    """Validated ingestion settings.

    Attributes:
        chunker: One of ``fixed``, ``sentence``, ``semantic`` or
            ``parent_child``.
        chunk_size: Maximum child chunk length in ``length_unit`` units.
        overlap: Overlap between adjacent child chunks.
        length_unit: ``char`` or ``token``.
        parent_chunk_size: Maximum parent chunk length for parent-child
            chunking; must exceed ``chunk_size`` when that strategy is used.
        parent_candidate_multiplier: Child candidates fetched per final result
            when expanding parent-child retrieval (10.4).
        embedding_model: SentenceTransformer model name.
        embedding_batch_size: Texts per embedding encoder call.
        embedding_max_retries: Retries after the first failed encoder call.
        embedding_retry_backoff: Base delay in seconds, doubled after each retry.
        embedding_max_retry_backoff: Cap for a single backoff sleep, in seconds.
        cache_size: Embedding LRU cache size; 0 disables caching.
        collection_name: ChromaDB collection name.
        persist_directory: Optional directory for persistent ChromaDB storage.
        recursive: Whether directory ingestion traverses subdirectories.
        dlq_path: Optional JSONL dead letter queue path; ``None`` disables it.
        loader_options: Extra keyword arguments for loader constructors.
        retrieval_top_k: Default number of chunks returned by a retriever.
        score_threshold: Optional minimum similarity score (higher is better).
        max_query_tokens: Optional query token cap before embedding.
        expansion_map: Optional term/phrase expansions applied to queries.
        retrieval_strategy: ``dense`` (default) or ``hybrid`` (BM25 + dense).
        hybrid_dense_weight: Weight for normalized dense scores in hybrid mode.
        hybrid_sparse_weight: Weight for normalized BM25 scores in hybrid mode.
        hybrid_candidate_multiplier: Candidate depth relative to ``top_k``.
        enable_reranking: Whether to rerank deduplicated candidates (10.2).
        reranker_model: Cross-encoder model name used for reranking.
        reranker_candidate_multiplier: Rerank candidate depth relative to ``top_k``.
        reranker_batch_size: Query/chunk pairs per cross-encoder batch.
        enable_multi_query: Whether to retrieve and fuse query variants (10.3).
        multi_query_max_variants: Variants per query, including the original.
        multi_query_candidate_multiplier: Per-variant depth relative to ``top_k``.
        multi_query_cache_size: Rewrite LRU cache size; 0 disables caching.
        query_rewrites: Phrase alternatives used by the rule-based rewriter.
        generation: Nested LLM settings (step 7.1). Kept as a plain mapping so
            one YAML file can carry both pipeline and generation settings;
            ``OllamaConfig.from_mapping`` validates it.
    """

    chunker: str = "fixed"
    chunk_size: int = 500
    overlap: int = 50
    length_unit: str = "char"
    parent_chunk_size: int = 2000
    parent_candidate_multiplier: int = 2
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_batch_size: int = 32
    embedding_max_retries: int = 3
    embedding_retry_backoff: float = 0.5
    embedding_max_retry_backoff: float = 8.0
    cache_size: int = 1024
    collection_name: str = "airag_chunks"
    persist_directory: str | None = None
    recursive: bool = True
    dlq_path: str | None = None
    loader_options: dict[str, Any] = field(default_factory=dict)
    retrieval_top_k: int = 5
    score_threshold: float | None = None
    max_query_tokens: int | None = None
    expansion_map: dict[str, str] = field(default_factory=dict)
    retrieval_strategy: str = "dense"
    hybrid_dense_weight: float = 0.7
    hybrid_sparse_weight: float = 0.3
    hybrid_candidate_multiplier: int = 3
    enable_reranking: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_candidate_multiplier: int = 3
    reranker_batch_size: int = 32
    enable_multi_query: bool = False
    multi_query_max_variants: int = 3
    multi_query_candidate_multiplier: int = 2
    multi_query_cache_size: int = 256
    query_rewrites: dict[str, list[str]] = field(default_factory=dict)
    generation: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ``ValidationError`` when any setting is invalid."""
        if self.chunker not in VALID_CHUNKERS:
            raise ValidationError(
                f"chunker must be one of {', '.join(VALID_CHUNKERS)}, got {self.chunker!r}"
            )
        if self.chunk_size <= 0:
            raise ValidationError("chunk_size must be greater than zero")
        if self.overlap < 0 or self.overlap >= self.chunk_size:
            raise ValidationError(
                "overlap must be non-negative and smaller than chunk_size"
            )
        if self.length_unit not in VALID_LENGTH_UNITS:
            raise ValidationError(
                f"length_unit must be 'char' or 'token', got {self.length_unit!r}"
            )
        if (
            isinstance(self.parent_chunk_size, bool)
            or not isinstance(self.parent_chunk_size, int)
            or self.parent_chunk_size <= 0
        ):
            raise ValidationError("parent_chunk_size must be a positive integer")
        if self.chunker == "parent_child" and self.parent_chunk_size <= self.chunk_size:
            raise ValidationError(
                "parent_chunk_size must be greater than chunk_size "
                "for parent_child chunking"
            )
        if (
            isinstance(self.parent_candidate_multiplier, bool)
            or not isinstance(self.parent_candidate_multiplier, int)
            or self.parent_candidate_multiplier <= 0
        ):
            raise ValidationError(
                "parent_candidate_multiplier must be a positive integer"
            )
        if self.embedding_batch_size <= 0:
            raise ValidationError("embedding_batch_size must be greater than zero")
        if (
            isinstance(self.embedding_max_retries, bool)
            or not isinstance(self.embedding_max_retries, int)
            or self.embedding_max_retries < 0
        ):
            raise ValidationError(
                "embedding_max_retries must be a non-negative integer"
            )
        for name, value in (
            ("embedding_retry_backoff", self.embedding_retry_backoff),
            ("embedding_max_retry_backoff", self.embedding_max_retry_backoff),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValidationError(
                    f"{name} must be a finite non-negative number"
                )
        if self.cache_size < 0:
            raise ValidationError("cache_size must be non-negative")
        if self.dlq_path is not None and not isinstance(self.dlq_path, str):
            raise ValidationError("dlq_path must be a string or null")
        if not isinstance(self.loader_options, dict):
            raise ValidationError("loader_options must be a mapping")
        if any(not isinstance(key, str) for key in self.loader_options):
            raise ValidationError("loader_options keys must be strings")
        if (
            isinstance(self.retrieval_top_k, bool)
            or not isinstance(self.retrieval_top_k, int)
            or self.retrieval_top_k <= 0
        ):
            raise ValidationError("retrieval_top_k must be a positive integer")
        if self.score_threshold is not None:
            if not isinstance(self.score_threshold, (int, float)) or isinstance(
                self.score_threshold, bool
            ):
                raise ValidationError("score_threshold must be a number or null")
            if not math.isfinite(self.score_threshold):
                raise ValidationError("score_threshold must be finite")
        if self.max_query_tokens is not None and (
            isinstance(self.max_query_tokens, bool)
            or not isinstance(self.max_query_tokens, int)
            or self.max_query_tokens <= 0
        ):
            raise ValidationError("max_query_tokens must be a positive integer or null")
        if not isinstance(self.expansion_map, dict):
            raise ValidationError("expansion_map must be a mapping")
        if any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in self.expansion_map.items()
        ):
            raise ValidationError("expansion_map keys and values must be strings")
        if self.retrieval_strategy not in VALID_RETRIEVAL_STRATEGIES:
            raise ValidationError(
                "retrieval_strategy must be one of "
                f"{', '.join(VALID_RETRIEVAL_STRATEGIES)}, "
                f"got {self.retrieval_strategy!r}"
            )
        for name, value in (
            ("hybrid_dense_weight", self.hybrid_dense_weight),
            ("hybrid_sparse_weight", self.hybrid_sparse_weight),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValidationError(
                    f"{name} must be a finite non-negative number"
                )
        if self.hybrid_dense_weight + self.hybrid_sparse_weight <= 0:
            raise ValidationError(
                "hybrid_dense_weight and hybrid_sparse_weight must not both be zero"
            )
        if (
            isinstance(self.hybrid_candidate_multiplier, bool)
            or not isinstance(self.hybrid_candidate_multiplier, int)
            or self.hybrid_candidate_multiplier <= 0
        ):
            raise ValidationError(
                "hybrid_candidate_multiplier must be a positive integer"
            )
        if not isinstance(self.enable_reranking, bool):
            raise ValidationError("enable_reranking must be a boolean")
        if (
            not isinstance(self.reranker_model, str)
            or not self.reranker_model.strip()
        ):
            raise ValidationError("reranker_model must be a non-empty string")
        for name, value in (
            ("reranker_candidate_multiplier", self.reranker_candidate_multiplier),
            ("reranker_batch_size", self.reranker_batch_size),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValidationError(f"{name} must be a positive integer")
        if not isinstance(self.enable_multi_query, bool):
            raise ValidationError("enable_multi_query must be a boolean")
        for name, value in (
            ("multi_query_max_variants", self.multi_query_max_variants),
            (
                "multi_query_candidate_multiplier",
                self.multi_query_candidate_multiplier,
            ),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValidationError(f"{name} must be a positive integer")
        if (
            isinstance(self.multi_query_cache_size, bool)
            or not isinstance(self.multi_query_cache_size, int)
            or self.multi_query_cache_size < 0
        ):
            raise ValidationError(
                "multi_query_cache_size must be a non-negative integer"
            )
        if not isinstance(self.query_rewrites, dict):
            raise ValidationError("query_rewrites must be a mapping")
        for source, targets in self.query_rewrites.items():
            if not isinstance(source, str) or not source.strip():
                raise ValidationError(
                    "query_rewrites keys must be non-empty strings"
                )
            if isinstance(targets, (str, bytes)) or not isinstance(
                targets, (list, tuple)
            ):
                raise ValidationError(
                    "query_rewrites values must be lists of strings"
                )
            if not targets:
                raise ValidationError(
                    "query_rewrites values must not be empty"
                )
            if any(
                not isinstance(target, str) or not target.strip()
                for target in targets
            ):
                raise ValidationError(
                    "query_rewrites values must be non-empty strings"
                )
        if not isinstance(self.generation, dict):
            raise ValidationError("generation must be a mapping")
        if any(not isinstance(key, str) for key in self.generation):
            raise ValidationError("generation keys must be strings")

    @classmethod
    def from_settings(cls, settings: Any | None = None) -> IngestionConfig:
        """Build pipeline config defaults from application settings.

        Environment settings are the first layer; a YAML/JSON config file and
        CLI flags override them (see :func:`load_config`). This is the only
        bridge between ``Settings`` and ``IngestionConfig``, so env names and
        pipeline field names do not silently diverge.
        """
        if settings is None:
            from src.airag.config import settings as app_settings

            settings = app_settings

        strategy = str(getattr(settings, "chunk_strategy", "fixed")).lower()
        chunker = {"sentence_aware": "sentence"}.get(strategy, strategy)
        return cls(
            chunker=chunker,
            chunk_size=int(getattr(settings, "chunk_size", 500)),
            overlap=int(getattr(settings, "chunk_overlap", 50)),
            parent_chunk_size=int(
                getattr(settings, "parent_chunk_size", 2000)
            ),
            parent_candidate_multiplier=int(
                getattr(settings, "parent_candidate_multiplier", 2)
            ),
            embedding_model=str(
                getattr(settings, "embedding_model", "all-MiniLM-L6-v2")
            ),
            embedding_batch_size=int(
                getattr(settings, "embedding_batch_size", 32)
            ),
            embedding_max_retries=int(
                getattr(settings, "embedding_max_retries", 3)
            ),
            embedding_retry_backoff=float(
                getattr(settings, "embedding_retry_backoff", 0.5)
            ),
            embedding_max_retry_backoff=float(
                getattr(settings, "embedding_max_retry_backoff", 8.0)
            ),
            cache_size=int(getattr(settings, "embedding_cache_size", 1024)),
            collection_name=str(
                getattr(settings, "chroma_collection_name", "airag_chunks")
            ),
            persist_directory=getattr(settings, "chroma_persist_dir", None),
            retrieval_top_k=int(getattr(settings, "top_k", 5)),
            score_threshold=getattr(settings, "similarity_threshold", None),
            max_query_tokens=getattr(settings, "max_query_tokens", None),
            expansion_map=dict(getattr(settings, "query_expansion", {}) or {}),
            retrieval_strategy=getattr(settings, "retrieval_strategy", "dense"),
            hybrid_dense_weight=getattr(settings, "hybrid_dense_weight", 0.7),
            hybrid_sparse_weight=getattr(settings, "hybrid_sparse_weight", 0.3),
            hybrid_candidate_multiplier=getattr(
                settings, "hybrid_candidate_multiplier", 3
            ),
            enable_reranking=getattr(settings, "enable_reranking", False),
            reranker_model=getattr(
                settings,
                "reranker_model",
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
            ),
            reranker_candidate_multiplier=getattr(
                settings, "reranker_candidate_multiplier", 3
            ),
            reranker_batch_size=getattr(settings, "reranker_batch_size", 32),
            enable_multi_query=getattr(settings, "enable_multi_query", False),
            multi_query_max_variants=getattr(
                settings, "multi_query_max_variants", 3
            ),
            multi_query_candidate_multiplier=getattr(
                settings, "multi_query_candidate_multiplier", 2
            ),
            multi_query_cache_size=getattr(
                settings, "multi_query_cache_size", 256
            ),
            query_rewrites=dict(getattr(settings, "query_rewrites", {}) or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict, e.g. for JSON output or round-trip tests."""
        return asdict(self)


def read_config_file(path: str | Path) -> dict[str, Any]:
    """Read a YAML/JSON config file into a mapping (step 7.1 reuse).

    Shared by the pipeline config and the generation config, so both accept the
    same file formats, the same ruamel fallback and the same error messages.
    """
    source = Path(path)
    if not source.is_file():
        raise ValidationError(f"Config file not found: {source}")
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as e:
        raise ValidationError(f"Could not read config file: {e}") from e

    if not text.strip():
        data: Any = {}
    elif source.suffix.lower() == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValidationError(f"Invalid JSON config: {e}") from e
    else:
        try:
            import yaml
        except ImportError as e:
            raise ValidationError("PyYAML is required to read YAML config") from e
        try:
            try:
                data = yaml.safe_load(text) or {}
            except AttributeError:
                # ruamel-backed shim without safe_load (see markdown loader).
                data = yaml.YAML(typ="safe", pure=True).load(text) or {}
        except Exception as e:
            raise ValidationError(f"Invalid YAML config: {e}") from e

    if not isinstance(data, dict):
        raise ValidationError("Config root must be a mapping")
    return data


def load_config(
    path: str | Path | None = None, *, base: IngestionConfig | None = None
) -> IngestionConfig:
    """Load configuration from YAML/JSON over optional ``base`` defaults.

    ``base`` lets callers layer a config file over environment-derived
    defaults while keeping omitted keys from the base. ``None`` returns the
    base (or a fresh default config).
    """
    if path is None:
        return base if base is not None else IngestionConfig()

    data = read_config_file(path)
    merged = (base or IngestionConfig()).to_dict()
    merged.update(data)
    try:
        return IngestionConfig(**merged)
    except TypeError as e:
        raise ValidationError(f"Unknown config key: {e}") from e


def create_components(
    config: IngestionConfig,
    metrics: Any | None = None,
    *,
    embedder: Any | None = None,
    writer: Any | None = None,
) -> tuple[Any, Any]:
    """Build ``(chunker, embedding_pipeline)`` from validated settings.

    ``metrics`` is optional and defaults to a fresh registry inside the
    embedding pipeline. ``embedder`` and ``writer`` are optional injection
    points for tests and deterministic performance benchmarks; otherwise they
    are built from ``config``.
    """
    from src.airag.ingestion.chunking.base import ChunkConfig
    from src.airag.ingestion.chunking.fixed import FixedSizeChunker
    from src.airag.ingestion.chunking.parent_child import ParentChildChunker
    from src.airag.ingestion.chunking.semantic import SemanticChunker
    from src.airag.ingestion.chunking.sentence import SentenceAwareChunker
    from src.airag.ingestion.embedding import EmbeddingService
    from src.airag.ingestion.metrics import MetricsRegistry
    from src.airag.ingestion.pipeline import EmbeddingPipeline
    from src.airag.ingestion.vector_store import VectorStoreWriter

    chunk_config = ChunkConfig(
        chunk_size=config.chunk_size,
        overlap=config.overlap,
        length_unit=cast(Any, config.length_unit),
    )
    resolved_embedder = embedder
    if resolved_embedder is None:
        resolved_embedder = EmbeddingService(
            model_name=config.embedding_model,
            batch_size=config.embedding_batch_size,
            cache_size=config.cache_size,
            max_retries=config.embedding_max_retries,
            retry_backoff=config.embedding_retry_backoff,
            max_retry_backoff=config.embedding_max_retry_backoff,
        )
    if config.chunker == "fixed":
        chunker: Any = FixedSizeChunker(chunk_config)
    elif config.chunker == "sentence":
        chunker = SentenceAwareChunker(chunk_config)
    elif config.chunker == "parent_child":
        chunker = ParentChildChunker(
            chunk_config,
            parent_chunk_size=config.parent_chunk_size,
        )
    else:
        chunker = SemanticChunker(chunk_config, embedder=resolved_embedder)

    resolved_writer = writer
    if resolved_writer is None:
        resolved_writer = VectorStoreWriter(
            collection_name=config.collection_name,
            persist_directory=config.persist_directory,
        )
    return chunker, EmbeddingPipeline(
        resolved_embedder,
        resolved_writer,
        metrics if metrics is not None else MetricsRegistry(),
    )
