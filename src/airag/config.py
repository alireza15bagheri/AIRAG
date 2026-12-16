"""Application configuration using Pydantic Settings.

``Settings`` provides environment-level (``.env``/process) defaults and
validates every field when the process starts. Pipeline configuration is owned
by :class:`src.airag.ingestion.config.IngestionConfig` and LLM configuration by
:class:`src.airag.generation.config.OllamaConfig`; their ``from_settings()``
classmethods are the only bridges between the layers.
"""

from __future__ import annotations

import json
from typing import Annotated, Any
from urllib.parse import urlparse

from pydantic import BeforeValidator, Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

APP_ENVIRONMENTS = ("development", "test", "staging", "production")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
CHUNK_STRATEGIES = ("fixed", "sentence", "sentence_aware", "semantic", "parent_child")
RETRIEVAL_STRATEGIES = ("dense", "hybrid")
DISTANCE_FUNCTIONS = ("cosine", "l2", "ip")
OLLAMA_MODES = ("generate", "chat")


def _reject_boolean(value: Any) -> Any:
    """Reject booleans where a number is expected (``bool`` is an ``int``)."""
    if isinstance(value, bool):
        raise ValueError("must be a number or integer, not a boolean")
    return value


def _normalize_choice(value: Any, field: str, allowed: tuple[str, ...], *, upper: bool) -> str:
    """Normalize a string choice and reject values outside ``allowed``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be one of {', '.join(allowed)}")
    normalized = value.strip().upper() if upper else value.strip().lower()
    if normalized not in allowed:
        raise ValueError(f"{field} must be one of {', '.join(allowed)}, got {value!r}")
    return normalized


PositiveInt = Annotated[int, BeforeValidator(_reject_boolean), Field(gt=0)]
NonNegativeInt = Annotated[int, BeforeValidator(_reject_boolean), Field(ge=0)]
PortNumber = Annotated[int, BeforeValidator(_reject_boolean), Field(ge=1, le=65535)]
PositiveFloat = Annotated[
    float, BeforeValidator(_reject_boolean), Field(gt=0.0, allow_inf_nan=False)
]
NonNegativeFloat = Annotated[
    float, BeforeValidator(_reject_boolean), Field(ge=0.0, allow_inf_nan=False)
]
UnitInterval = Annotated[
    float, BeforeValidator(_reject_boolean), Field(ge=0.0, le=1.0, allow_inf_nan=False)
]
Probability = Annotated[
    float, BeforeValidator(_reject_boolean), Field(gt=0.0, le=1.0, allow_inf_nan=False)
]
Temperature = Annotated[
    float, BeforeValidator(_reject_boolean), Field(ge=0.0, le=2.0, allow_inf_nan=False)
]


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Values are validated at import time, so a bad ``.env`` or process variable
    stops the API instead of surfacing on the first request. Complex values
    (lists and dictionaries) use JSON syntax in ``.env`` files, as required by
    ``pydantic-settings``.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "AIRAG"
    app_env: str = "development"
    debug: bool = True
    log_level: str = "INFO"

    # Server
    host: str = "0.0.0.0"
    port: PortNumber = 8000

    # API security (step 11.3). When set, every endpoint except /healthz and
    # /readyz requires this key; production refuses to start without one.
    api_key: str | None = None
    rate_limit_enabled: bool = True
    rate_limit_requests: PositiveInt = 120
    rate_limit_window_seconds: PositiveInt = 60

    # Document processing
    # NoDecode keeps the raw string so the validator can accept both JSON
    # arrays and comma-separated values from .env files.
    allowed_extensions: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["pdf", "docx", "md", "txt"]
    )
    max_file_size_mb: PositiveInt = 50
    upload_dir: str = "./data/uploads"
    # Optional JSONL dead letter queue shared by the CLI and the API.
    dlq_path: str | None = None

    # Chunking
    chunk_size: PositiveInt = 500
    chunk_overlap: NonNegativeInt = 50
    chunk_strategy: str = "sentence_aware"
    # Parent-child chunking (step 10.4); parent_chunk_size must exceed
    # chunk_size when chunk_strategy is parent_child.
    parent_chunk_size: PositiveInt = 2000
    parent_candidate_multiplier: PositiveInt = 2

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    embedding_batch_size: PositiveInt = 32
    # Embedding LRU cache entries (step 11.5); 0 disables caching.
    embedding_cache_size: NonNegativeInt = 1024
    # Retries for embedding calls (step 11.4); bounded exponential backoff.
    embedding_max_retries: NonNegativeInt = 3
    embedding_retry_backoff: NonNegativeFloat = 0.5
    embedding_max_retry_backoff: NonNegativeFloat = 8.0

    # Vector DB
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "documents"
    chroma_distance_function: str = "cosine"

    # Retrieval
    top_k: PositiveInt = 5
    similarity_threshold: UnitInterval = 0.7
    max_query_tokens: PositiveInt | None = None
    query_expansion: dict[str, str] = {}
    # Hybrid retrieval (step 10.1); dense remains the default.
    retrieval_strategy: str = "dense"
    hybrid_dense_weight: NonNegativeFloat = 0.7
    hybrid_sparse_weight: NonNegativeFloat = 0.3
    hybrid_candidate_multiplier: PositiveInt = 3
    # Cross-encoder reranking (step 10.2); disabled by default.
    enable_reranking: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_candidate_multiplier: PositiveInt = 3
    reranker_batch_size: PositiveInt = 32
    # Multi-query expansion (step 10.3); disabled by default.
    enable_multi_query: bool = False
    multi_query_max_variants: PositiveInt = 3
    multi_query_candidate_multiplier: PositiveInt = 2
    multi_query_cache_size: NonNegativeInt = 256
    query_rewrites: dict[str, list[str]] = {}

    # LLM (Ollama) - bridged by OllamaConfig.from_settings() (step 7.1)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_temperature: Temperature = 0.1
    ollama_top_p: Probability = 0.9
    ollama_num_predict: PositiveInt | None = None
    ollama_timeout: PositiveFloat = 120.0
    ollama_max_retries: NonNegativeInt = 2
    ollama_retry_backoff: NonNegativeFloat = 0.5
    ollama_max_retry_backoff: NonNegativeFloat = 8.0
    ollama_mode: str = "generate"
    ollama_keep_alive: float | str | None = None

    # Generation
    max_context_tokens: PositiveInt = 4000
    # Keep in sync with generation.prompts.DEFAULT_SYSTEM_PROMPT (step 7.2).
    system_prompt: str = (
        "You are a retrieval-augmented assistant. Answer the question using ONLY "
        "the provided context. Do not use outside knowledge or assumptions. "
        "If the context does not contain enough information, reply exactly: "
        '"I don\'t know based on the provided context." '
        "Cite every factual claim using the format [source, page], omitting the "
        "page when it is unknown. Only cite sources present in the context; never "
        "invent sources or citations."
    )
    enable_streaming: bool = True

    @field_validator(
        "app_name",
        "host",
        "upload_dir",
        "chroma_persist_dir",
        "chroma_collection_name",
        "embedding_model",
        "reranker_model",
        "ollama_model",
        mode="before",
    )
    @classmethod
    def _require_non_empty_string(cls, value: Any, info: ValidationInfo) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{info.field_name} must be a non-empty string")
        return value.strip()

    @field_validator("system_prompt", mode="before")
    @classmethod
    def _require_system_prompt(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("system_prompt must be a non-empty string")
        return value

    @field_validator("dlq_path", mode="before")
    @classmethod
    def _validate_dlq_path(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("dlq_path must be a non-empty string or null")
        return value.strip()

    @field_validator("api_key", mode="before")
    @classmethod
    def _validate_api_key(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("api_key must be a non-empty string or null")
        key = value.strip()
        if any(ord(char) <= 32 or ord(char) == 127 for char in key):
            raise ValueError("api_key must not contain whitespace or control characters")
        return key

    @field_validator("app_env", mode="before")
    @classmethod
    def _validate_app_env(cls, value: Any) -> str:
        return _normalize_choice(value, "app_env", APP_ENVIRONMENTS, upper=False)

    @field_validator("log_level", mode="before")
    @classmethod
    def _validate_log_level(cls, value: Any) -> str:
        return _normalize_choice(value, "log_level", LOG_LEVELS, upper=True)

    @field_validator("chunk_strategy", mode="before")
    @classmethod
    def _validate_chunk_strategy(cls, value: Any) -> str:
        return _normalize_choice(value, "chunk_strategy", CHUNK_STRATEGIES, upper=False)

    @field_validator("retrieval_strategy", mode="before")
    @classmethod
    def _validate_retrieval_strategy(cls, value: Any) -> str:
        return _normalize_choice(
            value, "retrieval_strategy", RETRIEVAL_STRATEGIES, upper=False
        )

    @field_validator("chroma_distance_function", mode="before")
    @classmethod
    def _validate_distance_function(cls, value: Any) -> str:
        return _normalize_choice(
            value, "chroma_distance_function", DISTANCE_FUNCTIONS, upper=False
        )

    @field_validator("ollama_mode", mode="before")
    @classmethod
    def _validate_ollama_mode(cls, value: Any) -> str:
        return _normalize_choice(value, "ollama_mode", OLLAMA_MODES, upper=False)

    @field_validator("embedding_device", mode="before")
    @classmethod
    def _normalize_embedding_device(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("embedding_device must be a non-empty string")
        return value.strip().lower()

    @field_validator("allowed_extensions", mode="before")
    @classmethod
    def _parse_allowed_extensions(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                raise ValueError("allowed_extensions must be a non-empty list of extensions")
            if raw.startswith("["):
                try:
                    value = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "allowed_extensions must be a JSON array or comma-separated list"
                    ) from exc
            else:
                value = raw.split(",")
        if not isinstance(value, (list, tuple)):
            raise ValueError("allowed_extensions must be a non-empty list of extensions")

        extensions: list[str] = []
        for extension in value:
            if not isinstance(extension, str) or not extension.strip():
                raise ValueError("allowed_extensions must contain non-empty strings")
            normalized = extension.strip().lower().lstrip(".")
            if not normalized:
                raise ValueError("allowed_extensions must contain non-empty strings")
            if normalized not in extensions:
                extensions.append(normalized)
        if not extensions:
            raise ValueError("allowed_extensions must be a non-empty list of extensions")
        return extensions

    @field_validator("query_expansion")
    @classmethod
    def _validate_query_expansion(cls, value: dict[str, str]) -> dict[str, str]:
        for key, item in value.items():
            if not key.strip() or not item.strip():
                raise ValueError(
                    "query_expansion keys and values must be non-empty strings"
                )
        return value

    @field_validator("query_rewrites")
    @classmethod
    def _validate_query_rewrites(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        for source, targets in value.items():
            if not source.strip():
                raise ValueError("query_rewrites keys must be non-empty strings")
            if not targets:
                raise ValueError("query_rewrites values must not be empty")
            if any(not target.strip() for target in targets):
                raise ValueError("query_rewrites values must be non-empty strings")
        return value

    @field_validator("ollama_base_url", mode="before")
    @classmethod
    def _validate_ollama_base_url(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("ollama_base_url must be an http:// or https:// URL")
        candidate = value.strip()
        parsed = urlparse(candidate)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("ollama_base_url must be an http:// or https:// URL")
        return candidate

    @field_validator("ollama_keep_alive", mode="before")
    @classmethod
    def _validate_keep_alive(cls, value: Any) -> float | str | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("ollama_keep_alive must be a number, string or null")
        if isinstance(value, str):
            if not value.strip():
                raise ValueError(
                    "ollama_keep_alive must be a non-empty string, number or null"
                )
            return value.strip()
        if isinstance(value, (int, float)):
            return float(value)
        raise ValueError("ollama_keep_alive must be a number, string or null")

    @model_validator(mode="after")
    def _validate_runtime_combinations(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.chunk_strategy == "parent_child" and self.parent_chunk_size <= self.chunk_size:
            raise ValueError(
                "parent_chunk_size must be greater than chunk_size for parent_child chunking"
            )
        if self.hybrid_dense_weight + self.hybrid_sparse_weight <= 0:
            raise ValueError(
                "hybrid_dense_weight and hybrid_sparse_weight must not both be zero"
            )
        if self.app_env == "production" and self.debug:
            raise ValueError("debug must be false when app_env is production")
        if self.app_env == "production":
            if not self.api_key:
                raise ValueError("api_key is required when app_env is production")
            if len(self.api_key) < 16:
                raise ValueError(
                    "api_key must be at least 16 characters when app_env is production"
                )
        return self


# Singleton instance - import this everywhere
settings = Settings()

__all__ = ["APP_ENVIRONMENTS", "Settings", "settings"]
