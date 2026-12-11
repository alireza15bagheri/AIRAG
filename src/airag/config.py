"""Application configuration using Pydantic Settings.

``Settings`` provides environment-level (``.env``/process) defaults. Pipeline
configuration is owned by :class:`src.airag.ingestion.config.IngestionConfig`
and LLM configuration by :class:`src.airag.generation.config.OllamaConfig`;
their ``from_settings()`` classmethods are the only bridges between the layers.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "AIRAG"
    debug: bool = True
    log_level: str = "INFO"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000

    # Document processing
    allowed_extensions: list[str] = ["pdf", "docx", "md", "txt"]
    max_file_size_mb: int = 50
    upload_dir: str = "./data/uploads"
    # Optional JSONL dead letter queue shared by the CLI and the API.
    dlq_path: str | None = None

    # Chunking
    chunk_size: int = 500
    chunk_overlap: int = 50
    chunk_strategy: str = "sentence_aware"
    # Parent-child chunking (step 10.4); parent_chunk_size must exceed
    # chunk_size when chunk_strategy is parent_child.
    parent_chunk_size: int = 2000
    parent_candidate_multiplier: int = 2

    # Embeddings
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 32

    # Vector DB
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "documents"
    chroma_distance_function: str = "cosine"

    # Retrieval
    top_k: int = 5
    similarity_threshold: float = 0.7
    max_query_tokens: int | None = None
    query_expansion: dict[str, str] = {}
    # Hybrid retrieval (step 10.1); dense remains the default.
    retrieval_strategy: str = "dense"
    hybrid_dense_weight: float = 0.7
    hybrid_sparse_weight: float = 0.3
    hybrid_candidate_multiplier: int = 3
    # Cross-encoder reranking (step 10.2); disabled by default.
    enable_reranking: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_candidate_multiplier: int = 3
    reranker_batch_size: int = 32
    # Multi-query expansion (step 10.3); disabled by default.
    enable_multi_query: bool = False
    multi_query_max_variants: int = 3
    multi_query_candidate_multiplier: int = 2
    multi_query_cache_size: int = 256
    query_rewrites: dict[str, list[str]] = {}

    # LLM (Ollama) - bridged by OllamaConfig.from_settings() (step 7.1)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_temperature: float = 0.1
    ollama_top_p: float = 0.9
    ollama_num_predict: int | None = None
    ollama_timeout: float = 120.0
    ollama_max_retries: int = 2
    ollama_retry_backoff: float = 0.5
    ollama_max_retry_backoff: float = 8.0
    ollama_mode: str = "generate"
    ollama_keep_alive: float | str | None = None

    # Generation
    max_context_tokens: int = 4000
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


# Singleton instance - import this everywhere
settings = Settings()
