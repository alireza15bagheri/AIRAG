"""
Custom exceptions for the ingestion pipeline (step 2.6.1, finalized).

Hierarchy::

    Exception
      └── IngestionError
          ├── LoadError (source_path, cause)
          │     └── UnsupportedFormatError
          ├── ChunkError
          ├── EmbeddingError
          ├── ValidationError
          ├── VectorStoreError
          ├── PipelineError
          ├── GenerationError (model, cause)          # step 7.1
          │     ├── LLMConnectionError (endpoint)
          │     ├── LLMTimeoutError
          │     └── LLMResponseError (status_code)
          ├── BackupError                            # step 11.4
          └── UnsupportedModeError (mode)

Design notes:
    - ``factory.py`` registration errors stay ``TypeError``/``ValueError``
      because they are programming errors, not pipeline failures.
    - Chunkers keep raising ``ChunkError`` for tokenization/embedding failures
      inside their own stage; the standalone ``EmbeddingService`` raises
      ``EmbeddingError``. Both remain subclasses of ``IngestionError``.
    - HTTP status mapping is deferred to the Phase 8 API boundary, where the
      semantics of each error can be decided with the endpoints.
    - Step 7.1 added the generation family (``GenerationError`` and its
      children) under ``IngestionError`` so the API boundary has one root to
      catch; ``LLMTimeoutError``/``LLMConnectionError`` are the retryable ones.
"""

from __future__ import annotations


class IngestionError(Exception):
    """Base exception for all ingestion-related errors."""

    pass


class LoadError(IngestionError):
    """
    Raised when a document fails to load.

    Attributes:
        source_path: Path to the file that failed to load.
        cause: The original exception that caused this error.
    """

    def __init__(
        self,
        message: str,
        source_path: str | None = None,
        cause: Exception | None = None,
    ) -> None:
        if source_path:
            message = f"{message} (source: {source_path})"
        super().__init__(message)
        self.source_path = source_path
        self.cause = cause


class UnsupportedFormatError(LoadError):
    """Raised when no loader is registered for a file's extension."""

    pass


class ChunkError(IngestionError):
    """Raised when document chunking or tokenization fails."""

    pass


class EmbeddingError(IngestionError):
    """Raised when embedding generation fails."""

    pass


class ValidationError(IngestionError):
    """Raised when configuration or document validation fails."""

    pass


class VectorStoreError(IngestionError):
    """Raised when ChromaDB collection access, lookup or upsert fails."""

    pass


class PipelineError(IngestionError):
    """Raised when pipeline orchestration itself fails."""

    pass


class GenerationError(IngestionError):
    """Base exception for LLM generation failures (step 7.1).

    Attributes:
        model: Model name that was requested, when known.
        cause: The original exception that caused this error, if any.
    """

    def __init__(
        self,
        message: str,
        model: str | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.model = model
        self.cause = cause


class LLMConnectionError(GenerationError):
    """Raised when the Ollama endpoint cannot be reached.

    Attributes:
        endpoint: Base URL that was attempted.
    """

    def __init__(
        self,
        message: str,
        *,
        model: str | None = None,
        endpoint: str | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message, model=model, cause=cause)
        self.endpoint = endpoint


class LLMTimeoutError(GenerationError):
    """Raised when an LLM request exceeds its configured timeout (retryable)."""


class LLMResponseError(GenerationError):
    """Raised when the LLM returns an error status or an unusable payload.

    Attributes:
        status_code: HTTP/gRPC status reported by the provider, when known.
    """

    def __init__(
        self,
        message: str,
        *,
        model: str | None = None,
        status_code: int | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message, model=model, cause=cause)
        self.status_code = status_code


class UnsupportedModeError(IngestionError):
    """Raised when an unknown generation mode (``generate``/``chat``) is used."""

    pass


class BackupError(IngestionError):
    """Raised when a backup or restore bundle is invalid or unsafe (step 11.4)."""

    pass


__all__ = [
    "IngestionError",
    "LoadError",
    "UnsupportedFormatError",
    "ChunkError",
    "EmbeddingError",
    "ValidationError",
    "VectorStoreError",
    "PipelineError",
    "GenerationError",
    "LLMConnectionError",
    "LLMTimeoutError",
    "LLMResponseError",
    "UnsupportedModeError",
    "BackupError",
]
