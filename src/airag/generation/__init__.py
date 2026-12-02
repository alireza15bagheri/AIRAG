"""Generation package: grounded answers from retrieved context (Phase 7)."""

from __future__ import annotations

from src.airag.generation.client import (
    GenerationResult,
    OllamaClient,
    StreamChunk,
    default_chat_fn,
)
from src.airag.generation.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT,
    OllamaConfig,
    load_generation_config,
)
from src.airag.generation.factory import create_ollama_client

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DEFAULT_TIMEOUT",
    "GenerationResult",
    "OllamaClient",
    "OllamaConfig",
    "StreamChunk",
    "create_ollama_client",
    "default_chat_fn",
    "load_generation_config",
]
