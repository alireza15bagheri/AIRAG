"""
Configured generation client construction (step 7.1).

``create_ollama_client`` mirrors ``create_retriever`` (step 6.5): settings come
from an ``OllamaConfig``, a config file, or application settings, and callers
(tests, the future API) can inject the provider callable and sleep function so
nothing needs a running Ollama process.
"""

from __future__ import annotations

from typing import Any

from src.airag.generation.client import ChatFn, OllamaClient, SleepFn
from src.airag.generation.config import OllamaConfig, load_generation_config


def create_ollama_client(
    config: OllamaConfig | str | Any | None = None,
    *,
    chat_fn: ChatFn | None = None,
    sleep: SleepFn | None = None,
    base: OllamaConfig | None = None,
) -> OllamaClient:
    """Build an ``OllamaClient`` from config, a config file or app settings.

    Args:
        config: An ``OllamaConfig``, a YAML/JSON config path, or ``None`` to use
            ``OllamaConfig.from_settings()``.
        chat_fn: Optional provider callable replacing ``ollama.AsyncClient.chat``.
        sleep: Optional async sleep used between retries.
        base: Optional base config for file loading.

    Returns:
        A ready-to-use client; the real HTTP client is created on first call.
    """
    resolved: OllamaConfig
    if isinstance(config, OllamaConfig):
        resolved = config
    elif config is None:
        resolved = base if base is not None else OllamaConfig.from_settings()
    else:
        resolved = load_generation_config(config, base=base)
    return OllamaClient(resolved, chat_fn=chat_fn, sleep=sleep)


__all__ = ["create_ollama_client"]
