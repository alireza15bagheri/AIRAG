"""
Async Ollama client (step 7.1).

``OllamaClient`` is a thin, typed wrapper over the official ``ollama`` async
client: model name, endpoint, sampling options and timeouts come from
``OllamaConfig``, transient failures are retried with exponential backoff, and
every provider failure is translated into the Stage A exception hierarchy
(``LLMConnectionError``, ``LLMTimeoutError``, ``LLMResponseError``).

The provider callable is injectable (``chat_fn``), so tests and the future API
can run without an Ollama process or network access.

Supported calls:
    * ``generate``      - single-prompt completion, returns the answer text.
    * ``chat``          - role-based messages, returns the answer text.
    * ``chat_stream``   - incremental ``StreamChunk`` objects.
    * ``complete``      - dispatch to ``generate`` or ``chat`` via ``mode``.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from src.airag.generation.config import OllamaConfig
from src.airag.ingestion.exceptions import (
    GenerationError,
    LLMConnectionError,
    LLMResponseError,
    LLMTimeoutError,
    UnsupportedModeError,
    ValidationError,
)

logger = logging.getLogger(__name__)

ChatFn = Callable[..., Awaitable[Any]]
SleepFn = Callable[[float], Awaitable[None]]

#: Connection-level errors that always mean "endpoint unreachable".
_CONNECTION_ERRORS: tuple[type[BaseException], ...] = (ConnectionError, OSError)

#: 4xx codes that are transient in practice and therefore retried.
_RETRYABLE_STATUS = frozenset({408, 429})


@dataclass(frozen=True, slots=True)
class StreamChunk:
    """One incremental piece of a streamed answer.

    Attributes:
        content: Newly generated text (may be empty for the final chunk).
        done: Whether the provider signalled completion.
        model: Model name reported by the provider.
    """

    content: str = ""
    done: bool = False
    model: str | None = None


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """A completed (non-streamed) answer plus token accounting.

    Attributes:
        text: Generated answer text.
        model: Model name reported by the provider.
        prompt_tokens: Prompt token count, when the provider reports it.
        completion_tokens: Generated token count, when reported.
        done_reason: Why generation stopped (``stop``, ``length``, ...).
        latency_ms: Wall-clock time spent on the successful attempt.
    """

    text: str
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    done_reason: str | None = None
    latency_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view for the future API layer."""
        return {
            "text": self.text,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "done_reason": self.done_reason,
            "latency_ms": self.latency_ms,
        }


def default_chat_fn(config: OllamaConfig) -> ChatFn | None:
    """Build the real ``ollama.AsyncClient.chat`` callable, or ``None``.

    Returns ``None`` when the ``ollama`` package is missing; the client then
    fails with a typed ``LLMConnectionError`` instead of an ``ImportError``.
    """
    try:
        from ollama import AsyncClient
    except ImportError:  # pragma: no cover - ollama is a declared dependency
        return None
    client = AsyncClient(host=config.base_url, timeout=config.timeout)
    return client.chat


class OllamaClient:
    """Async, retrying, typed wrapper around an Ollama chat completion call."""

    def __init__(
        self,
        config: OllamaConfig | None = None,
        *,
        chat_fn: ChatFn | None = None,
        sleep: SleepFn | None = None,
    ) -> None:
        """Initialize the client.

        Args:
            config: Client settings; defaults to ``OllamaConfig()``.
            chat_fn: Provider callable with ``ollama``'s ``chat`` signature.
                ``None`` lazily loads ``ollama.AsyncClient``.
            sleep: Async sleep function used between retries (injected by tests).

        Raises:
            ValidationError: If ``config`` is invalid (it validates itself).
        """
        self.config = config if config is not None else OllamaConfig()
        self.mode = self.config.mode
        self._chat_fn = chat_fn
        self._sleep = sleep if sleep is not None else asyncio.sleep

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    @property
    def model(self) -> str:
        """Configured model tag."""
        return self.config.model

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> GenerationResult:
        """Run a single-prompt completion and return the answer text.

        Args:
            prompt: User prompt (normally the assembled context + question).
            system: Optional system instruction.
            options: Extra Ollama options merged over the configured sampling.

        Returns:
            The completed ``GenerationResult``.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValidationError("prompt must be a non-empty string")

        call = {
            "model": self.config.model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": self._resolve_options(options),
        }
        call = self._with_keep_alive(call)
        return await self._request(call, text_key="response", operation="generate")

    async def chat(
        self,
        messages: Sequence[dict[str, Any] | Any],
        *,
        options: dict[str, Any] | None = None,
    ) -> GenerationResult:
        """Run a role-based chat completion and return the answer text.

        Args:
            messages: Chat messages, typically ``{"role", "content"}`` dicts.
            options: Extra Ollama options merged over the configured sampling.

        Returns:
            The completed ``GenerationResult``.
        """
        call = {
            "model": self.config.model,
            "messages": self._validate_messages(messages),
            "stream": False,
            "options": self._resolve_options(options),
        }
        call = self._with_keep_alive(call)
        return await self._request(call, text_key="message", operation="chat")

    async def chat_stream(
        self,
        messages: Sequence[dict[str, Any] | Any],
        *,
        options: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a chat completion, yielding incremental ``StreamChunk`` objects.

        Retries apply only until the first chunk is received; once the stream
        has started, a failure is raised and never replayed (partial answers
        must not be duplicated by callers).
        """
        call = {
            "model": self.config.model,
            "messages": self._validate_messages(messages),
            "stream": True,
            "options": self._resolve_options(options),
        }
        call = self._with_keep_alive(call)

        response = await self._call_with_retry(call, operation="chat_stream")
        # ``ollama`` returns an async iterator for stream=True; plain iterables
        # of chunks are accepted too so fakes stay simple.
        if hasattr(response, "__aiter__"):
            iterator: AsyncIterator[Any] = response.__aiter__()
        else:
            iterator = _AsyncIterableAdapter(response).__aiter__()
        async for item in iterator:
            yield self._to_chunk(item)

    async def complete(
        self,
        prompt_or_messages: str | Sequence[dict[str, Any] | Any],
        *,
        options: dict[str, Any] | None = None,
    ) -> GenerationResult:
        """Dispatch on ``mode``: ``generate`` for text, ``chat`` for messages."""
        if self.mode == "generate":
            if not isinstance(prompt_or_messages, str):
                raise ValidationError(
                    "generate mode expects a prompt string, got messages"
                )
            return await self.generate(prompt_or_messages, options=options)
        if self.mode == "chat":
            if isinstance(prompt_or_messages, str):
                raise ValidationError(
                    "chat mode expects a message list, got a prompt string"
                )
            return await self.chat(prompt_or_messages, options=options)
        raise UnsupportedModeError(
            f"Unsupported generation mode {self.mode!r}; "
            f"use one of {', '.join(('generate', 'chat'))}"
        )

    async def close(self) -> None:
        """Release the underlying HTTP client, if this client owns one."""
        closer = getattr(self._chat_fn, "__self__", None)
        close = getattr(closer, "close", None)
        if close is not None and inspect.iscoroutinefunction(close):
            await close()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _resolve_options(self, overrides: dict[str, Any] | None) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
        }
        if self.config.num_predict is not None:
            options["num_predict"] = self.config.num_predict
        if overrides:
            if not isinstance(overrides, dict):
                raise ValidationError("options must be a mapping")
            options.update(overrides)
        return options

    def _with_keep_alive(self, call: dict[str, Any]) -> dict[str, Any]:
        if self.config.keep_alive is not None:
            call["keep_alive"] = self.config.keep_alive
        return call

    @staticmethod
    def _validate_messages(
        messages: Sequence[dict[str, Any] | Any] | Any,
    ) -> list[Any]:
        if isinstance(messages, (str, bytes)) or not isinstance(
            messages, Sequence
        ):
            raise ValidationError("messages must be a sequence of chat messages")
        items = list(messages)
        if not items:
            raise ValidationError("messages must not be empty")
        return items

    async def _request(
        self, call: dict[str, Any], *, text_key: str, operation: str
    ) -> GenerationResult:
        started = time.perf_counter()
        response = await self._call_with_retry(call, operation=operation)
        latency_ms = (time.perf_counter() - started) * 1000
        text = self._extract_text(response, text_key)
        prompt_tokens = _as_int(_get(response, "prompt_eval_count"))
        completion_tokens = _as_int(_get(response, "eval_count"))
        logger.debug(
            "llm %s ok model=%s chars=%d latency_ms=%.1f",
            operation,
            self.config.model,
            len(text),
            latency_ms,
        )
        return GenerationResult(
            text=text,
            model=_as_str(_get(response, "model")) or self.config.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            done_reason=_as_str(_get(response, "done_reason")),
            latency_ms=latency_ms,
        )

    async def _call_once(self, call: dict[str, Any], *, operation: str) -> Any:
        """Call the provider once, mapping provider errors to typed errors."""
        chat_fn = self._get_chat_fn()
        started = time.perf_counter()
        try:
            response = await chat_fn(**call)
        except asyncio.TimeoutError as e:
            raise LLMTimeoutError(
                f"Ollama {operation} timed out after {self.config.timeout}s",
                model=self.config.model,
                cause=e,
            ) from e
        except _CONNECTION_ERRORS as e:
            raise LLMConnectionError(
                f"Could not reach Ollama at {self.config.base_url}: {e}",
                model=self.config.model,
                endpoint=self.config.base_url,
                cause=e,
            ) from e
        except Exception as e:
            status_code, _retryable = _provider_status(e)
            raise LLMResponseError(
                _response_message(operation, e, status_code),
                model=self.config.model,
                status_code=status_code,
                cause=e,
            ) from e
        logger.debug(
            "ollama %s responded in %.1fms",
            operation,
            (time.perf_counter() - started) * 1000,
        )
        return response

    def _get_chat_fn(self) -> ChatFn:
        if self._chat_fn is None:
            chat_fn = default_chat_fn(self.config)
            if chat_fn is None:  # pragma: no cover - dependency is declared
                raise LLMConnectionError(
                    "The 'ollama' package is required to talk to Ollama",
                    model=self.config.model,
                    endpoint=self.config.base_url,
                )
            self._chat_fn = chat_fn
        return self._chat_fn

    async def _call_with_retry(self, call: dict[str, Any], *, operation: str) -> Any:
        """Call the provider with bounded exponential backoff.

        Retries connection failures, timeouts and HTTP 5xx/408/429 responses;
        everything else (validation, 4xx, unusable payloads) fails immediately.
        """
        attempts = self.config.max_retries + 1
        last_error: GenerationError | None = None
        for attempt in range(attempts):
            try:
                return await self._call_once(call, operation=operation)
            except LLMResponseError as e:
                retryable = e.status_code is not None and (
                    e.status_code in _RETRYABLE_STATUS or e.status_code >= 500
                )
                if not retryable:
                    raise
                last_error = e
            except GenerationError as e:
                last_error = e
            if attempt < attempts - 1:
                delay = min(
                    self.config.retry_backoff * (2**attempt),
                    self.config.max_retry_backoff,
                )
                logger.warning(
                    "ollama %s failed (attempt %d/%d): %s; retrying in %.2fs",
                    operation,
                    attempt + 1,
                    attempts,
                    last_error,
                    delay,
                )
                await self._sleep(delay)
        assert last_error is not None  # the loop assigns before falling through
        logger.error(
            "ollama %s failed after %d attempts: %s", operation, attempts, last_error
        )
        raise last_error

    @staticmethod
    def _extract_text(response: Any, text_key: str) -> str:
        if response is None:
            raise LLMResponseError("Ollama returned an empty response")
        if text_key == "message":
            message = _get(response, "message")
            text = _get(message, "content")
        else:
            text = _get(response, "response")
        if text is None:
            raise LLMResponseError(
                f"Ollama response is missing {text_key!r} content"
            )
        return str(text)

    @staticmethod
    def _to_chunk(item: Any) -> StreamChunk:
        """Map one raw streamed response to ``StreamChunk``."""
        if item is None:
            raise LLMResponseError("Ollama streamed an empty response")
        message = _get(item, "message")
        content = _get(message, "content")
        if content is None:
            content = _get(item, "response")
        return StreamChunk(
            content="" if content is None else str(content),
            done=bool(_get(item, "done")),
            model=_as_str(_get(item, "model")),
        )


class _AsyncIterableAdapter:
    """Adapt a plain iterable of chunks to an async iterator."""

    def __init__(self, items: Any) -> None:
        self._items = items

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[Any]:
        for item in self._items:
            yield item


def _provider_status(error: BaseException) -> tuple[int | None, bool]:
    """Extract an HTTP status from an ``ollama``/``httpx`` style error."""
    status = getattr(error, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status, status in _RETRYABLE_STATUS or status >= 500
    response = getattr(error, "response", None)
    response_status = getattr(response, "status_code", None)
    if isinstance(response_status, int):
        return response_status, (
            response_status in _RETRYABLE_STATUS or response_status >= 500
        )
    return None, False


def _response_message(operation: str, error: BaseException, status: int | None) -> str:
    detail = str(error) or error.__class__.__name__
    if status is not None:
        return f"Ollama {operation} failed with status {status}: {detail}"
    return f"Ollama {operation} failed: {detail}"


def _get(obj: Any, key: str) -> Any:
    """Read ``key`` from a mapping or an attribute-based provider model."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_str(value: Any) -> str | None:
    return None if value is None else str(value)


__all__ = [
    "GenerationResult",
    "OllamaClient",
    "StreamChunk",
    "default_chat_fn",
]
