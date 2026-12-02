"""
Unit tests for the async Ollama client (step 7.1).

Covers request shaping (model/options/stream flags), generate/chat/stream
parsing, mode dispatch, retry/backoff policy, provider-error translation into
the Stage A exception hierarchy, and the injectable-provider contract. No
Ollama process, network access or model download is required.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import pytest
from ollama import ResponseError

import src.airag.generation as generation_package
from src.airag.generation import (
    GenerationResult,
    OllamaClient,
    OllamaConfig,
    StreamChunk,
    create_ollama_client,
    default_chat_fn,
)
from src.airag.ingestion.exceptions import (
    GenerationError,
    IngestionError,
    LLMConnectionError,
    LLMResponseError,
    LLMTimeoutError,
    UnsupportedModeError,
    ValidationError,
)


class FakeProvider:
    """Records calls and replays queued responses.

    Each entry in ``queue`` is either an object to return or an exception to
    raise. When the queue is exhausted the last entry is repeated.
    """

    def __init__(self, *queue: Any) -> None:
        self.queue = list(queue)
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.queue[min(len(self.calls) - 1, len(self.queue) - 1)]
        if isinstance(item, BaseException):
            raise item
        return item

    @property
    def call_count(self) -> int:
        return len(self.calls)


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


class AsyncChunkStream:
    """Async iterator over raw provider chunks."""

    def __init__(self, *chunks: Any) -> None:
        self._chunks = list(chunks)
        self.closed = False

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


def generate_response(text: str = "answer", **extra: Any) -> dict[str, Any]:
    payload = {
        "model": "llama3.2:3b",
        "response": text,
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 11,
        "eval_count": 7,
    }
    payload.update(extra)
    return payload


def chat_response(text: str = "answer", **extra: Any) -> dict[str, Any]:
    payload = {
        "model": "llama3.2:3b",
        "message": {"role": "assistant", "content": text},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 13,
        "eval_count": 9,
    }
    payload.update(extra)
    return payload


def make_client(
    provider: FakeProvider | None = None, **config: Any
) -> tuple[OllamaClient, FakeProvider, RecordingSleep]:
    provider = provider or FakeProvider(generate_response())
    sleep = RecordingSleep()
    client = OllamaClient(OllamaConfig(model="llama3.2:3b", **config), chat_fn=provider, sleep=sleep)
    return client, provider, sleep


class TestGenerate:
    async def test_returns_text_and_token_accounting(self) -> None:
        client, provider, _ = make_client(
            FakeProvider(generate_response("Chunks overlap by 50 tokens."))
        )

        result = await client.generate("What is the overlap?")

        assert isinstance(result, GenerationResult)
        assert result.text == "Chunks overlap by 50 tokens."
        assert result.model == "llama3.2:3b"
        assert result.prompt_tokens == 11
        assert result.completion_tokens == 7
        assert result.done_reason == "stop"
        assert result.latency_ms is not None and result.latency_ms >= 0

    async def test_request_shape_uses_config_options(self) -> None:
        client, provider, _ = make_client(
            num_predict=64, temperature=0.0, top_p=0.5
        )

        await client.generate("prompt", system="be terse")

        call = provider.calls[0]
        assert call["model"] == "llama3.2:3b"
        assert call["prompt"] == "prompt"
        assert call["system"] == "be terse"
        assert call["stream"] is False
        assert call["options"] == {
            "temperature": 0.0,
            "top_p": 0.5,
            "num_predict": 64,
        }
        assert "keep_alive" not in call

    async def test_num_predict_omitted_when_unset(self) -> None:
        client, provider, _ = make_client()

        await client.generate("prompt")

        assert "num_predict" not in provider.calls[0]["options"]

    async def test_per_call_options_override_config(self) -> None:
        client, provider, _ = make_client(temperature=0.1)

        await client.generate("prompt", options={"temperature": 0.9, "seed": 4})

        assert provider.calls[0]["options"]["temperature"] == 0.9
        assert provider.calls[0]["options"]["seed"] == 4

    async def test_invalid_options_mapping_is_rejected(self) -> None:
        client, provider, _ = make_client()

        with pytest.raises(ValidationError, match="options must be a mapping"):
            await client.generate("prompt", options=["bad"])  # type: ignore[arg-type]

        assert provider.call_count == 0

    async def test_keep_alive_is_forwarded(self) -> None:
        client, provider, _ = make_client(keep_alive="5m")

        await client.generate("prompt")

        assert provider.calls[0]["keep_alive"] == "5m"

    @pytest.mark.parametrize("prompt", ["", "   ", None, 42])
    async def test_empty_or_invalid_prompt_is_rejected(self, prompt: Any) -> None:
        client, provider, _ = make_client()

        with pytest.raises(ValidationError, match="prompt must be a non-empty string"):
            await client.generate(prompt)

        assert provider.call_count == 0

    async def test_missing_response_field_raises_typed_error(self) -> None:
        client, _, _ = make_client(FakeProvider({"model": "m", "done": True}))

        with pytest.raises(LLMResponseError, match="missing 'response'"):
            await client.generate("prompt")

    async def test_none_response_raises_typed_error(self) -> None:
        client, _, _ = make_client(FakeProvider(None))

        with pytest.raises(LLMResponseError, match="empty response"):
            await client.generate("prompt")

    async def test_empty_text_is_returned_verbatim(self) -> None:
        client, _, _ = make_client(FakeProvider(generate_response("")))

        assert (await client.generate("prompt")).text == ""

    async def test_attribute_style_response_is_supported(self) -> None:
        class Response:
            model = "attr-model"
            response = "attr text"
            done = True
            done_reason = "stop"
            prompt_eval_count = 2
            eval_count = 3

        client, _, _ = make_client(FakeProvider(Response()))

        result = await client.generate("prompt")

        assert result.text == "attr text"
        assert result.model == "attr-model"
        assert result.prompt_tokens == 2

    async def test_non_numeric_token_counts_become_none(self) -> None:
        client, _, _ = make_client(
            FakeProvider(generate_response(prompt_eval_count="n/a", eval_count=True))
        )

        result = await client.generate("prompt")

        assert result.prompt_tokens is None
        assert result.completion_tokens is None

    async def test_result_to_dict_is_json_shaped(self) -> None:
        client, _, _ = make_client(FakeProvider(generate_response("text")))

        payload = (await client.generate("prompt")).to_dict()

        assert payload["text"] == "text"
        assert set(payload) == {
            "text",
            "model",
            "prompt_tokens",
            "completion_tokens",
            "done_reason",
            "latency_ms",
        }


class TestChat:
    async def test_returns_message_content(self) -> None:
        client, provider, _ = make_client(FakeProvider(chat_response("Chat answer")))

        result = await client.chat([{"role": "user", "content": "hi"}])

        assert result.text == "Chat answer"
        assert result.prompt_tokens == 13
        assert provider.calls[0]["messages"] == [{"role": "user", "content": "hi"}]
        assert provider.calls[0]["stream"] is False

    async def test_missing_message_content_raises(self) -> None:
        client, _, _ = make_client(
            FakeProvider({"model": "m", "message": {"role": "assistant"}})
        )

        with pytest.raises(LLMResponseError, match="missing 'message'"):
            await client.chat([{"role": "user", "content": "hi"}])

    async def test_missing_message_object_raises(self) -> None:
        client, _, _ = make_client(FakeProvider({"model": "m"}))

        with pytest.raises(LLMResponseError, match="missing 'message'"):
            await client.chat([{"role": "user", "content": "hi"}])

    @pytest.mark.parametrize(
        "messages",
        [None, "a string prompt", b"bytes", {"role": "user"}, []],
    )
    async def test_invalid_messages_are_rejected(self, messages: Any) -> None:
        client, provider, _ = make_client()

        with pytest.raises(ValidationError, match="messages must"):
            await client.chat(messages)

        assert provider.call_count == 0

    async def test_message_objects_are_accepted(self) -> None:
        class Message:
            role = "user"
            content = "hello"

        client, provider, _ = make_client(FakeProvider(chat_response("ok")))

        await client.chat([Message()])

        assert isinstance(provider.calls[0]["messages"][0], Message)


class TestChatStream:
    async def test_yields_incremental_chunks(self) -> None:
        stream = AsyncChunkStream(
            {"model": "m", "message": {"content": "Hel"}, "done": False},
            {"model": "m", "message": {"content": "lo"}, "done": False},
            {"model": "m", "message": {"content": ""}, "done": True},
        )
        client, provider, _ = make_client(FakeProvider(stream))

        chunks = [chunk async for chunk in client.chat_stream([{"role": "user", "content": "hi"}])]

        assert [chunk.content for chunk in chunks] == ["Hel", "lo", ""]
        assert [chunk.done for chunk in chunks] == [False, False, True]
        assert all(chunk.model == "m" for chunk in chunks)
        assert isinstance(chunks[0], StreamChunk)
        assert provider.calls[0]["stream"] is True

    async def test_accepts_sync_iterable_of_chunks(self) -> None:
        client, _, _ = make_client(
            FakeProvider(
                [
                    {"message": {"content": "a"}, "done": False},
                    {"message": {"content": "b"}, "done": True},
                ]
            )
        )

        chunks = [chunk async for chunk in client.chat_stream([{"role": "user", "content": "q"}])]

        assert "".join(chunk.content for chunk in chunks) == "ab"

    async def test_response_field_fallback_is_used(self) -> None:
        client, _, _ = make_client(
            FakeProvider(AsyncChunkStream({"response": "plain", "done": True}))
        )

        chunks = [chunk async for chunk in client.chat_stream([{"role": "user", "content": "q"}])]

        assert chunks[0].content == "plain"
        assert chunks[0].model is None

    async def test_none_chunk_raises_typed_error(self) -> None:
        stream = AsyncChunkStream({"message": {"content": "a"}}, None)
        client, _, _ = make_client(FakeProvider(stream))

        with pytest.raises(LLMResponseError, match="streamed an empty response"):
            async for _ in client.chat_stream([{"role": "user", "content": "q"}]):
                pass

    async def test_missing_content_becomes_empty_string(self) -> None:
        client, _, _ = make_client(
            FakeProvider(AsyncChunkStream({"model": "m", "done": True}))
        )

        chunks = [chunk async for chunk in client.chat_stream([{"role": "user", "content": "q"}])]

        assert chunks[0].content == ""
        assert chunks[0].done is True

    async def test_invalid_messages_rejected_before_call(self) -> None:
        client, provider, _ = make_client(FakeProvider())

        with pytest.raises(ValidationError):
            async for _ in client.chat_stream([]):
                pass

        assert provider.call_count == 0

    async def test_stream_call_is_retried_before_first_chunk(self) -> None:
        stream = AsyncChunkStream({"message": {"content": "ok"}, "done": True})
        provider = FakeProvider(ConnectionError("refused"), stream)
        client, provider, sleep = make_client(provider, max_retries=2)

        chunks = [chunk async for chunk in client.chat_stream([{"role": "user", "content": "q"}])]

        assert chunks[0].content == "ok"
        assert provider.call_count == 2
        assert sleep.delays == [0.5]


class TestModeDispatch:
    async def test_generate_mode_accepts_string(self) -> None:
        client, _, _ = make_client(FakeProvider(generate_response("dispatched")))

        assert (await client.complete("prompt")).text == "dispatched"

    async def test_chat_mode_accepts_messages(self) -> None:
        client, _, _ = make_client(
            FakeProvider(chat_response("chat dispatched")), mode="chat"
        )

        result = await client.complete([{"role": "user", "content": "hi"}])

        assert result.text == "chat dispatched"

    async def test_generate_mode_rejects_messages(self) -> None:
        client, _, _ = make_client()

        with pytest.raises(ValidationError, match="generate mode expects a prompt"):
            await client.complete([{"role": "user", "content": "hi"}])

    async def test_chat_mode_rejects_string(self) -> None:
        client, _, _ = make_client(mode="chat")

        with pytest.raises(ValidationError, match="chat mode expects a message list"):
            await client.complete("prompt")

    async def test_unknown_mode_raises_unsupported(self) -> None:
        client, provider, _ = make_client()
        client.mode = "rerank"

        with pytest.raises(UnsupportedModeError, match="Unsupported generation mode"):
            await client.complete("prompt")

        assert provider.call_count == 0

    def test_mode_defaults_to_config(self) -> None:
        client, _, _ = make_client(mode="chat")
        assert client.mode == "chat"
        assert client.model == "llama3.2:3b"


class TestRetryPolicy:
    async def test_retries_connection_errors_with_exponential_backoff(self) -> None:
        provider = FakeProvider(
            ConnectionError("refused"),
            ConnectionError("refused"),
            generate_response("third time"),
        )
        client, provider, sleep = make_client(
            provider, max_retries=2, retry_backoff=0.5
        )

        result = await client.generate("prompt")

        assert result.text == "third time"
        assert provider.call_count == 3
        assert sleep.delays == [0.5, 1.0]

    async def test_backoff_is_capped(self) -> None:
        provider = FakeProvider(generate_response("ok"))
        client, provider, sleep = make_client(
            provider,
            max_retries=3,
            retry_backoff=4.0,
            max_retry_backoff=6.0,
        )
        client._get_chat_fn = lambda: _failing(ConnectionError("refused"))  # type: ignore[method-assign]

        assert sleep.delays == []
        with pytest.raises(LLMConnectionError):
            await client.generate("prompt")

        assert sleep.delays == [4.0, 6.0, 6.0]

    async def test_retries_timeouts(self) -> None:
        provider = FakeProvider(asyncio.TimeoutError(), generate_response("late"))
        client, provider, sleep = make_client(provider, max_retries=1)

        assert (await client.generate("prompt")).text == "late"
        assert provider.call_count == 2
        assert sleep.delays == [0.5]

    async def test_exhausted_retries_raise_last_typed_error(self) -> None:
        client, provider, sleep = make_client(
            FakeProvider(ConnectionError("refused")), max_retries=2, retry_backoff=1.0
        )

        with pytest.raises(LLMConnectionError) as excinfo:
            await client.generate("prompt")

        assert provider.call_count == 3
        assert sleep.delays == [1.0, 2.0]
        assert excinfo.value.model == "llama3.2:3b"
        assert excinfo.value.endpoint == "http://localhost:11434"
        assert isinstance(excinfo.value.cause, ConnectionError)

    async def test_status_5xx_is_retried(self) -> None:
        provider = FakeProvider(ResponseError("boom", 503), generate_response("ok"))
        client, provider, _ = make_client(provider, max_retries=2)

        assert (await client.generate("prompt")).text == "ok"
        assert provider.call_count == 2

    @pytest.mark.parametrize("status", [408, 429])
    async def test_status_408_and_429_are_retried(self, status: int) -> None:
        provider = FakeProvider(ResponseError("slow down", status), generate_response("ok"))
        client, provider, _ = make_client(provider, max_retries=1)

        assert (await client.generate("prompt")).text == "ok"
        assert provider.call_count == 2

    @pytest.mark.parametrize("status", [400, 404, 422])
    async def test_status_4xx_is_not_retried(self, status: int) -> None:
        provider = FakeProvider(ResponseError("bad request", status))
        client, provider, sleep = make_client(provider, max_retries=3)

        with pytest.raises(LLMResponseError) as excinfo:
            await client.generate("prompt")

        assert provider.call_count == 1
        assert sleep.delays == []
        assert excinfo.value.status_code == status

    async def test_validation_errors_are_not_retried(self) -> None:
        provider = FakeProvider(ValueError("bad payload"))
        client, provider, _ = make_client(provider, max_retries=3)

        with pytest.raises(LLMResponseError, match="bad payload"):
            await client.generate("prompt")

        assert provider.call_count == 1

    async def test_zero_retries_makes_one_attempt(self) -> None:
        client, provider, sleep = make_client(
            FakeProvider(ConnectionError("refused")), max_retries=0
        )

        with pytest.raises(LLMConnectionError):
            await client.generate("prompt")

        assert provider.call_count == 1
        assert sleep.delays == []

    async def test_retry_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        client, _, _ = make_client(
            FakeProvider(ConnectionError("refused"), generate_response("ok")),
            max_retries=1,
        )

        with caplog.at_level(logging.WARNING, logger="src.airag.generation.client"):
            await client.generate("prompt")

        assert any("retrying" in record.message for record in caplog.records)


class TestErrorTranslation:
    async def test_timeout_error_carries_model_and_message(self) -> None:
        client, _, _ = make_client(FakeProvider(asyncio.TimeoutError()), max_retries=0, timeout=1.5)

        with pytest.raises(LLMTimeoutError) as excinfo:
            await client.generate("prompt")

        assert "timed out after 1.5s" in str(excinfo.value)
        assert excinfo.value.model == "llama3.2:3b"

    async def test_os_error_is_a_connection_error(self) -> None:
        client, _, _ = make_client(FakeProvider(OSError("network down")), max_retries=0)

        with pytest.raises(LLMConnectionError) as excinfo:
            await client.generate("prompt")

        assert "network down" in str(excinfo.value)
        assert excinfo.value.endpoint == "http://localhost:11434"

    async def test_status_is_in_response_message(self) -> None:
        client, _, _ = make_client(FakeProvider(ResponseError("model missing", 404)))

        with pytest.raises(LLMResponseError) as excinfo:
            await client.generate("prompt")

        assert "status 404" in str(excinfo.value)
        assert "model missing" in str(excinfo.value)

    async def test_error_without_status_has_no_status_code(self) -> None:
        client, _, _ = make_client(FakeProvider(ValueError("odd failure")))

        with pytest.raises(LLMResponseError) as excinfo:
            await client.generate("prompt")

        assert excinfo.value.status_code is None
        assert "odd failure" in str(excinfo.value)

    async def test_httpx_style_response_status_is_read(self) -> None:
        class Response:
            status_code = 500

        class HTTPStatusError(Exception):
            response = Response()

        provider = FakeProvider(HTTPStatusError("server error"), generate_response("ok"))
        client, provider, _ = make_client(provider, max_retries=1)

        assert (await client.generate("prompt")).text == "ok"
        assert provider.call_count == 2

    async def test_generation_errors_are_catchable_by_root(self) -> None:
        client, _, _ = make_client(FakeProvider(asyncio.TimeoutError()), max_retries=0)

        with pytest.raises(IngestionError):
            await client.generate("prompt")

        assert issubclass(GenerationError, IngestionError)


class TestProviderResolution:
    def test_default_chat_fn_builds_ollama_client(self) -> None:
        chat_fn = default_chat_fn(OllamaConfig(base_url="http://127.0.0.1:12345"))

        assert chat_fn is not None
        assert callable(chat_fn)
        assert chat_fn.__self__.__class__.__name__ == "AsyncClient"

    async def test_lazy_provider_is_created_on_first_call(self) -> None:
        client = OllamaClient(OllamaConfig(model="m", max_retries=0))
        assert client._chat_fn is None

        calls: list[dict[str, Any]] = []

        async def fake(**kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return generate_response("lazy")

        client._chat_fn = fake

        assert (await client.generate("prompt")).text == "lazy"
        assert calls

    async def test_missing_provider_is_built_once_and_cached(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built: list[OllamaConfig] = []
        calls: list[dict[str, Any]] = []

        async def fake(**kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return generate_response("built")

        def fake_default_chat_fn(config: OllamaConfig) -> Any:
            built.append(config)
            return fake

        monkeypatch.setattr(
            "src.airag.generation.client.default_chat_fn", fake_default_chat_fn
        )
        client = OllamaClient(OllamaConfig(model="m", max_retries=0))

        assert (await client.generate("first")).text == "built"
        assert (await client.generate("second")).text == "built"

        # The provider is resolved once and reused for later calls.
        assert len(built) == 1
        assert client._chat_fn is fake
        assert len(calls) == 2

    async def test_missing_ollama_package_raises_connection_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("src.airag.generation.client.default_chat_fn", lambda _: None)
        client = OllamaClient(OllamaConfig(model="m", max_retries=0))

        with pytest.raises(LLMConnectionError, match="ollama"):
            await client.generate("prompt")

    async def test_close_releases_owned_client(self) -> None:
        class Owner:
            def __init__(self) -> None:
                self.closed = False

            async def chat(self, **kwargs: Any) -> dict[str, Any]:
                return generate_response()

            async def close(self) -> None:
                self.closed = True

        owner = Owner()
        client = OllamaClient(OllamaConfig(model="m"), chat_fn=owner.chat)

        await client.close()

        assert owner.closed is True

    async def test_close_is_safe_without_owned_client(self) -> None:
        async def standalone(**kwargs: Any) -> dict[str, Any]:
            return generate_response()

        client = OllamaClient(OllamaConfig(model="m"), chat_fn=standalone)

        await client.close()  # must not raise

    def test_invalid_config_propagates_validation_error(self) -> None:
        with pytest.raises(ValidationError, match="model"):
            OllamaClient(OllamaConfig(model="  "))


class TestFactoryAndExports:
    def test_create_from_config_object(self) -> None:
        client = create_ollama_client(OllamaConfig(model="factory-model"))

        assert isinstance(client, OllamaClient)
        assert client.model == "factory-model"

    def test_create_from_settings_default(self) -> None:
        client = create_ollama_client()

        assert isinstance(client, OllamaClient)
        assert client.model

    def test_create_from_file(self, tmp_path: Any) -> None:
        path = tmp_path / "gen.yaml"
        path.write_text("generation:\n  model: file-model\n", encoding="utf-8")

        client = create_ollama_client(path)

        assert client.model == "file-model"

    def test_create_forwards_provider_and_sleep(self) -> None:
        provider = FakeProvider()

        client = create_ollama_client(
            OllamaConfig(model="m"), chat_fn=provider, sleep=RecordingSleep()
        )

        assert client._chat_fn is provider

    def test_package_reexports(self) -> None:
        assert generation_package.OllamaClient is OllamaClient
        assert generation_package.OllamaConfig is OllamaConfig
        assert generation_package.create_ollama_client is create_ollama_client
        assert set(generation_package.__all__) >= {
            "GenerationResult",
            "OllamaClient",
            "OllamaConfig",
            "StreamChunk",
            "create_ollama_client",
            "load_generation_config",
        }


def _failing(error: BaseException) -> Any:
    async def chat(**kwargs: Any) -> Any:
        raise error

    return chat
