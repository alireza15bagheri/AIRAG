"""
Unit tests for the grounded generation service (step 7.5).

Covers the full orchestration path (retrieve -> assemble -> gate -> prompt ->
client) with fake retriever/client components. No Ollama process, model
download, or real ChromaDB is required.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from typing import Any

import pytest

import src.airag.generation as generation_package
from src.airag.config import Settings
from src.airag.generation import (
    DEFAULT_REFUSAL_MESSAGE,
    ContextAssembler,
    GenerationAnswer,
    GenerationResult,
    GenerationService,
    GroundingGate,
    GroundingReason,
    PromptTemplates,
    StreamChunk,
)
from src.airag.generation.prompts import Citation
from src.airag.ingestion.exceptions import LLMConnectionError, ValidationError
from src.airag.retrieval.base import RetrievalResult


class CharTokenizer:
    def encode(self, text: str) -> list[str]:
        return list(text)

    def decode(self, tokens: list[str]) -> str:
        return "".join(tokens)


def make_result(
    chunk_id: str = "c1",
    text: str = "A RAG pipeline retrieves chunks before generation.",
    score: float = 0.9,
    *,
    source: str = "guide.md",
    page: int | None = 2,
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        text=text,
        score=score,
        source=source,
        page=page,
        format="md",
        metadata={"source": source, "page": page},
    )


@dataclass
class FakeRetriever:
    results: list[RetrievalResult] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    error: Exception | None = None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        score_threshold: float | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "score_threshold": score_threshold,
                "where": where,
            }
        )
        if self.error is not None:
            raise self.error
        return list(self.results)


@dataclass
class NoDefaultRetriever:
    """Retriever whose default top_k is None (like ChromaRetriever)."""

    results: list[RetrievalResult] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        *,
        score_threshold: float | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "score_threshold": score_threshold,
                "where": where,
            }
        )
        return list(self.results)


class FakeClient:
    """Minimal async fake matching the OllamaClient chat/chat_stream surface."""

    def __init__(
        self,
        *,
        chat_result: GenerationResult | None = None,
        stream_chunks: list[StreamChunk] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.chat_result = chat_result or GenerationResult(
            text="It retrieves chunks first [guide.md, 2].",
            model="fake-model",
            prompt_tokens=10,
            completion_tokens=6,
            done_reason="stop",
            latency_ms=1.0,
        )
        self.stream_chunks = stream_chunks or [
            StreamChunk(content="It retrieves ", done=False, model="fake-model"),
            StreamChunk(content="chunks first [guide.md, 2].", done=False, model="fake-model"),
            StreamChunk(content="", done=True, model="fake-model"),
        ]
        self.error = error
        self.chat_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []
        self.generate_calls: list[dict[str, Any]] = []

    async def chat(self, messages, *, options=None):
        self.chat_calls.append({"messages": list(messages), "options": options})
        if self.error is not None:
            raise self.error
        return self.chat_result

    async def chat_stream(self, messages, *, options=None):
        self.stream_calls.append({"messages": list(messages), "options": options})
        if self.error is not None:
            raise self.error
        for chunk in self.stream_chunks:
            yield chunk

    async def generate(self, prompt, *, system=None, options=None):
        self.generate_calls.append({"prompt": prompt, "system": system, "options": options})
        if self.error is not None:
            raise self.error
        return self.chat_result


def make_service(
    *,
    results: list[RetrievalResult] | None = None,
    retriever: FakeRetriever | None = None,
    client: FakeClient | None = None,
    threshold: float | None = 0.7,
    max_tokens: int = 500,
    prompt_templates: PromptTemplates | None = None,
) -> tuple[GenerationService, FakeRetriever, FakeClient]:
    retriever = retriever or FakeRetriever(
        results=results if results is not None else [make_result()]
    )
    client = client or FakeClient()
    service = GenerationService(
        retriever,
        client,  # type: ignore[arg-type]
        context_assembler=ContextAssembler(max_tokens=max_tokens, tokenizer=CharTokenizer()),
        grounding_gate=GroundingGate(threshold=threshold),
        prompt_templates=prompt_templates or PromptTemplates(),
    )
    return service, retriever, client


class TestExports:
    def test_package_reexports(self) -> None:
        assert generation_package.GenerationService is GenerationService
        assert generation_package.GenerationAnswer is GenerationAnswer
        assert set(generation_package.__all__) >= {"GenerationService", "GenerationAnswer"}


class TestConstruction:
    def test_rejects_missing_retriever(self) -> None:
        with pytest.raises(ValidationError, match="retriever"):
            GenerationService(None, FakeClient())  # type: ignore[arg-type]

    def test_rejects_missing_client(self) -> None:
        with pytest.raises(ValidationError, match="client"):
            GenerationService(FakeRetriever(), None)  # type: ignore[arg-type]

    def test_defaults_components(self) -> None:
        service = GenerationService(FakeRetriever(), FakeClient())  # type: ignore[arg-type]
        assert isinstance(service.context_assembler, ContextAssembler)
        assert isinstance(service.grounding_gate, GroundingGate)
        assert isinstance(service.prompt_templates, PromptTemplates)

    def test_from_settings_wires_components(self) -> None:
        settings = Settings(_env_file=None)
        service = GenerationService.from_settings(
            FakeRetriever(),
            FakeClient(),  # type: ignore[arg-type]
            settings=settings,
        )

        assert service.context_assembler.max_tokens == settings.max_context_tokens
        assert service.grounding_gate.threshold == settings.similarity_threshold
        assert service.prompt_templates.system == settings.system_prompt
        assert service.prompt_templates.refusal == DEFAULT_REFUSAL_MESSAGE

    def test_from_settings_uses_default_app_settings(self) -> None:
        service = GenerationService.from_settings(FakeRetriever(), FakeClient())  # type: ignore[arg-type]
        assert service.grounding_gate.threshold == Settings().similarity_threshold


class TestAnswerGrounded:
    async def test_returns_grounded_answer(self) -> None:
        service, retriever, client = make_service()

        answer = await service.answer("What is RAG?")

        assert isinstance(answer, GenerationAnswer)
        assert answer.question == "What is RAG?"
        assert answer.text == "It retrieves chunks first [guide.md, 2]."
        assert answer.refused is False
        assert answer.decision.reason is GroundingReason.GROUNDED
        assert answer.model == "fake-model"
        assert answer.generation is not None
        assert len(answer.results) == 1
        assert not answer.context.is_empty
        assert retriever.calls == [
            {
                "query": "What is RAG?",
                "top_k": 5,
                "score_threshold": None,
                "where": None,
            }
        ]
        assert client.generate_calls == []

    async def test_parses_citations_from_model_output(self) -> None:
        client = FakeClient(
            chat_result=GenerationResult(text="A [guide.md, 2] and B [notes.txt].", model="m")
        )
        service, _, _ = make_service(client=client)

        answer = await service.answer("question")

        assert answer.citations == (
            Citation(source="guide.md", page=2),
            Citation(source="notes.txt"),
        )

    async def test_passes_retrieval_overrides(self) -> None:
        service, retriever, _ = make_service()

        await service.answer("q", top_k=3, score_threshold=0.8, where={"source": "guide.md"})

        assert retriever.calls[0] == {
            "query": "q",
            "top_k": 3,
            "score_threshold": 0.8,
            "where": {"source": "guide.md"},
        }

    async def test_omits_top_k_when_not_provided(self) -> None:
        # When top_k is None the service must not force a default; the retriever
        # keeps its own configured default (ChromaRetriever uses config default).
        retriever = NoDefaultRetriever(results=[make_result()])
        service = GenerationService(
            retriever,
            FakeClient(),  # type: ignore[arg-type]
            context_assembler=ContextAssembler(max_tokens=500, tokenizer=CharTokenizer()),
            grounding_gate=GroundingGate(threshold=0.7),
            prompt_templates=PromptTemplates(),
        )

        await service.answer("q")

        assert retriever.calls[0]["top_k"] is None

    async def test_passes_llm_options(self) -> None:
        service, _, client = make_service()

        await service.answer("q", options={"temperature": 0.2})

        assert client.chat_calls[0]["options"] == {"temperature": 0.2}
        assert client.generate_calls == []

    async def test_uses_chat_messages_with_grounded_prompt(self) -> None:
        service, _, client = make_service()

        await service.answer("What is RAG?")

        messages = client.chat_calls[0]["messages"]
        assert messages[0]["role"] == "system"
        assert "ONLY the provided context" in messages[0]["content"]
        assert messages[1]["role"] == "user"
        assert "What is RAG?" in messages[1]["content"]
        assert "[guide.md, 2]" in messages[1]["content"]
        assert "A RAG pipeline retrieves chunks before generation." in messages[1]["content"]

    async def test_to_dict_shape(self) -> None:
        service, _, _ = make_service()

        payload = (await service.answer("What is RAG?")).to_dict()

        assert payload["question"] == "What is RAG?"
        assert payload["refused"] is False
        assert payload["decision"]["reason"] == "grounded"
        assert payload["generation"]["model"] == "fake-model"
        assert payload["context"]["entry_count"] == 1
        assert payload["results"][0]["chunk_id"] == "c1"
        assert payload["citations"] == [{"source": "guide.md", "page": 2}]
        assert payload["model"] == "fake-model"


class TestAnswerRefusal:
    async def test_no_results_refuses_without_llm_call(self) -> None:
        service, _, client = make_service(results=[])

        answer = await service.answer("What is RAG?")

        assert answer.refused is True
        assert answer.text == DEFAULT_REFUSAL_MESSAGE
        assert answer.decision.reason is GroundingReason.NO_RESULTS
        assert answer.generation is None
        assert answer.citations == ()
        assert client.chat_calls == []
        assert client.stream_calls == []
        assert client.generate_calls == []

    async def test_below_threshold_refuses_without_llm_call(self) -> None:
        service, _, client = make_service(results=[make_result(score=0.1)])

        answer = await service.answer("What is RAG?")

        assert answer.refused is True
        assert answer.decision.reason is GroundingReason.BELOW_THRESHOLD
        assert answer.text == DEFAULT_REFUSAL_MESSAGE
        assert client.chat_calls == []

    async def test_empty_context_refuses_without_llm_call(self) -> None:
        # Whitespace-only text survives retrieval shape but the assembler drops it,
        # so the gate sees a real result plus an empty assembled context.
        service, _, client = make_service(results=[make_result(text="   ", score=0.9)])

        answer = await service.answer("What is RAG?")

        assert answer.refused is True
        assert answer.decision.reason is GroundingReason.EMPTY_CONTEXT
        assert answer.context.is_empty is True
        assert client.chat_calls == []

    async def test_refusal_uses_configured_refusal_message(self) -> None:
        service = GenerationService(
            FakeRetriever(results=[]),
            FakeClient(),  # type: ignore[arg-type]
            context_assembler=ContextAssembler(max_tokens=200, tokenizer=CharTokenizer()),
            grounding_gate=GroundingGate(refusal="Nope."),
            prompt_templates=PromptTemplates(refusal="Nope."),
        )

        answer = await service.answer("q")

        assert answer.text == "Nope."
        assert answer.decision.refusal == "Nope."

    async def test_provider_error_propagates_when_grounded(self) -> None:
        client = FakeClient(error=LLMConnectionError("down", model="m", endpoint="http://x"))
        service, _, _ = make_service(client=client)

        with pytest.raises(LLMConnectionError, match="down"):
            await service.answer("What is RAG?")


class TestAnswerStream:
    async def test_streams_grounded_chunks(self) -> None:
        service, _, client = make_service()

        chunks = [chunk async for chunk in service.answer_stream("What is RAG?")]

        assert [c.content for c in chunks] == [
            "It retrieves ",
            "chunks first [guide.md, 2].",
            "",
        ]
        assert chunks[-1].done is True
        assert len(client.stream_calls) == 1
        assert client.chat_calls == []
        assert client.generate_calls == []

    async def test_stream_refusal_emits_single_done_chunk_without_llm_call(self) -> None:
        service, _, client = make_service(results=[])

        chunks = [chunk async for chunk in service.answer_stream("What is RAG?")]

        assert len(chunks) == 1
        assert chunks[0].content == DEFAULT_REFUSAL_MESSAGE
        assert chunks[0].done is True
        assert chunks[0].model is None
        assert client.chat_calls == []
        assert client.stream_calls == []
        assert client.generate_calls == []

    async def test_stream_below_threshold_refuses_without_llm_call(self) -> None:
        service, _, client = make_service(results=[make_result(score=0.1)])

        chunks = [chunk async for chunk in service.answer_stream("q")]

        assert len(chunks) == 1
        assert chunks[0].content == DEFAULT_REFUSAL_MESSAGE
        assert client.stream_calls == []

    async def test_stream_passes_options(self) -> None:
        service, _, client = make_service()

        _ = [chunk async for chunk in service.answer_stream("q", options={"seed": 1})]

        assert client.stream_calls[0]["options"] == {"seed": 1}

    async def test_stream_provider_error_propagates_when_grounded(self) -> None:
        client = FakeClient(error=LLMConnectionError("down", model="m", endpoint="http://x"))
        service, _, _ = make_service(client=client)

        with pytest.raises(LLMConnectionError):
            async for _ in service.answer_stream("What is RAG?"):
                pass


class BlockingRetriever:
    """Retriever that blocks in its worker thread until the test releases it."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.threads: list[int] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        score_threshold: float | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        self.threads.append(threading.get_ident())
        self.started.set()
        if not self.release.wait(timeout=5):
            raise AssertionError("retrieval was not released by the event loop")
        return [make_result()]


async def wait_for_event(event: threading.Event) -> None:
    """Poll a threading.Event without blocking the asyncio event loop."""
    for _ in range(1000):
        if event.is_set():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("event was not set")


class TestAsyncOffload:
    async def test_answer_runs_blocking_retrieval_off_the_event_loop(self) -> None:
        loop_thread = threading.get_ident()
        retriever = BlockingRetriever()
        service, _, _ = make_service(retriever=retriever)  # type: ignore[arg-type]

        task = asyncio.create_task(service.answer("What is RAG?"))
        await wait_for_event(retriever.started)

        # The event loop keeps running while retrieval is blocked in a worker.
        for _ in range(3):
            await asyncio.sleep(0)
        assert not task.done()

        retriever.release.set()
        answer = await asyncio.wait_for(task, timeout=5)

        assert answer.refused is False
        assert answer.text == "It retrieves chunks first [guide.md, 2]."
        assert retriever.threads
        assert retriever.threads[0] != loop_thread

    async def test_answer_stream_runs_blocking_retrieval_off_the_event_loop(
        self,
    ) -> None:
        loop_thread = threading.get_ident()
        retriever = BlockingRetriever()
        service, _, _ = make_service(retriever=retriever)  # type: ignore[arg-type]

        stream = service.answer_stream("What is RAG?")
        next_chunk = asyncio.ensure_future(anext(stream))
        await wait_for_event(retriever.started)
        assert not next_chunk.done()

        retriever.release.set()
        first = await asyncio.wait_for(next_chunk, timeout=5)

        assert first.content == "It retrieves "
        assert retriever.threads
        assert retriever.threads[0] != loop_thread
        await stream.aclose()


class TestValidation:
    @pytest.mark.parametrize("question", ["", "   ", None, 123])
    async def test_invalid_question_rejected(self, question: Any) -> None:
        service, retriever, client = make_service()

        with pytest.raises(ValidationError, match="question"):
            await service.answer(question)

        assert retriever.calls == []
        assert client.chat_calls == []

    @pytest.mark.parametrize("question", ["", "   ", None, 123])
    async def test_invalid_question_rejected_for_stream(self, question: Any) -> None:
        service, retriever, client = make_service()

        with pytest.raises(ValidationError, match="question"):
            async for _ in service.answer_stream(question):
                pass

        assert retriever.calls == []
        assert client.stream_calls == []
