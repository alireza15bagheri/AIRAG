"""
Grounded generation service (step 7.5).

``GenerationService`` is the orchestration layer that turns a user question
into a grounded answer:

    retrieve (6.x) -> assemble context (7.3) -> grounding gate (7.4)
        -> prompt (7.2) -> LLM client (7.1)

When the gate refuses (no results, low score, or empty assembled context) the
service returns ``DEFAULT_REFUSAL_MESSAGE`` immediately and makes zero LLM
calls. Provider failures propagate as the typed ``GenerationError`` hierarchy
from the client.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from src.airag.generation.client import GenerationResult, OllamaClient, StreamChunk
from src.airag.generation.context import AssembledContext, ContextAssembler
from src.airag.generation.grounding import GroundingDecision, GroundingGate
from src.airag.generation.prompts import (
    Citation,
    PromptTemplates,
    parse_citations,
)
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import RetrievalResult, Retriever


@dataclass(frozen=True, slots=True)
class GenerationAnswer:
    """A grounded (or refused) answer with its provenance.

    Attributes:
        question: The user question.
        text: Final answer text, or the refusal message.
        citations: Citations parsed from ``text`` (empty for refusals).
        decision: Grounding gate outcome.
        context: Assembled retrieval context (may be empty on refusal).
        results: Retrieval results considered by the service.
        generation: Raw LLM result; ``None`` when the gate refused.
    """

    question: str
    text: str
    citations: tuple[Citation, ...]
    decision: GroundingDecision
    context: AssembledContext
    results: tuple[RetrievalResult, ...]
    generation: GenerationResult | None = None

    @property
    def refused(self) -> bool:
        """Whether the answer is the grounding refusal (no LLM call)."""
        return bool(self.decision.refused)

    @property
    def model(self) -> str | None:
        """Model name reported by the provider, when a call was made."""
        return None if self.generation is None else self.generation.model

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view for the future API layer."""
        return {
            "question": self.question,
            "text": self.text,
            "citations": [citation.to_dict() for citation in self.citations],
            "refused": self.refused,
            "decision": self.decision.to_dict(),
            "context": self.context.to_dict(),
            "results": [result.to_dict() for result in self.results],
            "generation": None if self.generation is None else self.generation.to_dict(),
            "model": self.model,
        }


class GenerationService:
    """Orchestrate retrieval, grounding and LLM generation.

    The service owns no provider resources; callers may pass fully constructed
    components (useful for tests and the Stage D API) or rely on defaults.
    """

    def __init__(
        self,
        retriever: Retriever,
        client: OllamaClient,
        *,
        context_assembler: ContextAssembler | None = None,
        grounding_gate: GroundingGate | None = None,
        prompt_templates: PromptTemplates | None = None,
    ) -> None:
        if retriever is None:
            raise ValidationError("retriever must not be None")
        if client is None:
            raise ValidationError("client must not be None")
        self.retriever = retriever
        self.client = client
        self.context_assembler = (
            context_assembler if context_assembler is not None else ContextAssembler()
        )
        self.grounding_gate = grounding_gate if grounding_gate is not None else GroundingGate()
        self.prompt_templates = (
            prompt_templates if prompt_templates is not None else PromptTemplates()
        )

    @classmethod
    def from_settings(
        cls,
        retriever: Retriever,
        client: OllamaClient,
        settings: Any | None = None,
    ) -> GenerationService:
        """Build a service whose components follow application settings."""
        if settings is None:
            from src.airag.config import settings as app_settings

            settings = app_settings
        return cls(
            retriever,
            client,
            context_assembler=ContextAssembler.from_settings(settings),
            grounding_gate=GroundingGate.from_settings(settings),
            prompt_templates=PromptTemplates.from_settings(settings),
        )

    def _prepare(
        self,
        question: str,
        *,
        top_k: int | None,
        score_threshold: float | None,
        where: dict[str, Any] | None,
    ) -> tuple[str, tuple[RetrievalResult, ...], AssembledContext, GroundingDecision]:
        if not isinstance(question, str) or not question.strip():
            raise ValidationError("question must be a non-empty string")
        clean_question = question.strip()
        kwargs: dict[str, Any] = {
            "score_threshold": score_threshold,
            "where": where,
        }
        if top_k is not None:
            results = list(self.retriever.retrieve(clean_question, top_k, **kwargs))
        else:
            results = list(self.retriever.retrieve(clean_question, **kwargs))
        context = self.context_assembler.assemble(results)
        decision = self.grounding_gate.evaluate(results, context=context)
        return clean_question, tuple(results), context, decision

    def _refusal_answer(
        self,
        question: str,
        results: tuple[RetrievalResult, ...],
        context: AssembledContext,
        decision: GroundingDecision,
    ) -> GenerationAnswer:
        return GenerationAnswer(
            question=question,
            text=decision.refusal,
            citations=tuple(parse_citations(decision.refusal)),
            decision=decision,
            context=context,
            results=results,
            generation=None,
        )

    async def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        where: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> GenerationAnswer:
        """Return a grounded answer or a refusal without calling the LLM.

        Args:
            question: Natural-language user question.
            top_k: Optional retrieval override.
            score_threshold: Optional retrieval score override.
            where: Optional Chroma metadata filter.
            options: Optional LLM sampling overrides.

        Returns:
            A ``GenerationAnswer`` with citations/decision/provenance.
        """
        # Retrieval, embedding and context assembly are synchronous/blocking;
        # run them off the event loop so concurrent requests stay responsive.
        clean_question, results, context, decision = await asyncio.to_thread(
            self._prepare,
            question,
            top_k=top_k,
            score_threshold=score_threshold,
            where=where,
        )
        if decision.refused:
            return self._refusal_answer(clean_question, results, context, decision)

        messages = self.prompt_templates.build_messages(clean_question, context.text)
        generation = await self.client.chat(messages, options=options)
        return GenerationAnswer(
            question=clean_question,
            text=generation.text,
            citations=tuple(parse_citations(generation.text)),
            decision=decision,
            context=context,
            results=results,
            generation=generation,
        )

    async def answer_stream(
        self,
        question: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        where: dict[str, Any] | None = None,
        options: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Yield answer chunks; yield a single refusal chunk when not grounded.

        The gate runs before any prompt/LLM work, so refusals produce no LLM
        calls and exactly one done chunk containing the refusal text.
        """
        clean_question, _results, context, decision = await asyncio.to_thread(
            self._prepare,
            question,
            top_k=top_k,
            score_threshold=score_threshold,
            where=where,
        )
        if decision.refused:
            yield StreamChunk(content=decision.refusal, done=True, model=None)
            return

        messages = self.prompt_templates.build_messages(clean_question, context.text)
        async for chunk in self.client.chat_stream(messages, options=options):
            yield chunk


__all__ = ["GenerationAnswer", "GenerationService"]
