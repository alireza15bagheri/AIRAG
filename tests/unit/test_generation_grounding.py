"""
Unit tests for the grounding gate (step 7.4).

Covers refusal reasons (no results, low score, empty assembled context), exact
threshold boundaries, decision invariants, settings wiring, optional context
checks, prompt integration and the structural "zero LLM calls" guarantee.
Everything is model-free; no Ollama process or download is involved.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import src.airag.generation as generation_package
from src.airag.config import Settings
from src.airag.generation import (
    DEFAULT_GROUNDING_THRESHOLD,
    DEFAULT_REFUSAL_MESSAGE,
    AssembledContext,
    Citation,
    ContextAssembler,
    ContextEntry,
    GroundingDecision,
    GroundingGate,
    GroundingReason,
    PromptTemplates,
    evaluate_grounding,
)
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import RetrievalResult


class CharTokenizer:
    """One character per token; keeps budget assertions exact."""

    def encode(self, text: str) -> list[str]:
        return list(text)

    def decode(self, tokens: list[str]) -> str:
        return "".join(tokens)


def make_result(
    chunk_id: str = "c1",
    text: str = "hello world",
    score: float = 0.9,
    **kwargs: Any,
) -> RetrievalResult:
    return RetrievalResult(chunk_id=chunk_id, text=text, score=score, **kwargs)


def non_empty_context(text: str = "[a.md]\nhello world") -> AssembledContext:
    entry = ContextEntry(
        chunk_id="c1",
        citation=Citation("a.md"),
        text="hello world",
        score=0.9,
    )
    return AssembledContext(text=text, entries=(entry,), token_count=len(text))


class TestDefaultsAndExports:
    def test_threshold_default(self) -> None:
        assert DEFAULT_GROUNDING_THRESHOLD == 0.7

    def test_gate_defaults(self) -> None:
        gate = GroundingGate()

        assert gate.threshold == DEFAULT_GROUNDING_THRESHOLD
        assert gate.refusal == DEFAULT_REFUSAL_MESSAGE

    def test_reason_values(self) -> None:
        assert {reason.value for reason in GroundingReason} == {
            "grounded",
            "no_results",
            "below_threshold",
            "empty_context",
        }

    def test_package_reexports(self) -> None:
        assert generation_package.GroundingGate is GroundingGate
        assert generation_package.GroundingDecision is GroundingDecision
        assert generation_package.GroundingReason is GroundingReason
        assert generation_package.evaluate_grounding is evaluate_grounding
        assert set(generation_package.__all__) >= {
            "DEFAULT_GROUNDING_THRESHOLD",
            "GroundingDecision",
            "GroundingGate",
            "GroundingReason",
            "evaluate_grounding",
        }

    def test_decision_refused_property(self) -> None:
        allowed = GroundingDecision(allowed=True, reason=GroundingReason.GROUNDED, refusal="x")
        refused = GroundingDecision(allowed=False, reason=GroundingReason.NO_RESULTS, refusal="x")

        assert allowed.refused is False
        assert refused.refused is True

    def test_decision_to_dict_allowed(self) -> None:
        decision = GroundingDecision(
            allowed=True,
            reason=GroundingReason.GROUNDED,
            refusal="x",
            best_score=0.9,
            result_count=2,
            threshold=0.7,
        )

        assert decision.to_dict() == {
            "allowed": True,
            "reason": "grounded",
            "refusal": "x",
            "best_score": 0.9,
            "result_count": 2,
            "threshold": 0.7,
        }

    def test_decision_to_dict_refused(self) -> None:
        decision = GroundingDecision(
            allowed=False,
            reason=GroundingReason.BELOW_THRESHOLD,
            refusal="I don't know.",
            best_score=0.4,
            result_count=1,
            threshold=0.7,
        )

        assert decision.to_dict()["reason"] == "below_threshold"
        assert decision.to_dict()["allowed"] is False

    def test_decision_is_frozen(self) -> None:
        decision = GroundingDecision(allowed=True, reason=GroundingReason.GROUNDED, refusal="x")

        with pytest.raises(AttributeError):
            decision.allowed = False


class TestValidation:
    @pytest.mark.parametrize("threshold", [True, "0.7", float("nan"), float("inf"), []])
    def test_invalid_threshold(self, threshold: Any) -> None:
        with pytest.raises(ValidationError, match="threshold"):
            GroundingGate(threshold=threshold)

    def test_negative_threshold_is_allowed(self) -> None:
        assert GroundingGate(threshold=-0.5).threshold == -0.5

    def test_none_threshold_disables_score_gating(self) -> None:
        assert GroundingGate(threshold=None).threshold is None

    @pytest.mark.parametrize("refusal", ["", "   ", None, 5])
    def test_invalid_refusal(self, refusal: Any) -> None:
        with pytest.raises(ValidationError, match="refusal"):
            GroundingGate(refusal=refusal)

    def test_decision_rejects_non_boolean_allowed(self) -> None:
        with pytest.raises(ValidationError, match="allowed"):
            GroundingDecision(
                allowed=1,  # type: ignore[arg-type]
                reason=GroundingReason.GROUNDED,
                refusal="x",
            )

    def test_decision_rejects_invalid_reason(self) -> None:
        with pytest.raises(ValidationError, match="reason"):
            GroundingDecision(
                allowed=True,
                reason="grounded",  # type: ignore[arg-type]
                refusal="x",
            )

    @pytest.mark.parametrize(
        ("allowed", "reason"),
        [
            (True, GroundingReason.NO_RESULTS),
            (True, GroundingReason.BELOW_THRESHOLD),
            (True, GroundingReason.EMPTY_CONTEXT),
            (False, GroundingReason.GROUNDED),
        ],
    )
    def test_decision_rejects_allowed_reason_mismatch(
        self, allowed: bool, reason: GroundingReason
    ) -> None:
        with pytest.raises(ValidationError, match="allowed must be true"):
            GroundingDecision(allowed=allowed, reason=reason, refusal="x")

    @pytest.mark.parametrize("refusal", ["", "   ", None, 5])
    def test_decision_rejects_invalid_refusal(self, refusal: Any) -> None:
        with pytest.raises(ValidationError, match="refusal"):
            GroundingDecision(
                allowed=True,
                reason=GroundingReason.GROUNDED,
                refusal=refusal,
            )

    @pytest.mark.parametrize("best_score", [True, "0.9", float("nan"), float("inf")])
    def test_decision_rejects_invalid_best_score(self, best_score: Any) -> None:
        with pytest.raises(ValidationError, match="best_score"):
            GroundingDecision(
                allowed=True,
                reason=GroundingReason.GROUNDED,
                refusal="x",
                best_score=best_score,
            )

    @pytest.mark.parametrize("result_count", [-1, True, 1.5, "2"])
    def test_decision_rejects_invalid_result_count(self, result_count: Any) -> None:
        with pytest.raises(ValidationError, match="result_count"):
            GroundingDecision(
                allowed=True,
                reason=GroundingReason.GROUNDED,
                refusal="x",
                result_count=result_count,
            )

    @pytest.mark.parametrize("threshold", [True, "0.7", float("nan"), float("inf")])
    def test_decision_rejects_invalid_threshold(self, threshold: Any) -> None:
        with pytest.raises(ValidationError, match="threshold"):
            GroundingDecision(
                allowed=True,
                reason=GroundingReason.GROUNDED,
                refusal="x",
                threshold=threshold,
            )


class TestSettings:
    def test_from_settings_reads_similarity_threshold(self) -> None:
        gate = GroundingGate.from_settings(SimpleNamespace(similarity_threshold=0.42))

        assert gate.threshold == 0.42

    def test_from_settings_coerces_numeric_strings(self) -> None:
        gate = GroundingGate.from_settings(SimpleNamespace(similarity_threshold="0.55"))

        assert gate.threshold == 0.55

    def test_from_settings_preserves_none_threshold(self) -> None:
        gate = GroundingGate.from_settings(SimpleNamespace(similarity_threshold=None))

        assert gate.threshold is None

    def test_from_settings_falls_back_to_default(self) -> None:
        gate = GroundingGate.from_settings(SimpleNamespace())

        assert gate.threshold == DEFAULT_GROUNDING_THRESHOLD

    def test_from_settings_honours_refusal_override(self) -> None:
        gate = GroundingGate.from_settings(
            SimpleNamespace(similarity_threshold=0.5, refusal_message="No answer.")
        )

        assert gate.refusal == "No answer."

    def test_from_settings_uses_application_settings(self) -> None:
        gate = GroundingGate.from_settings(Settings(_env_file=None))

        assert gate.threshold == 0.7
        assert gate.refusal == DEFAULT_REFUSAL_MESSAGE

    def test_from_settings_defaults_to_application_settings(self) -> None:
        gate = GroundingGate.from_settings()

        assert gate.threshold == Settings().similarity_threshold


class TestEvaluate:
    def test_no_results_refuses(self) -> None:
        gate = GroundingGate(threshold=0.7)

        decision = gate.evaluate([])

        assert decision.allowed is False
        assert decision.refused is True
        assert decision.reason is GroundingReason.NO_RESULTS
        assert decision.best_score is None
        assert decision.result_count == 0
        assert decision.threshold == 0.7
        assert decision.refusal == DEFAULT_REFUSAL_MESSAGE

    def test_empty_generator_refuses(self) -> None:
        decision = GroundingGate().evaluate(iter(()))

        assert decision.reason is GroundingReason.NO_RESULTS
        assert decision.result_count == 0

    def test_below_threshold_refuses(self) -> None:
        gate = GroundingGate(threshold=0.7)

        decision = gate.evaluate([make_result(score=0.69)])

        assert decision.allowed is False
        assert decision.reason is GroundingReason.BELOW_THRESHOLD
        assert decision.best_score == 0.69
        assert decision.result_count == 1

    def test_exact_threshold_is_grounded(self) -> None:
        gate = GroundingGate(threshold=0.7)

        decision = gate.evaluate([make_result(score=0.7)])

        assert decision.allowed is True
        assert decision.reason is GroundingReason.GROUNDED
        assert decision.best_score == 0.7

    def test_above_threshold_is_grounded(self) -> None:
        decision = GroundingGate(threshold=0.5).evaluate([make_result(score=0.95)])

        assert decision.allowed is True
        assert decision.reason is GroundingReason.GROUNDED

    def test_best_score_is_used_across_results(self) -> None:
        results = [
            make_result("c1", "one", 0.2),
            make_result("c2", "two", 0.9),
            make_result("c3", "three", 0.5),
        ]

        decision = GroundingGate(threshold=0.7).evaluate(results)

        assert decision.allowed is True
        assert decision.best_score == 0.9
        assert decision.result_count == 3

    def test_best_score_ignores_result_order(self) -> None:
        results = [
            make_result("c1", "one", 0.3),
            make_result("c2", "two", 0.8),
        ]

        decision = GroundingGate(threshold=0.7).evaluate(reversed(results))

        assert decision.best_score == 0.8

    def test_none_threshold_allows_any_score(self) -> None:
        decision = GroundingGate(threshold=None).evaluate([make_result(score=0.0)])

        assert decision.allowed is True
        assert decision.threshold is None

    def test_negative_threshold_allows_negative_score(self) -> None:
        decision = GroundingGate(threshold=-0.5).evaluate([make_result(score=-0.2)])

        assert decision.allowed is True
        assert decision.best_score == -0.2

    def test_negative_score_below_positive_threshold_refuses(self) -> None:
        decision = GroundingGate(threshold=0.7).evaluate([make_result(score=-0.1)])

        assert decision.reason is GroundingReason.BELOW_THRESHOLD

    def test_custom_refusal_is_returned(self) -> None:
        gate = GroundingGate(threshold=0.7, refusal="Not enough context.")

        decision = gate.evaluate([])

        assert decision.refusal == "Not enough context."

    @pytest.mark.parametrize("results", [None, "nope", b"nope", 42])
    def test_invalid_results_iterable(self, results: Any) -> None:
        with pytest.raises(ValidationError, match="results must be an iterable"):
            GroundingGate().evaluate(results)

    def test_invalid_result_item(self) -> None:
        with pytest.raises(ValidationError, match="RetrievalResult"):
            GroundingGate().evaluate([object()])

    def test_invalid_context_type(self) -> None:
        with pytest.raises(ValidationError, match="context must be an AssembledContext"):
            GroundingGate().evaluate(
                [make_result()],
                context="not a context",  # type: ignore[arg-type]
            )

    def test_empty_context_refuses_even_with_results(self) -> None:
        decision = GroundingGate(threshold=0.7).evaluate(
            [make_result(score=0.9)], context=AssembledContext()
        )

        assert decision.allowed is False
        assert decision.reason is GroundingReason.EMPTY_CONTEXT
        assert decision.best_score == 0.9

    def test_non_empty_context_allows(self) -> None:
        decision = GroundingGate(threshold=0.7).evaluate(
            [make_result(score=0.9)], context=non_empty_context()
        )

        assert decision.allowed is True
        assert decision.reason is GroundingReason.GROUNDED

    def test_no_results_takes_precedence_over_empty_context(self) -> None:
        decision = GroundingGate().evaluate([], context=AssembledContext())

        assert decision.reason is GroundingReason.NO_RESULTS

    def test_below_threshold_takes_precedence_over_empty_context(self) -> None:
        decision = GroundingGate(threshold=0.7).evaluate(
            [make_result(score=0.1)], context=AssembledContext()
        )

        assert decision.reason is GroundingReason.BELOW_THRESHOLD


class TestEvaluateGroundingHelper:
    def test_helper_allows(self) -> None:
        decision = evaluate_grounding([make_result(score=0.9)], threshold=0.7)

        assert decision.allowed is True

    def test_helper_refuses(self) -> None:
        decision = evaluate_grounding([], refusal="No context.")

        assert decision.refused is True
        assert decision.refusal == "No context."

    def test_helper_accepts_context(self) -> None:
        decision = evaluate_grounding(
            [make_result(score=0.9)],
            context=AssembledContext(),
            threshold=0.7,
        )

        assert decision.reason is GroundingReason.EMPTY_CONTEXT


class TestNoLlmCalls:
    def test_refused_decision_returns_refusal_without_calling_llm(self) -> None:
        calls: list[str] = []

        def fake_llm(prompt: str) -> str:
            calls.append(prompt)
            return "answer"

        decision = GroundingGate(threshold=0.7).evaluate([make_result(score=0.1)])
        answer = decision.refusal if decision.refused else fake_llm("prompt")

        assert answer == DEFAULT_REFUSAL_MESSAGE
        assert calls == []

    def test_gate_has_no_client_dependency(self) -> None:
        gate = GroundingGate()

        assert not hasattr(gate, "client")
        assert not hasattr(gate, "chat")


class TestPromptIntegration:
    def test_grounded_context_renders_citation_prompt(self) -> None:
        result = make_result("c1", "Overlap keeps 50 tokens.", 0.95, source="guide.md", page=2)
        assembled = ContextAssembler(max_tokens=200, tokenizer=CharTokenizer()).assemble([result])

        decision = GroundingGate(threshold=0.7).evaluate([result], context=assembled)
        prompt = PromptTemplates().render_user("How much overlap is used?", assembled.text)

        assert decision.allowed is True
        assert "[guide.md, 2]" in prompt
        assert "Overlap keeps 50 tokens." in prompt

    def test_low_score_uses_prompt_refusal(self) -> None:
        result = make_result("c1", "Barely relevant.", 0.2, source="a.md")
        assembled = ContextAssembler(max_tokens=200, tokenizer=CharTokenizer()).assemble([result])

        decision = GroundingGate(threshold=0.7).evaluate([result], context=assembled)

        assert decision.reason is GroundingReason.BELOW_THRESHOLD
        assert decision.refusal == PromptTemplates().refusal

    def test_whitespace_only_chunk_yields_empty_context_refusal(self) -> None:
        result = make_result("c1", "   ", 0.9, source="a.md")
        assembled = ContextAssembler(max_tokens=200, tokenizer=CharTokenizer()).assemble([result])

        decision = GroundingGate(threshold=0.7).evaluate([result], context=assembled)

        assert assembled.is_empty is True
        assert decision.reason is GroundingReason.EMPTY_CONTEXT

    def test_budget_dropped_chunk_yields_empty_context_refusal(self) -> None:
        result = make_result("c1", "abcdef", 0.9, source="a.md")
        assembled = ContextAssembler(max_tokens=4, tokenizer=CharTokenizer()).assemble([result])

        decision = GroundingGate(threshold=0.7).evaluate([result], context=assembled)

        assert assembled.is_empty is True
        assert decision.reason is GroundingReason.EMPTY_CONTEXT

    def test_no_retrieval_and_no_context_uses_refusal(self) -> None:
        assembled = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer()).assemble([])

        decision = GroundingGate(threshold=0.7).evaluate([], context=assembled)

        assert decision.refused is True
        assert decision.refusal == DEFAULT_REFUSAL_MESSAGE
