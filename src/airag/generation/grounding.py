"""
Grounding gate for generated answers (step 7.4).

The gate enforces the project's central rule: answer only when retrieval found
something relevant, otherwise return the refusal without ever contacting the
LLM. It is deliberately a pure decision object:

    * no results                -> ``no_results``
    * best score below threshold -> ``below_threshold``
    * assembled context empty   -> ``empty_context`` (optional 7.3 check)
    * otherwise                 -> ``grounded``

``GroundingGate`` has no client dependency, so the "zero LLM calls" guarantee
is structural rather than a convention. The 7.5 generation service is expected
to do::

    decision = gate.evaluate(results, context=assembled)
    if decision.refused:
        return decision.refusal
    ...build prompt and call the LLM...

The default threshold reuses ``Settings.similarity_threshold`` (the retrieval
score threshold) through ``GroundingGate.from_settings()``; a caller can still
override it explicitly.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

from src.airag.generation.context import AssembledContext
from src.airag.generation.prompts import DEFAULT_REFUSAL_MESSAGE
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import RetrievalResult

DEFAULT_GROUNDING_THRESHOLD: Final = 0.7


class GroundingReason(str, Enum):
    """Why a grounding decision was allowed or refused."""

    GROUNDED = "grounded"
    NO_RESULTS = "no_results"
    BELOW_THRESHOLD = "below_threshold"
    EMPTY_CONTEXT = "empty_context"


@dataclass(frozen=True, slots=True)
class GroundingDecision:
    """Immutable outcome of a grounding check.

    Attributes:
        allowed: Whether the caller may prompt the LLM.
        reason: Machine-readable explanation (see ``GroundingReason``).
        refusal: Exact answer to return when ``allowed`` is false.
        best_score: Highest retrieval score considered, when any results existed.
        result_count: Number of retrieval results supplied.
        threshold: Score threshold used, or ``None`` when score gating is disabled.
    """

    allowed: bool
    reason: GroundingReason
    refusal: str
    best_score: float | None = None
    result_count: int = 0
    threshold: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.allowed, bool):
            raise ValidationError("allowed must be a boolean")
        if not isinstance(self.reason, GroundingReason):
            raise ValidationError("reason must be a GroundingReason")
        if self.allowed != (self.reason is GroundingReason.GROUNDED):
            raise ValidationError("allowed must be true exactly when reason is grounded")
        if not isinstance(self.refusal, str) or not self.refusal.strip():
            raise ValidationError("refusal must be a non-empty string")
        if self.best_score is not None:
            _validate_number("best_score", self.best_score)
        if (
            isinstance(self.result_count, bool)
            or not isinstance(self.result_count, int)
            or self.result_count < 0
        ):
            raise ValidationError("result_count must be a non-negative integer")
        if self.threshold is not None:
            _validate_number("threshold", self.threshold)

    @property
    def refused(self) -> bool:
        """Whether the caller must return ``refusal`` instead of calling the LLM."""
        return not self.allowed

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view for the future API layer."""
        return {
            "allowed": self.allowed,
            "reason": self.reason.value,
            "refusal": self.refusal,
            "best_score": self.best_score,
            "result_count": self.result_count,
            "threshold": self.threshold,
        }


@dataclass(slots=True)
class GroundingGate:
    """Decide whether retrieved results are strong enough to answer.

    Attributes:
        threshold: Minimum acceptable best score; ``None`` disables score gating.
        refusal: Exact refusal answer returned when the gate refuses.
    """

    threshold: float | None = DEFAULT_GROUNDING_THRESHOLD
    refusal: str = DEFAULT_REFUSAL_MESSAGE

    def __post_init__(self) -> None:
        if self.threshold is not None:
            _validate_number("threshold", self.threshold)
        if not isinstance(self.refusal, str) or not self.refusal.strip():
            raise ValidationError("refusal must be a non-empty string")

    @classmethod
    def from_settings(cls, settings: Any | None = None) -> GroundingGate:
        """Build a gate from application settings.

        ``similarity_threshold`` is the existing retrieval knob, so the gate
        does not introduce a second, silently divergent threshold. A settings
        object may still provide an optional ``refusal_message`` override,
        mirroring ``PromptTemplates.from_settings``.
        """
        if settings is None:
            from src.airag.config import settings as app_settings

            settings = app_settings

        raw_threshold = getattr(settings, "similarity_threshold", DEFAULT_GROUNDING_THRESHOLD)
        threshold = None if raw_threshold is None else float(raw_threshold)
        return cls(
            threshold=threshold,
            refusal=str(getattr(settings, "refusal_message", DEFAULT_REFUSAL_MESSAGE)),
        )

    def evaluate(
        self,
        results: Iterable[RetrievalResult],
        *,
        context: AssembledContext | None = None,
    ) -> GroundingDecision:
        """Return whether ``results`` are sufficient to ground an answer.

        Args:
            results: Ranked retrieval results from Stage B.
            context: Optional assembled context (step 7.3). When supplied, an
                empty context also triggers refusal even if raw results exist,
                covering whitespace-only or budget-dropped chunks.

        Returns:
            A ``GroundingDecision``; the caller must return ``decision.refusal``
            without prompting when ``decision.refused`` is true.
        """
        candidates = _coerce_results(results)
        if context is not None and not isinstance(context, AssembledContext):
            raise ValidationError("context must be an AssembledContext or None")

        result_count = len(candidates)
        if not candidates:
            return self._refuse(GroundingReason.NO_RESULTS, None, result_count)

        best_score = max(result.score for result in candidates)
        if self.threshold is not None and best_score < self.threshold:
            return self._refuse(GroundingReason.BELOW_THRESHOLD, best_score, result_count)
        if context is not None and context.is_empty:
            return self._refuse(GroundingReason.EMPTY_CONTEXT, best_score, result_count)
        return GroundingDecision(
            allowed=True,
            reason=GroundingReason.GROUNDED,
            refusal=self.refusal,
            best_score=best_score,
            result_count=result_count,
            threshold=self.threshold,
        )

    def _refuse(
        self,
        reason: GroundingReason,
        best_score: float | None,
        result_count: int,
    ) -> GroundingDecision:
        return GroundingDecision(
            allowed=False,
            reason=reason,
            refusal=self.refusal,
            best_score=best_score,
            result_count=result_count,
            threshold=self.threshold,
        )


def evaluate_grounding(
    results: Iterable[RetrievalResult],
    *,
    context: AssembledContext | None = None,
    threshold: float | None = DEFAULT_GROUNDING_THRESHOLD,
    refusal: str = DEFAULT_REFUSAL_MESSAGE,
) -> GroundingDecision:
    """Convenience wrapper around ``GroundingGate.evaluate``."""
    return GroundingGate(threshold=threshold, refusal=refusal).evaluate(results, context=context)


def _coerce_results(results: Iterable[RetrievalResult]) -> list[RetrievalResult]:
    if results is None or isinstance(results, (str, bytes)):
        raise ValidationError("results must be an iterable of RetrievalResult")
    try:
        items = list(results)
    except TypeError as e:
        raise ValidationError("results must be an iterable of RetrievalResult") from e
    for item in items:
        if not isinstance(item, RetrievalResult):
            raise ValidationError(
                f"results must contain only RetrievalResult objects, got {type(item).__name__}"
            )
    return items


def _validate_number(name: str, value: Any) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValidationError(f"{name} must be a number or None")
    if not math.isfinite(float(value)):
        raise ValidationError(f"{name} must be finite")


__all__ = [
    "DEFAULT_GROUNDING_THRESHOLD",
    "GroundingDecision",
    "GroundingGate",
    "GroundingReason",
    "evaluate_grounding",
]
