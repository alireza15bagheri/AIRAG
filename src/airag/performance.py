"""Performance measurement helpers and targets (step 11.5).

These small dependency-free helpers measure query latency percentiles and
ingestion throughput using injectable services and clocks. Unit tests inject a
scripted clock so measurements are deterministic and model-free; production
runs measure real ``GenerationService`` / ``IngestionPipeline`` instances with
``time.perf_counter``.

Targets live here as defaults and are documented with their measurement
method and local baseline in ``docs/PERFORMANCE.md``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.airag.ingestion.exceptions import ValidationError
from src.airag.ingestion.metrics import QUERY_SECONDS, MetricsRegistry

# Reference targets for a warm, single-worker local CPU deployment.
DEFAULT_QUERY_P95_TARGET_MS = 5000.0
DEFAULT_REFUSAL_P95_TARGET_MS = 500.0
DEFAULT_INGESTION_TARGET_CHUNKS_PER_SECOND = 10.0


@dataclass(frozen=True, slots=True)
class QueryLatencyReport:
    """Latency summary for measured query calls, in milliseconds."""

    samples: int
    total_ms: float
    min_ms: float
    max_ms: float
    average_ms: float
    p50_ms: float
    p95_ms: float
    target_p95_ms: float

    @property
    def met_target(self) -> bool:
        """Whether at least one query was measured and p95 meets the target."""
        return self.samples > 0 and self.p95_ms <= self.target_p95_ms

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report."""
        return {
            "samples": self.samples,
            "total_ms": self.total_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "average_ms": self.average_ms,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "target_p95_ms": self.target_p95_ms,
            "met_target": self.met_target,
        }


@dataclass(frozen=True, slots=True)
class IngestionThroughputReport:
    """Throughput summary for one ingestion run."""

    files: int
    succeeded: int
    failed: int
    chunks: int
    elapsed_seconds: float
    chunks_per_second: float
    target_chunks_per_second: float

    @property
    def met_target(self) -> bool:
        """Whether chunks were processed and the rate meets the target."""
        return (
            self.chunks > 0
            and self.chunks_per_second >= self.target_chunks_per_second
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report."""
        return {
            "files": self.files,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "chunks": self.chunks,
            "elapsed_seconds": self.elapsed_seconds,
            "chunks_per_second": self.chunks_per_second,
            "target_chunks_per_second": self.target_chunks_per_second,
            "met_target": self.met_target,
        }


def _validate_positive_number(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValidationError(f"{name} must be a finite positive number")
    return float(value)


def _validate_clock(clock: Any) -> None:
    if not callable(clock):
        raise ValidationError("clock must be callable")


def _elapsed_seconds(started: Any, finished: Any) -> float:
    try:
        elapsed = float(finished) - float(started)
    except (TypeError, ValueError) as exc:
        raise ValidationError("clock must return finite numbers") from exc
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValidationError("clock must return non-decreasing finite numbers")
    return elapsed


async def measure_query_latency(
    service: Any,
    questions: Sequence[str],
    *,
    clock: Callable[[], float] = time.perf_counter,
    target_p95_ms: float = DEFAULT_QUERY_P95_TARGET_MS,
) -> QueryLatencyReport:
    """Measure ``service.answer(question)`` latency over ``questions``.

    Args:
        service: Object exposing async ``answer(question, ...)``.
        questions: Non-empty sequence of non-empty question strings.
        clock: Monotonic clock function; injected in tests.
        target_p95_ms: p95 latency budget in milliseconds.

    Returns:
        A ``QueryLatencyReport`` with p50/p95 and target status.

    Raises:
        ValidationError: If inputs are invalid or the clock moves backwards.
    """
    if service is None or not callable(getattr(service, "answer", None)):
        raise ValidationError(
            "service must expose a callable answer(question) method"
        )
    if isinstance(questions, (str, bytes)) or not isinstance(questions, Sequence):
        raise ValidationError(
            "questions must be a sequence of non-empty strings"
        )
    if not questions:
        raise ValidationError("questions must not be empty")
    for question in questions:
        if not isinstance(question, str) or not question.strip():
            raise ValidationError(
                "questions must contain non-empty strings"
            )
    _validate_clock(clock)
    target = _validate_positive_number(target_p95_ms, "target_p95_ms")

    registry = MetricsRegistry()
    for question in questions:
        started = clock()
        await service.answer(question)
        elapsed = _elapsed_seconds(started, clock())
        registry.observe(QUERY_SECONDS, elapsed)

    stats = registry.histogram(QUERY_SECONDS)
    return QueryLatencyReport(
        samples=stats.count,
        total_ms=stats.total * 1000.0,
        min_ms=stats.minimum * 1000.0,
        max_ms=stats.maximum * 1000.0,
        average_ms=stats.average * 1000.0,
        p50_ms=stats.p50 * 1000.0,
        p95_ms=stats.p95 * 1000.0,
        target_p95_ms=target,
    )


def measure_ingestion_throughput(
    pipeline: Any,
    path: str | Path,
    *,
    clock: Callable[[], float] = time.perf_counter,
    target_chunks_per_second: float = DEFAULT_INGESTION_TARGET_CHUNKS_PER_SECOND,
) -> IngestionThroughputReport:
    """Time one ``pipeline.ingest(path)`` run and compute chunks/second.

    Args:
        pipeline: Object exposing ``ingest(path)`` returning pipeline counts.
        path: File or directory to ingest.
        clock: Monotonic clock function; injected in tests.
        target_chunks_per_second: Throughput budget in chunks per second.

    Returns:
        An ``IngestionThroughputReport`` with the measured rate and status.

    Raises:
        ValidationError: If inputs are invalid or the clock moves backwards.
    """
    if pipeline is None or not callable(getattr(pipeline, "ingest", None)):
        raise ValidationError(
            "pipeline must expose a callable ingest(path) method"
        )
    if not isinstance(path, (str, Path)):
        raise ValidationError("path must be a string or Path")
    if isinstance(path, str) and not path.strip():
        raise ValidationError("path must be a non-empty path")
    _validate_clock(clock)
    target = _validate_positive_number(
        target_chunks_per_second, "target_chunks_per_second"
    )

    started = clock()
    result = pipeline.ingest(path)
    elapsed = _elapsed_seconds(started, clock())
    files = int(getattr(result, "files", 0) or 0)
    succeeded = int(getattr(result, "succeeded", 0) or 0)
    failed = int(getattr(result, "failed", 0) or 0)
    chunks = int(getattr(result, "chunks", 0) or 0)
    chunks_per_second = chunks / elapsed if elapsed > 0 else 0.0
    return IngestionThroughputReport(
        files=files,
        succeeded=succeeded,
        failed=failed,
        chunks=chunks,
        elapsed_seconds=elapsed,
        chunks_per_second=chunks_per_second,
        target_chunks_per_second=target,
    )


__all__ = [
    "DEFAULT_INGESTION_TARGET_CHUNKS_PER_SECOND",
    "DEFAULT_QUERY_P95_TARGET_MS",
    "DEFAULT_REFUSAL_P95_TARGET_MS",
    "IngestionThroughputReport",
    "QueryLatencyReport",
    "measure_ingestion_throughput",
    "measure_query_latency",
]
