"""Unit tests for performance measurement helpers (step 11.5).

All measurements use a scripted clock and fake services/pipelines, so the
tests are deterministic, fast and model-free.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.airag.ingestion.exceptions import ValidationError
from src.airag.performance import (
    DEFAULT_INGESTION_TARGET_CHUNKS_PER_SECOND,
    DEFAULT_QUERY_P95_TARGET_MS,
    DEFAULT_REFUSAL_P95_TARGET_MS,
    IngestionThroughputReport,
    QueryLatencyReport,
    measure_ingestion_throughput,
    measure_query_latency,
)


class ScriptedClock:
    """Return pre-scripted timestamps and count calls."""

    def __init__(self, values: list[Any]) -> None:
        self._values = iter(values)
        self.calls = 0

    def __call__(self) -> Any:
        self.calls += 1
        return next(self._values)


class FakeAnswerService:
    """Async service recording questions and optionally raising."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.questions: list[str] = []

    async def answer(self, question: str) -> str:
        self.questions.append(question)
        if self.error is not None:
            raise self.error
        return "answer"


@dataclass
class FakeRunResult:
    files: int = 2
    succeeded: int = 1
    failed: int = 1
    chunks: int = 20


class FakePipeline:
    """Ingestion pipeline stand-in recording paths and returning a result."""

    def __init__(
        self,
        result: Any = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result if result is not None else FakeRunResult()
        self.error = error
        self.paths: list[Any] = []

    def ingest(self, path: Any) -> Any:
        self.paths.append(path)
        if self.error is not None:
            raise self.error
        return self.result


class TestDefaults:
    def test_documented_targets_are_exposed(self) -> None:
        assert DEFAULT_QUERY_P95_TARGET_MS == 5000.0
        assert DEFAULT_REFUSAL_P95_TARGET_MS == 500.0
        assert DEFAULT_INGESTION_TARGET_CHUNKS_PER_SECOND == 10.0


class TestMeasureQueryLatency:
    async def test_reports_percentiles_and_meets_target(self) -> None:
        service = FakeAnswerService()
        clock = ScriptedClock([10.0, 10.1, 20.0, 20.2, 30.0, 30.4])

        report = await measure_query_latency(
            service,
            ["q1", "q2", "q3"],
            clock=clock,
            target_p95_ms=400.0,
        )

        assert isinstance(report, QueryLatencyReport)
        assert service.questions == ["q1", "q2", "q3"]
        assert clock.calls == 6
        assert report.samples == 3
        assert report.total_ms == pytest.approx(700.0)
        assert report.min_ms == pytest.approx(100.0)
        assert report.max_ms == pytest.approx(400.0)
        assert report.average_ms == pytest.approx(700.0 / 3)
        assert report.p50_ms == pytest.approx(200.0)
        assert report.p95_ms == pytest.approx(400.0)
        assert report.target_p95_ms == 400.0
        assert report.met_target is True

    async def test_misses_target_when_p95_exceeds_budget(self) -> None:
        service = FakeAnswerService()
        clock = ScriptedClock([0.0, 0.1, 1.0, 1.2, 2.0, 2.4])

        report = await measure_query_latency(
            service,
            ["q1", "q2", "q3"],
            clock=clock,
            target_p95_ms=150.0,
        )

        assert report.p95_ms == pytest.approx(400.0)
        assert report.met_target is False
        payload = report.to_dict()
        assert payload == {
            "samples": 3,
            "total_ms": pytest.approx(700.0),
            "min_ms": pytest.approx(100.0),
            "max_ms": pytest.approx(400.0),
            "average_ms": pytest.approx(700.0 / 3),
            "p50_ms": pytest.approx(200.0),
            "p95_ms": pytest.approx(400.0),
            "target_p95_ms": 150.0,
            "met_target": False,
        }
        json.dumps(payload)

    async def test_service_errors_propagate(self) -> None:
        service = FakeAnswerService(error=RuntimeError("query boom"))

        with pytest.raises(RuntimeError, match="query boom"):
            await measure_query_latency(service, ["q"])

    @pytest.mark.parametrize("service", [None, object(), SimpleNamespace(answer=1)])
    async def test_rejects_invalid_service(self, service: Any) -> None:
        with pytest.raises(ValidationError, match="service must expose"):
            await measure_query_latency(service, ["q"])

    @pytest.mark.parametrize(
        "questions",
        [None, "", b"q", [], ["q", ""], ["q", "   "], [123]],
    )
    async def test_rejects_invalid_questions(self, questions: Any) -> None:
        with pytest.raises(ValidationError, match="questions"):
            await measure_query_latency(FakeAnswerService(), questions)

    @pytest.mark.parametrize("clock", [None, 42, "clock"])
    async def test_rejects_non_callable_clock(self, clock: Any) -> None:
        with pytest.raises(ValidationError, match="clock must be callable"):
            await measure_query_latency(
                FakeAnswerService(), ["q"], clock=clock
            )

    async def test_rejects_backwards_clock(self) -> None:
        clock = ScriptedClock([2.0, 1.0])

        with pytest.raises(ValidationError, match="non-decreasing"):
            await measure_query_latency(FakeAnswerService(), ["q"], clock=clock)

    async def test_rejects_non_numeric_clock(self) -> None:
        clock = ScriptedClock([object(), object()])

        with pytest.raises(ValidationError, match="finite numbers"):
            await measure_query_latency(FakeAnswerService(), ["q"], clock=clock)

    async def test_rejects_non_finite_clock(self) -> None:
        clock = ScriptedClock([0.0, float("inf")])

        with pytest.raises(ValidationError, match="non-decreasing finite"):
            await measure_query_latency(FakeAnswerService(), ["q"], clock=clock)

    @pytest.mark.parametrize(
        "target", [0, -1.0, True, float("nan"), float("inf"), "500"]
    )
    async def test_rejects_invalid_target(self, target: Any) -> None:
        with pytest.raises(ValidationError, match="target_p95_ms"):
            await measure_query_latency(
                FakeAnswerService(), ["q"], target_p95_ms=target
            )


class TestMeasureIngestionThroughput:
    def test_reports_rate_for_positive_elapsed_time(self) -> None:
        pipeline = FakePipeline()
        clock = ScriptedClock([100.0, 102.0])

        report = measure_ingestion_throughput(
            pipeline,
            "docs",
            clock=clock,
            target_chunks_per_second=10.0,
        )

        assert isinstance(report, IngestionThroughputReport)
        assert pipeline.paths == ["docs"]
        assert report.files == 2
        assert report.succeeded == 1
        assert report.failed == 1
        assert report.chunks == 20
        assert report.elapsed_seconds == pytest.approx(2.0)
        assert report.chunks_per_second == pytest.approx(10.0)
        assert report.target_chunks_per_second == 10.0
        assert report.met_target is True
        payload = report.to_dict()
        assert payload == {
            "files": 2,
            "succeeded": 1,
            "failed": 1,
            "chunks": 20,
            "elapsed_seconds": pytest.approx(2.0),
            "chunks_per_second": pytest.approx(10.0),
            "target_chunks_per_second": 10.0,
            "met_target": True,
        }
        json.dumps(payload)

    def test_misses_target_when_rate_is_below_budget(self) -> None:
        pipeline = FakePipeline(FakeRunResult(files=1, succeeded=1, failed=0, chunks=5))
        clock = ScriptedClock([0.0, 1.0])

        report = measure_ingestion_throughput(
            pipeline,
            Path("docs"),
            clock=clock,
            target_chunks_per_second=10.0,
        )

        assert report.chunks_per_second == pytest.approx(5.0)
        assert report.met_target is False

    def test_zero_chunks_never_meets_target(self) -> None:
        pipeline = FakePipeline(FakeRunResult(files=0, succeeded=0, failed=0, chunks=0))
        clock = ScriptedClock([0.0, 1.0])

        report = measure_ingestion_throughput(pipeline, "docs", clock=clock)

        assert report.chunks == 0
        assert report.chunks_per_second == 0.0
        assert report.met_target is False

    def test_zero_elapsed_time_reports_zero_rate(self) -> None:
        pipeline = FakePipeline()
        clock = ScriptedClock([5.0, 5.0])

        report = measure_ingestion_throughput(pipeline, "docs", clock=clock)

        assert report.elapsed_seconds == 0.0
        assert report.chunks_per_second == 0.0
        assert report.met_target is False

    def test_missing_result_fields_default_to_zero(self) -> None:
        pipeline = FakePipeline(SimpleNamespace())
        clock = ScriptedClock([0.0, 1.0])

        report = measure_ingestion_throughput(pipeline, "docs", clock=clock)

        assert report.files == 0
        assert report.succeeded == 0
        assert report.failed == 0
        assert report.chunks == 0
        assert report.met_target is False

    def test_pipeline_errors_propagate(self) -> None:
        pipeline = FakePipeline(error=RuntimeError("ingest boom"))

        with pytest.raises(RuntimeError, match="ingest boom"):
            measure_ingestion_throughput(pipeline, "docs")

    @pytest.mark.parametrize("pipeline", [None, object(), SimpleNamespace(ingest=1)])
    def test_rejects_invalid_pipeline(self, pipeline: Any) -> None:
        with pytest.raises(ValidationError, match="pipeline must expose"):
            measure_ingestion_throughput(pipeline, "docs")

    @pytest.mark.parametrize("path", [None, 42, "", "   ", b"docs"])
    def test_rejects_invalid_path(self, path: Any) -> None:
        with pytest.raises(ValidationError, match="path must be"):
            measure_ingestion_throughput(FakePipeline(), path)

    @pytest.mark.parametrize("clock", [None, 42, "clock"])
    def test_rejects_non_callable_clock(self, clock: Any) -> None:
        with pytest.raises(ValidationError, match="clock must be callable"):
            measure_ingestion_throughput(FakePipeline(), "docs", clock=clock)

    @pytest.mark.parametrize(
        "target", [0, -1.0, True, float("nan"), float("inf"), "10"]
    )
    def test_rejects_invalid_target(self, target: Any) -> None:
        with pytest.raises(ValidationError, match="target_chunks_per_second"):
            measure_ingestion_throughput(
                FakePipeline(), "docs", target_chunks_per_second=target
            )

    @pytest.mark.parametrize(
        ("values", "message"),
        [
            ([2.0, 1.0], "non-decreasing"),
            ([0.0, float("nan")], "non-decreasing finite"),
            ([object(), object()], "finite numbers"),
        ],
    )
    def test_rejects_invalid_clock_values(
        self, values: list[Any], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            measure_ingestion_throughput(
                FakePipeline(), "docs", clock=ScriptedClock(values)
            )
