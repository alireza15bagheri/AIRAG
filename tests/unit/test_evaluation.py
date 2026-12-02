"""
Unit tests for the retrieval evaluation harness (step 6.4).

Covers metrics, JSONL fixtures, the deterministic fixture retriever, report
formatting and the CLI with optional baseline regression checking.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval import Retriever
from src.airag.retrieval.evaluation import (
    EvalCase,
    EvalCaseResult,
    EvaluationReport,
    FixtureRetriever,
    create_parser,
    evaluate,
    format_report,
    load_cases,
    main,
)

FIXTURE = Path("tests/fixtures/queries.jsonl")


class TestEvalCase:
    def test_from_dict_and_to_dict(self) -> None:
        case = EvalCase.from_dict(
            {
                "query": "q",
                "relevant_ids": ["a", "b"],
                "candidates": ["a", "x", "b"],
            }
        )
        assert case.query == "q"
        assert case.relevant_ids == ("a", "b")
        assert case.candidates == ("a", "x", "b")
        assert case.to_dict()["relevant_ids"] == ["a", "b"]

    @pytest.mark.parametrize(
        "data",
        [
            {"query": "", "relevant_ids": ["a"]},
            {"relevant_ids": ["a"]},
            {"query": "q", "relevant_ids": "a"},
            {"query": "q", "relevant_ids": [1]},
            {"query": "q", "relevant_ids": ["a"], "candidates": "a"},
        ],
    )
    def test_invalid_records(self, data: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            EvalCase.from_dict(data)


class TestMetrics:
    def _report(self, case: EvalCase, k: int = 3) -> EvaluationReport:
        return evaluate(FixtureRetriever.from_cases([case]), [case], k=k)

    def test_recall_precision_and_rr(self) -> None:
        case = EvalCase("q", ("a", "b"), ("a", "x", "b"))
        result = self._report(case).cases[0]

        assert result.recall_at_k == pytest.approx(1.0)
        assert result.precision_at_k == pytest.approx(2 / 3)
        assert result.reciprocal_rank == pytest.approx(1.0)
        assert result.hit is True

    def test_relevant_at_second_position(self) -> None:
        case = EvalCase("q", ("a",), ("x", "a"))
        result = self._report(case).cases[0]
        assert result.reciprocal_rank == pytest.approx(0.5)
        assert result.recall_at_k == pytest.approx(1.0)

    def test_empty_retrieval(self) -> None:
        case = EvalCase("q", ("a",), ())
        result = self._report(case).cases[0]
        assert result.recall_at_k == 0.0
        assert result.precision_at_k == 0.0
        assert result.reciprocal_rank == 0.0
        assert result.hit is False

    def test_duplicates_do_not_double_count(self) -> None:
        case = EvalCase("q", ("a", "b"), ("a", "a", "b"))
        result = self._report(case).cases[0]
        assert result.recall_at_k == pytest.approx(1.0)
        assert result.precision_at_k == pytest.approx(2 / 3)

    def test_k_limits_candidates(self) -> None:
        case = EvalCase("q", ("a",), ("x", "y", "a"))
        result = evaluate(FixtureRetriever.from_cases([case]), [case], k=2).cases[0]
        assert result.retrieved_ids == ("x", "y")
        assert result.recall_at_k == 0.0

    @pytest.mark.parametrize("invalid", [0, -1, True, 1.5, "3"])
    def test_invalid_k(self, invalid: Any) -> None:
        with pytest.raises(ValidationError, match="positive integer"):
            evaluate(FixtureRetriever({}), [], k=invalid)

    def test_report_aggregates_and_serializes(self) -> None:
        cases = [
            EvalCase("one", ("a",), ("a",)),
            EvalCase("two", ("b",), ("x", "b")),
        ]
        report = evaluate(FixtureRetriever.from_cases(cases), cases, k=2)

        assert report.mean_recall_at_k == pytest.approx(1.0)
        assert report.mean_precision_at_k == pytest.approx(0.75)
        assert report.mrr == pytest.approx(0.75)
        payload = report.to_dict()
        assert json.loads(json.dumps(payload)) == payload
        assert payload["mrr"] == pytest.approx(0.75)

    def test_empty_report_metrics_are_zero(self) -> None:
        report = EvaluationReport(k=5)
        assert report.mean_recall_at_k == 0.0
        assert report.mean_precision_at_k == 0.0
        assert report.mrr == 0.0


class TestFixtures:
    def test_load_committed_fixture(self) -> None:
        cases = load_cases(FIXTURE)
        assert len(cases) == 3
        assert cases[0].query == "how do I set up RAG?"
        assert cases[0].relevant_ids == ("setup:0", "setup:1")

    def test_missing_fixture(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="not found"):
            load_cases(tmp_path / "missing.jsonl")

    def test_invalid_json(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.jsonl"
        path.write_text("not-json\n", encoding="utf-8")
        with pytest.raises(ValidationError, match="Invalid JSON"):
            load_cases(path)

    def test_non_object_record(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.jsonl"
        path.write_text("[]\n", encoding="utf-8")
        with pytest.raises(ValidationError, match="JSON object"):
            load_cases(path)

    def test_invalid_record(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.jsonl"
        path.write_text('{"query": "q", "relevant_ids": "a"}\n', encoding="utf-8")
        with pytest.raises(ValidationError, match="relevant_ids"):
            load_cases(path)

    def test_blank_lines_are_skipped(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text(
            '\n{"query": "q", "relevant_ids": ["a"], "candidates": ["a"]}\n\n',
            encoding="utf-8",
        )
        assert len(load_cases(path)) == 1

    def test_empty_fixture_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.jsonl"
        path.write_text("\n\n", encoding="utf-8")
        with pytest.raises(ValidationError, match="no cases"):
            load_cases(path)

    def test_fixture_retriever_conforms_to_protocol(self) -> None:
        assert isinstance(FixtureRetriever({}), Retriever)


class TestCli:
    def test_default_report(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main([]) == 0
        out = capsys.readouterr().out
        assert "Retrieval Evaluation" in out
        assert "MRR: 0.833" in out

    def test_json_report(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["--json", "--k", "3"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["k"] == 3
        assert payload["mean_recall_at_k"] == pytest.approx(1.0)
        assert payload["mrr"] == pytest.approx(0.8333333333333334)

    def test_baseline_pass(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        baseline = tmp_path / "baseline.json"
        baseline.write_text(json.dumps({"mrr": 0.8}), encoding="utf-8")
        assert main(["--baseline", str(baseline)]) == 0
        capsys.readouterr()

    def test_baseline_regression(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        baseline = tmp_path / "baseline.json"
        baseline.write_text(json.dumps({"mrr": 0.9}), encoding="utf-8")
        assert main(["--baseline", str(baseline)]) == 1
        assert "MRR regression" in capsys.readouterr().err

    def test_baseline_with_tolerance(self, tmp_path: Path) -> None:
        baseline = tmp_path / "baseline.json"
        baseline.write_text(json.dumps({"mrr": 0.9}), encoding="utf-8")
        assert main(["--baseline", str(baseline), "--tolerance", "0.1"]) == 0

    def test_invalid_baseline(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        baseline = tmp_path / "baseline.json"
        baseline.write_text("not-json", encoding="utf-8")
        assert main(["--baseline", str(baseline)]) == 1
        assert "invalid baseline" in capsys.readouterr().err

    def test_missing_fixture_exits_one(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["--fixture", str(tmp_path / "none.jsonl")]) == 1
        assert "Error:" in capsys.readouterr().err

    def test_parser_defaults(self) -> None:
        args = create_parser().parse_args([])
        assert args.k is None
        assert args.config is None
        assert args.fixture == FIXTURE


class TestPackageExports:
    def test_reexports(self) -> None:
        import src.airag.retrieval as retrieval_package

        assert retrieval_package.evaluate is evaluate
        assert retrieval_package.EvalCase is EvalCase
        assert retrieval_package.EvaluationReport is EvaluationReport
        assert retrieval_package.EvalCaseResult is EvalCaseResult
        assert retrieval_package.FixtureRetriever is FixtureRetriever
        assert retrieval_package.format_report is format_report
        assert retrieval_package.load_cases is load_cases
