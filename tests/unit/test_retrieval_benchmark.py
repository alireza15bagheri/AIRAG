"""
Unit tests for retrieval strategy benchmarking and A/B reports (step 10.5).

Covers metric deltas and verdicts, baseline ordering and validation, config
factory injection, plain-text/Markdown/JSON rendering, the CLI, package exports
and a deterministic Stage B comparison of the four advanced strategies.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import src.airag.retrieval as retrieval_package
import src.airag.retrieval.benchmark as benchmark_module
from src.airag.ingestion.config import IngestionConfig, load_config
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    FixtureRetriever,
    HybridRetriever,
    MultiQueryRetriever,
    ParentExpandingRetriever,
    RerankingRetriever,
    RetrievalResult,
    Retriever,
    compare_retrievers,
    load_cases,
)
from src.airag.retrieval.benchmark import (
    BenchmarkReport,
    StrategyReport,
    compare_configs,
    create_parser,
    format_benchmark,
    main,
    render_markdown,
)
from src.airag.retrieval.evaluation import EvalCase, EvalCaseResult, EvaluationReport

FIXTURE = Path("tests/fixtures/queries.jsonl")
CASES = [
    EvalCase("first", ("a",), ("a",)),
    EvalCase("second", ("b",), ("x", "b")),
]


def make_report(
    *,
    recall: float,
    precision: float,
    mrr: float,
    k: int = 3,
    cases: int = 1,
) -> EvaluationReport:
    """Build an aggregated report with explicit per-case metrics."""
    return EvaluationReport(
        k=k,
        cases=tuple(
            EvalCaseResult(
                query=f"q{index}",
                retrieved_ids=("hit",),
                relevant_ids=("hit",),
                recall_at_k=recall,
                precision_at_k=precision,
                reciprocal_rank=mrr,
            )
            for index in range(cases)
        ),
    )


def make_benchmark(
    values: dict[str, tuple[float, float, float]],
    *,
    k: int = 3,
    baseline: str = "baseline",
) -> BenchmarkReport:
    """Build a benchmark report from ``name -> (recall, precision, mrr)``."""
    return BenchmarkReport(
        k=k,
        baseline_name=baseline,
        strategies=tuple(
            StrategyReport(
                name,
                make_report(recall=recall, precision=precision, mrr=mrr, k=k),
            )
            for name, (recall, precision, mrr) in values.items()
        ),
    )


def write_fixture(tmp_path: Path) -> Path:
    path = tmp_path / "cases.jsonl"
    records = [
        {"query": "first", "relevant_ids": ["a"], "candidates": ["a"]},
        {"query": "second", "relevant_ids": ["b"], "candidates": ["x", "b"]},
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def write_config(tmp_path: Path, name: str, data: dict[str, Any]) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def install_fake_retriever(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace Chroma/model-backed construction with fixture rankings."""

    def factory(config: IngestionConfig) -> FixtureRetriever:
        if config.retrieval_strategy == "hybrid":
            return FixtureRetriever(
                {"first": ["a"], "second": ["b", "x"]}
            )
        return FixtureRetriever({"first": ["a"], "second": ["x", "b"]})

    monkeypatch.setattr(benchmark_module, "create_retriever", factory)


class TestBenchmarkReport:
    def test_metrics_deltas_and_verdicts(self) -> None:
        report = make_benchmark(
            {
                "baseline": (1.0, 0.5, 0.75),
                "gain": (1.0, 1.0, 1.0),
                "neutral": (1.0, 0.5, 0.75),
                "regression": (0.0, 0.0, 0.0),
            }
        )

        assert report.baseline.name == "baseline"
        assert report.metric("baseline") == pytest.approx(0.75)
        assert report.metric("gain", "mean_recall_at_k") == pytest.approx(1.0)
        assert report.delta("gain") == pytest.approx(0.25)
        assert report.delta("gain", "mean_precision_at_k") == pytest.approx(0.5)
        assert report.delta("baseline") == pytest.approx(0.0)
        assert report.verdict("baseline") == "baseline"
        assert report.verdict("gain") == "gain"
        assert report.verdict("neutral") == "neutral"
        assert report.verdict("regression") == "regression"

    def test_unknown_strategy_and_metric(self) -> None:
        report = make_benchmark({"baseline": (1.0, 1.0, 1.0)})

        with pytest.raises(ValidationError, match="unknown strategy"):
            report.metric("missing")
        with pytest.raises(ValidationError, match="unknown metric"):
            report.metric("baseline", "accuracy")

    def test_report_is_json_serializable(self) -> None:
        report = make_benchmark(
            {
                "baseline": (1.0, 0.5, 0.75),
                "hybrid": (1.0, 1.0, 1.0),
            },
            k=3,
        )

        payload = report.to_dict()
        assert payload["k"] == 3
        assert payload["baseline"] == "baseline"
        assert payload["cases"] == 1
        assert payload["strategies"][0]["verdict"] == "baseline"
        assert payload["strategies"][0]["delta"]["mrr"] == pytest.approx(0.0)
        assert payload["strategies"][1]["verdict"] == "gain"
        assert payload["strategies"][1]["delta"]["mrr"] == pytest.approx(0.25)
        assert json.loads(json.dumps(payload)) == payload

    @pytest.mark.parametrize("invalid", [0, -1, True, 1.5, "3"])
    def test_invalid_k(self, invalid: Any) -> None:
        with pytest.raises(ValidationError, match="positive integer"):
            BenchmarkReport(k=invalid)

    @pytest.mark.parametrize("invalid", [None, "", "  ", 3])
    def test_invalid_baseline_name(self, invalid: Any) -> None:
        with pytest.raises(ValidationError, match="baseline name"):
            BenchmarkReport(
                k=3,
                baseline_name=invalid,
                strategies=(StrategyReport("baseline", make_report(
                    recall=1.0, precision=1.0, mrr=1.0
                )),),
            )

    def test_empty_strategies_rejected(self) -> None:
        with pytest.raises(ValidationError, match="at least one strategy"):
            BenchmarkReport(k=3)

    def test_missing_baseline_rejected(self) -> None:
        with pytest.raises(ValidationError, match="not found"):
            BenchmarkReport(
                k=3,
                strategies=(StrategyReport("other", make_report(
                    recall=1.0, precision=1.0, mrr=1.0
                )),),
            )

    def test_duplicate_names_rejected(self) -> None:
        strategy = StrategyReport(
            "baseline",
            make_report(recall=1.0, precision=1.0, mrr=1.0),
        )
        with pytest.raises(ValidationError, match="unique"):
            BenchmarkReport(k=3, strategies=(strategy, strategy))

    def test_report_k_must_match(self) -> None:
        with pytest.raises(ValidationError, match="benchmark k"):
            BenchmarkReport(
                k=2,
                strategies=(
                    StrategyReport(
                        "baseline",
                        make_report(recall=1.0, precision=1.0, mrr=1.0, k=3),
                    ),
                ),
            )

    @pytest.mark.parametrize("invalid", ["", "  ", None])
    def test_strategy_name_must_be_non_empty(self, invalid: Any) -> None:
        with pytest.raises(ValidationError, match="strategy name"):
            StrategyReport(invalid, make_report(
                recall=1.0, precision=1.0, mrr=1.0
            ))


class TestCompareRetrievers:
    def test_baseline_is_first_and_deltas_are_computed(self) -> None:
        retrievers = {
            "better": FixtureRetriever({"first": ["a"], "second": ["b", "x"]}),
            "baseline": FixtureRetriever({"first": ["a"], "second": ["x", "b"]}),
            "worse": FixtureRetriever({"first": ["z"], "second": ["x"]}),
        }

        report = compare_retrievers(retrievers, CASES, k=2)

        assert [strategy.name for strategy in report.strategies] == [
            "baseline",
            "better",
            "worse",
        ]
        assert report.metric("baseline") == pytest.approx(0.75)
        assert report.metric("better") == pytest.approx(1.0)
        assert report.metric("worse") == pytest.approx(0.0)
        assert report.verdict("better") == "gain"
        assert report.verdict("worse") == "regression"

    def test_custom_baseline_name(self) -> None:
        retrievers = {
            "hybrid": FixtureRetriever({"first": ["a"], "second": ["b", "x"]}),
            "dense": FixtureRetriever({"first": ["a"], "second": ["x", "b"]}),
        }

        report = compare_retrievers(
            retrievers, CASES, k=2, baseline="dense"
        )

        assert report.baseline_name == "dense"
        assert [strategy.name for strategy in report.strategies] == [
            "dense",
            "hybrid",
        ]
        assert report.verdict("hybrid") == "gain"

    def test_empty_cases_rejected(self) -> None:
        with pytest.raises(ValidationError, match="at least one evaluation case"):
            compare_retrievers({"baseline": FixtureRetriever({})}, [])

    def test_empty_strategies_rejected(self) -> None:
        with pytest.raises(ValidationError, match="at least one strategy"):
            compare_retrievers({}, CASES)

    def test_missing_baseline_rejected(self) -> None:
        with pytest.raises(ValidationError, match="not found"):
            compare_retrievers({"hybrid": FixtureRetriever({})}, CASES)

    @pytest.mark.parametrize("invalid", ["", "  ", None])
    def test_invalid_baseline_argument_rejected(self, invalid: Any) -> None:
        with pytest.raises(ValidationError, match="baseline name"):
            compare_retrievers(
                {"baseline": FixtureRetriever({})}, CASES, baseline=invalid
            )

    def test_blank_strategy_name_rejected(self) -> None:
        with pytest.raises(ValidationError, match="strategy name"):
            compare_retrievers({" ": FixtureRetriever({})}, CASES)

    @pytest.mark.parametrize("invalid", [0, -1, True, 1.5])
    def test_invalid_k_rejected_before_retrieval(self, invalid: Any) -> None:
        retriever = FixtureRetriever({})
        with pytest.raises(ValidationError, match="positive integer"):
            compare_retrievers({"baseline": retriever}, CASES, k=invalid)

    def test_retriever_errors_propagate(self) -> None:
        class FailingRetriever:
            def retrieve(self, *args: Any, **kwargs: Any) -> list[RetrievalResult]:
                raise RuntimeError("retriever down")

        with pytest.raises(RuntimeError, match="retriever down"):
            compare_retrievers(
                {
                    "baseline": FixtureRetriever({}),
                    "broken": FailingRetriever(),
                },
                CASES,
            )


class TestCompareConfigs:
    def test_builds_retrievers_in_display_order(self) -> None:
        configs = {"rerank": object(), "baseline": object(), "hybrid": object()}
        calls: list[Any] = []

        def factory(config: Any) -> FixtureRetriever:
            calls.append(config)
            rankings = (
                {"first": ["a"], "second": ["b", "x"]}
                if config is configs["hybrid"]
                else {"first": ["a"], "second": ["x", "b"]}
            )
            return FixtureRetriever(rankings)

        report = compare_configs(
            configs, CASES, k=2, retriever_factory=factory
        )

        assert calls == [configs["baseline"], configs["rerank"], configs["hybrid"]]
        assert [strategy.name for strategy in report.strategies] == [
            "baseline",
            "rerank",
            "hybrid",
        ]
        assert report.verdict("hybrid") == "gain"

    def test_default_factory_is_create_retriever(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        configs = {"baseline": object(), "hybrid": object()}
        calls: list[Any] = []

        def factory(config: Any) -> FixtureRetriever:
            calls.append(config)
            return FixtureRetriever({"first": ["a"], "second": ["x", "b"]})

        monkeypatch.setattr(benchmark_module, "create_retriever", factory)

        report = compare_configs(configs, CASES, k=1)

        assert calls == list(configs.values())
        assert report.metric("hybrid") == pytest.approx(0.5)

    def test_validation_happens_before_retriever_construction(self) -> None:
        calls: list[Any] = []

        def factory(config: Any) -> FixtureRetriever:
            calls.append(config)
            return FixtureRetriever({})

        with pytest.raises(ValidationError, match="positive integer"):
            compare_configs(
                {"baseline": object()}, CASES, k=0, retriever_factory=factory
            )
        assert calls == []

    def test_factory_errors_propagate(self) -> None:
        def factory(config: Any) -> Retriever:
            raise RuntimeError("factory down")

        with pytest.raises(RuntimeError, match="factory down"):
            compare_configs(
                {"baseline": object()}, CASES, retriever_factory=factory
            )


class TestFormatting:
    def _report(self) -> BenchmarkReport:
        return make_benchmark(
            {
                "baseline": (1.0, 0.5, 0.75),
                "gain": (1.0, 1.0, 1.0),
                "neutral": (1.0, 0.5, 0.75),
                "hybrid|v2": (1.0, 0.5, 0.5),
            }
        )

    def test_plain_text_includes_metrics_and_deltas(self) -> None:
        output = format_benchmark(self._report())

        assert "Retrieval Strategy Benchmark" in output
        assert "k: 3" in output
        assert "Cases: 1" in output
        assert "Baseline: baseline" in output
        assert "baseline: recall@3=1.000 precision@3=0.500 MRR=0.750" in output
        assert "gain: recall@3=1.000 precision@3=1.000 MRR=1.000" in output
        assert "(delta MRR +0.250, gain)" in output
        assert "(delta MRR -0.250, regression)" in output
        assert "neutral" in output

    def test_markdown_table_includes_verdicts_and_escaping(self) -> None:
        output = render_markdown(self._report(), title="Stage B A/B")

        assert output.startswith("# Stage B A/B")
        assert "- **k:** 3" in output
        assert "| Strategy | Recall@3 | Precision@3 | MRR | Delta MRR | Verdict |" in output
        assert "| baseline | 1.000 | 0.500 | 0.750 | - | baseline |" in output
        assert "| gain | 1.000 | 1.000 | 1.000 | +0.250 | gain |" in output
        assert "| hybrid\\|v2 |" in output
        assert "| -0.250 | regression |" in output

    def test_default_markdown_title(self) -> None:
        assert render_markdown(self._report()).startswith(
            "# Retrieval Strategy Benchmark"
        )

    @pytest.mark.parametrize("invalid", ["", "  ", None])
    def test_invalid_title(self, invalid: Any) -> None:
        with pytest.raises(ValidationError, match="title"):
            render_markdown(self._report(), title=invalid)


class TestCli:
    def _install(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[Path, Path, Path]:
        fixture = write_fixture(tmp_path)
        baseline = write_config(
            tmp_path, "baseline.json", {"retrieval_top_k": 3}
        )
        hybrid = write_config(
            tmp_path, "hybrid.json", {"retrieval_strategy": "hybrid"}
        )
        install_fake_retriever(monkeypatch)
        return fixture, baseline, hybrid

    def test_text_report(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fixture, baseline, hybrid = self._install(tmp_path, monkeypatch)

        assert main(
            [
                "--fixture", str(fixture),
                "--baseline-config", str(baseline),
                "--strategy", f"hybrid={hybrid}",
            ]
        ) == 0
        output = capsys.readouterr().out
        assert "baseline: recall@3=1.000 precision@3=0.750 MRR=0.750" in output
        assert "hybrid: recall@3=1.000 precision@3=0.750 MRR=1.000" in output
        assert "(delta MRR +0.250, gain)" in output

    def test_json_report(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fixture, baseline, hybrid = self._install(tmp_path, monkeypatch)

        assert main(
            [
                "--fixture", str(fixture),
                "--baseline-config", str(baseline),
                "--strategy", f"hybrid={hybrid}",
                "--json",
            ]
        ) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["k"] == 3
        assert payload["baseline"] == "baseline"
        assert payload["strategies"][1]["name"] == "hybrid"
        assert payload["strategies"][1]["verdict"] == "gain"
        assert payload["strategies"][1]["metrics"]["mrr"] == pytest.approx(1.0)

    def test_markdown_report(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fixture, baseline, hybrid = self._install(tmp_path, monkeypatch)

        assert main(
            [
                "--fixture", str(fixture),
                "--baseline-config", str(baseline),
                "--strategy", f"hybrid={hybrid}",
                "--markdown",
            ]
        ) == 0
        output = capsys.readouterr().out
        assert "# Retrieval Strategy Benchmark" in output
        assert "| hybrid | 1.000 | 0.750 | 1.000 | +0.250 | gain |" in output

    def test_k_override(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fixture, baseline, hybrid = self._install(tmp_path, monkeypatch)

        assert main(
            [
                "--fixture", str(fixture),
                "--baseline-config", str(baseline),
                "--strategy", f"hybrid={hybrid}",
                "--k", "1",
            ]
        ) == 0
        output = capsys.readouterr().out
        assert "k: 1" in output

    def test_k_defaults_to_baseline_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fixture = write_fixture(tmp_path)
        baseline = write_config(
            tmp_path, "baseline.json", {"retrieval_top_k": 1}
        )
        hybrid = write_config(
            tmp_path, "hybrid.json", {"retrieval_strategy": "hybrid"}
        )
        install_fake_retriever(monkeypatch)

        assert main(
            [
                "--fixture", str(fixture),
                "--baseline-config", str(baseline),
                "--strategy", f"hybrid={hybrid}",
            ]
        ) == 0
        assert "k: 1" in capsys.readouterr().out

    def test_strategy_configs_inherit_baseline_settings(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fixture = write_fixture(tmp_path)
        baseline = write_config(
            tmp_path,
            "baseline.json",
            {"retrieval_top_k": 3, "collection_name": "shared_corpus"},
        )
        hybrid = write_config(
            tmp_path, "hybrid.json", {"retrieval_strategy": "hybrid"}
        )
        seen: list[IngestionConfig] = []

        def factory(config: IngestionConfig) -> FixtureRetriever:
            seen.append(config)
            return FixtureRetriever(
                {"first": ["a"], "second": ["x", "b"]}
            )

        monkeypatch.setattr(benchmark_module, "create_retriever", factory)

        assert main(
            [
                "--fixture", str(fixture),
                "--baseline-config", str(baseline),
                "--strategy", f"hybrid={hybrid}",
            ]
        ) == 0
        assert [config.collection_name for config in seen] == [
            "shared_corpus",
            "shared_corpus",
        ]
        assert seen[1].retrieval_strategy == "hybrid"
        assert seen[1].retrieval_top_k == 3

    def test_custom_baseline_and_default_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fixture = write_fixture(tmp_path)
        hybrid = write_config(
            tmp_path, "hybrid.json", {"retrieval_strategy": "hybrid"}
        )
        install_fake_retriever(monkeypatch)

        assert main(
            [
                "--fixture", str(fixture),
                "--baseline", "dense",
                "--strategy", f"hybrid={hybrid}",
            ]
        ) == 0
        output = capsys.readouterr().out
        assert "Baseline: dense" in output
        assert "dense: recall@5" in output

    def test_missing_strategy_exits_one(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        fixture = write_fixture(tmp_path)
        assert main(["--fixture", str(fixture)]) == 1
        assert "at least one --strategy" in capsys.readouterr().err

    def test_malformed_strategy_specs_exit_one(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        fixture = write_fixture(tmp_path)

        assert main(["--fixture", str(fixture), "--strategy", "hybrid"]) == 1
        assert "NAME=CONFIG" in capsys.readouterr().err
        assert main(["--fixture", str(fixture), "--strategy", "=config.json"]) == 1
        assert "NAME=CONFIG" in capsys.readouterr().err
        assert main(["--fixture", str(fixture), "--strategy", "hybrid="]) == 1
        assert "NAME=CONFIG" in capsys.readouterr().err

    def test_duplicate_strategy_name_exits_one(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fixture, baseline, hybrid = self._install(tmp_path, monkeypatch)

        assert main(
            [
                "--fixture", str(fixture),
                "--strategy", f"baseline={baseline}",
                "--strategy", f"baseline={hybrid}",
            ]
        ) == 1
        assert "duplicate strategy" in capsys.readouterr().err

    def test_invalid_config_exits_one(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        fixture = write_fixture(tmp_path)
        assert main(
            [
                "--fixture", str(fixture),
                "--strategy", f"hybrid={tmp_path / 'missing.json'}",
            ]
        ) == 1
        assert "not found" in capsys.readouterr().err

    def test_missing_fixture_exits_one(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, baseline, hybrid = self._install(tmp_path, monkeypatch)

        assert main(
            [
                "--fixture", str(tmp_path / "missing.jsonl"),
                "--baseline-config", str(baseline),
                "--strategy", f"hybrid={hybrid}",
            ]
        ) == 1
        assert "not found" in capsys.readouterr().err

    def test_invalid_k_exits_one(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fixture, baseline, hybrid = self._install(tmp_path, monkeypatch)

        assert main(
            [
                "--fixture", str(fixture),
                "--baseline-config", str(baseline),
                "--strategy", f"hybrid={hybrid}",
                "--k", "0",
            ]
        ) == 1
        assert "positive integer" in capsys.readouterr().err

    def test_retriever_errors_exit_one(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        fixture, baseline, hybrid = self._install(tmp_path, monkeypatch)

        def factory(config: IngestionConfig) -> Retriever:
            raise ValidationError("cannot build retriever")

        monkeypatch.setattr(benchmark_module, "create_retriever", factory)

        assert main(
            [
                "--fixture", str(fixture),
                "--baseline-config", str(baseline),
                "--strategy", f"hybrid={hybrid}",
            ]
        ) == 1
        assert "cannot build retriever" in capsys.readouterr().err

    def test_json_and_markdown_are_mutually_exclusive(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as excinfo:
            create_parser().parse_args(["--json", "--markdown"])
        assert excinfo.value.code == 2
        assert "not allowed with argument" in capsys.readouterr().err

    def test_parser_defaults(self) -> None:
        args = create_parser().parse_args([])

        assert args.fixture == FIXTURE
        assert args.baseline_config is None
        assert args.strategy is None
        assert args.baseline == "baseline"
        assert args.k is None
        assert args.json is False
        assert args.markdown is False


class TestStageBAblation:
    """Deterministic A/B comparison on the committed Stage B labelled set.

    Strategy components use injected fixtures/fakes, so no model or ChromaDB is
    touched. The numbers below are the model-free wiring baseline referenced by
    ``docs/EVALUATION.md``; real-corpus quality is measured by running the
    benchmark CLI against a populated collection.
    """

    corpus = {
        "setup:0": "RAG setup installs dependencies and configures the pipeline.",
        "intro:0": "Introduction to retrieval augmented generation.",
        "setup:1": "RAG setup also configures embeddings and vector storage.",
        "other:0": "Deployment notes that are unrelated to this question.",
        "chunk:0": "Chunking splits documents into smaller passages.",
        "other:1": "Miscellaneous operational notes.",
        "embed:0": "The embedding model used is all-MiniLM-L6-v2.",
    }

    def _dense(self, cases: list[EvalCase]) -> Retriever:
        rankings = {case.query: list(case.candidates) for case in cases}
        texts = dict(self.corpus)

        class DenseFixture:
            def retrieve(
                self,
                query: str,
                top_k: int = 5,
                *,
                score_threshold: float | None = None,
                where: dict[str, Any] | None = None,
            ) -> list[RetrievalResult]:
                return [
                    RetrievalResult(
                        chunk_id=chunk_id,
                        text=texts[chunk_id],
                        score=1.0 - index * 0.1,
                    )
                    for index, chunk_id in enumerate(rankings[query][:top_k])
                ]

        return DenseFixture()

    def _hybrid(self, cases: list[EvalCase]) -> Retriever:
        corpus = [
            RetrievalResult(
                chunk_id=chunk_id,
                text=text,
                score=0.0,
                metadata={"source": "stage-b.md", "page": 1},
            )
            for chunk_id, text in self.corpus.items()
        ]
        return HybridRetriever(
            self._dense(cases),
            BM25Retriever(corpus),
            candidate_multiplier=3,
            default_top_k=3,
        )

    def _reranked(self, cases: list[EvalCase]) -> Retriever:
        relevant = {case.query: set(case.relevant_ids) for case in cases}
        texts = {
            f"Fixture chunk {chunk_id}": chunk_id
            for case in cases
            for chunk_id in case.candidates
        }

        def scorer(pairs: list[tuple[str, str]]) -> list[float]:
            query = pairs[0][0] if pairs else ""
            return [
                1.0 if texts[text] in relevant.get(query, set()) else 0.0
                for _, text in pairs
            ]

        return RerankingRetriever(
            FixtureRetriever.from_cases(cases),
            CrossEncoderReranker(scorer=scorer),
            candidate_multiplier=3,
            default_top_k=3,
        )

    def _multi_query(self, cases: list[EvalCase]) -> Retriever:
        class SuffixRewriter:
            def rewrite(
                self, query: str, max_variants: int = 3
            ) -> list[str]:
                return [query, f"{query} expanded"][:max_variants]

        class ScriptedRetriever:
            def retrieve(
                self,
                query: str,
                top_k: int = 5,
                *,
                score_threshold: float | None = None,
                where: dict[str, Any] | None = None,
            ) -> list[RetrievalResult]:
                return [
                    RetrievalResult(
                        chunk_id=chunk_id,
                        text=f"Text for {chunk_id}",
                        score=score,
                    )
                    for chunk_id, score in rankings.get(query, [])[:top_k]
                ]

        rankings: dict[str, list[tuple[str, float]]] = {}
        for case in cases:
            scores = (0.9, 0.5, 0.4)
            rankings[case.query] = [
                (chunk_id, scores[index])
                for index, chunk_id in enumerate(case.candidates)
            ]
            expanded = f"{case.query} expanded"
            if case.query == "what is chunking?":
                rankings[expanded] = [("chunk:0", 0.95), ("other:0", 0.3)]
            else:
                rankings[expanded] = list(rankings[case.query])

        return MultiQueryRetriever(
            ScriptedRetriever(),
            SuffixRewriter(),
            max_variants=2,
            candidate_multiplier=2,
            default_top_k=3,
        )

    def _parent_child(self, cases: list[EvalCase]) -> Retriever:
        class ChildRetriever:
            def retrieve(
                self,
                query: str,
                top_k: int = 5,
                *,
                score_threshold: float | None = None,
                where: dict[str, Any] | None = None,
            ) -> list[RetrievalResult]:
                case = next(case for case in cases if case.query == query)
                return [
                    RetrievalResult(
                        chunk_id=chunk_id,
                        text=f"Child text for {chunk_id}",
                        score=0.9 - index * 0.1,
                        metadata={
                            "parent_id": f"parent:{chunk_id}",
                            "parent_text": f"Parent text for {chunk_id}",
                        },
                    )
                    for index, chunk_id in enumerate(case.candidates[:top_k])
                ]

        return ParentExpandingRetriever(
            ChildRetriever(), candidate_multiplier=2, default_top_k=3
        )

    def test_stage_b_strategy_comparison(self) -> None:
        cases = load_cases(FIXTURE)
        baseline = FixtureRetriever.from_cases(cases)
        strategies = {
            "parent_child": self._parent_child(cases),
            "multi_query": self._multi_query(cases),
            "reranking": self._reranked(cases),
            "hybrid": self._hybrid(cases),
            "baseline": baseline,
        }

        report = compare_retrievers(strategies, cases, k=3)

        assert [strategy.name for strategy in report.strategies] == [
            "baseline",
            "parent_child",
            "multi_query",
            "reranking",
            "hybrid",
        ]
        assert report.metric("baseline") == pytest.approx(0.8333333333333334)
        assert report.metric("baseline", "mean_recall_at_k") == pytest.approx(1.0)
        assert report.metric(
            "baseline", "mean_precision_at_k"
        ) == pytest.approx(5 / 9)
        assert report.metric("hybrid") == pytest.approx(1.0)
        assert report.metric("reranking") == pytest.approx(1.0)
        assert report.metric("multi_query") == pytest.approx(1.0)
        assert report.metric("parent_child") == pytest.approx(0.8333333333333334)
        assert report.metric("hybrid", "mean_precision_at_k") == pytest.approx(0.5)
        assert report.metric(
            "reranking", "mean_precision_at_k"
        ) == pytest.approx(5 / 9)
        assert report.metric(
            "multi_query", "mean_precision_at_k"
        ) == pytest.approx(5 / 9)
        assert report.metric(
            "parent_child", "mean_precision_at_k"
        ) == pytest.approx(5 / 9)
        assert report.verdict("hybrid") == "gain"
        assert report.verdict("reranking") == "gain"
        assert report.verdict("multi_query") == "gain"
        assert report.verdict("parent_child") == "neutral"

        parent_expanded = strategies["parent_child"].retrieve("what is chunking?")
        assert parent_expanded[0].text.startswith("Parent text for")

        markdown = render_markdown(report)
        assert "| hybrid |" in markdown
        assert "| parent_child | 1.000 | 0.556 | 0.833 | +0.000 | neutral |" in markdown


class TestSampleBenchmarkConfigs:
    @pytest.mark.parametrize(
        ("name", "strategy", "reranking", "multi_query", "chunker"),
        [
            ("baseline.yaml", "dense", False, False, "fixed"),
            ("hybrid.yaml", "hybrid", False, False, "fixed"),
            ("reranking.yaml", "dense", True, False, "fixed"),
            ("multi-query.yaml", "dense", False, True, "fixed"),
            ("parent-child.yaml", "dense", False, False, "parent_child"),
        ],
    )
    def test_committed_overlays_load(
        self,
        name: str,
        strategy: str,
        reranking: bool,
        multi_query: bool,
        chunker: str,
    ) -> None:
        config = load_config(Path("config/benchmark") / name)

        assert config.retrieval_strategy == strategy
        assert config.enable_reranking is reranking
        assert config.enable_multi_query is multi_query
        assert config.chunker == chunker


class TestPackageExports:
    def test_benchmark_reexports(self) -> None:
        assert retrieval_package.BenchmarkReport is BenchmarkReport
        assert retrieval_package.StrategyReport is StrategyReport
        assert retrieval_package.compare_configs is compare_configs
        assert retrieval_package.compare_retrievers is compare_retrievers
        assert retrieval_package.format_benchmark is format_benchmark
        assert retrieval_package.render_markdown is render_markdown
        for name in (
            "BenchmarkReport",
            "StrategyReport",
            "compare_configs",
            "compare_retrievers",
            "format_benchmark",
            "render_markdown",
        ):
            assert name in retrieval_package.__all__
