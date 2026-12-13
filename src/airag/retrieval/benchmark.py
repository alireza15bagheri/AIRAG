"""
Retrieval strategy benchmark and A/B report (step 10.5).

Runs a baseline retriever and any number of named opt-in strategies over the
same labelled cases, then reports recall@k, precision@k, MRR and per-strategy
deltas. Retrievers and configs are injected, so tests stay deterministic and
model-free; the optional CLI builds config-driven retrievers for real-corpus
runs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.airag.ingestion.config import IngestionConfig, load_config
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import Retriever
from src.airag.retrieval.evaluation import (
    DEFAULT_K,
    EvalCase,
    EvaluationReport,
    evaluate,
    load_cases,
)
from src.airag.retrieval.factory import create_retriever

DEFAULT_BASELINE = "baseline"
METRIC_NAMES = ("mean_recall_at_k", "mean_precision_at_k", "mrr")

VERDICT_BASELINE = "baseline"
VERDICT_GAIN = "gain"
VERDICT_NEUTRAL = "neutral"
VERDICT_REGRESSION = "regression"

_EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class StrategyReport:
    """Evaluation metrics for one named retriever strategy.

    Attributes:
        name: Strategy name, e.g. ``hybrid`` or ``reranking``.
        report: Metrics computed on the shared labelled cases.
    """

    name: str
    report: EvaluationReport

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValidationError("strategy name must be a non-empty string")


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Baseline plus named strategies from one labelled evaluation run.

    Attributes:
        k: Top-k used for every strategy.
        baseline_name: Name of the strategy used as the comparison baseline.
        strategies: Reports in display order; the baseline is stored first.
    """

    k: int
    baseline_name: str = DEFAULT_BASELINE
    strategies: tuple[StrategyReport, ...] = ()

    def __post_init__(self) -> None:
        _validate_k(self.k)
        if not isinstance(self.baseline_name, str) or not self.baseline_name.strip():
            raise ValidationError("baseline name must be a non-empty string")
        if not self.strategies:
            raise ValidationError("benchmark requires at least one strategy")
        names = [strategy.name for strategy in self.strategies]
        if len(set(names)) != len(names):
            raise ValidationError("strategy names must be unique")
        if self.baseline_name not in names:
            raise ValidationError(
                f"baseline strategy {self.baseline_name!r} not found"
            )
        if any(strategy.report.k != self.k for strategy in self.strategies):
            raise ValidationError("strategy reports must use the benchmark k")

    @property
    def baseline(self) -> StrategyReport:
        """Return the baseline strategy report."""
        return self.strategy(self.baseline_name)

    def strategy(self, name: str) -> StrategyReport:
        """Return the report for ``name`` or raise ``ValidationError``."""
        for strategy in self.strategies:
            if strategy.name == name:
                return strategy
        raise ValidationError(f"unknown strategy {name!r}")

    def metric(self, name: str, metric: str = "mrr") -> float:
        """Return one metric for a strategy."""
        return _metric_value(self.strategy(name).report, metric)

    def delta(self, name: str, metric: str = "mrr") -> float:
        """Return a strategy metric minus the baseline metric."""
        return self.metric(name, metric) - self.metric(self.baseline_name, metric)

    def verdict(self, name: str) -> str:
        """Classify a strategy relative to the baseline using MRR."""
        if name == self.baseline_name:
            return VERDICT_BASELINE
        change = self.delta(name, "mrr")
        if math.isclose(change, 0.0, abs_tol=_EPSILON):
            return VERDICT_NEUTRAL
        return VERDICT_GAIN if change > 0 else VERDICT_REGRESSION

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report."""
        return {
            "k": self.k,
            "baseline": self.baseline_name,
            "cases": len(self.baseline.report.cases),
            "strategies": [
                {
                    "name": strategy.name,
                    "verdict": self.verdict(strategy.name),
                    "metrics": {
                        metric: self.metric(strategy.name, metric)
                        for metric in METRIC_NAMES
                    },
                    "delta": {
                        metric: self.delta(strategy.name, metric)
                        for metric in METRIC_NAMES
                    },
                    "report": strategy.report.to_dict(),
                }
                for strategy in self.strategies
            ],
        }


def _validate_k(k: Any) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValidationError("k must be a positive integer")
    return k


def _metric_value(report: EvaluationReport, metric: str) -> float:
    if metric not in METRIC_NAMES:
        raise ValidationError(
            f"unknown metric {metric!r}; expected one of {', '.join(METRIC_NAMES)}"
        )
    return float(getattr(report, metric))


def _validate_inputs(
    names: Sequence[str],
    cases: Sequence[EvalCase],
    k: int,
    baseline: str,
) -> None:
    _validate_k(k)
    if not cases:
        raise ValidationError("benchmark requires at least one evaluation case")
    if not names:
        raise ValidationError("benchmark requires at least one strategy")
    if not isinstance(baseline, str) or not baseline.strip():
        raise ValidationError("baseline name must be a non-empty string")
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValidationError("strategy name must be a non-empty string")
    if baseline not in names:
        raise ValidationError(f"baseline strategy {baseline!r} not found")


def compare_retrievers(
    strategies: Mapping[str, Retriever],
    cases: Sequence[EvalCase],
    k: int = DEFAULT_K,
    baseline: str = DEFAULT_BASELINE,
) -> BenchmarkReport:
    """Evaluate named retrievers on the same cases and compare them.

    Args:
        strategies: Named retrievers; insertion order is preserved after the
            baseline.
        cases: Labelled evaluation cases.
        k: Top-k used for every retriever.
        baseline: Name of the strategy used as the comparison baseline.

    Returns:
        A report with the baseline first and metric deltas against it.
    """
    case_list = list(cases)
    names = list(strategies)
    _validate_inputs(names, case_list, k, baseline)

    ordered = [baseline, *(name for name in names if name != baseline)]
    return BenchmarkReport(
        k=k,
        baseline_name=baseline,
        strategies=tuple(
            StrategyReport(name, evaluate(strategies[name], case_list, k=k))
            for name in ordered
        ),
    )


def compare_configs(
    configs: Mapping[str, Any],
    cases: Sequence[EvalCase],
    k: int = DEFAULT_K,
    baseline: str = DEFAULT_BASELINE,
    retriever_factory: Callable[[Any], Retriever] | None = None,
) -> BenchmarkReport:
    """Build one retriever per config, then compare them on ``cases``.

    ``retriever_factory`` defaults to :func:`create_retriever` and is injectable
    so tests can avoid ChromaDB and model downloads.
    """
    case_list = list(cases)
    names = list(configs)
    _validate_inputs(names, case_list, k, baseline)
    factory = retriever_factory or create_retriever

    ordered = [baseline, *(name for name in names if name != baseline)]
    retrievers = {name: factory(configs[name]) for name in ordered}
    return compare_retrievers(retrievers, case_list, k=k, baseline=baseline)


def format_benchmark(report: BenchmarkReport) -> str:
    """Format a benchmark report as aligned plain text."""
    lines = [
        "Retrieval Strategy Benchmark",
        f"  k: {report.k}",
        f"  Cases: {len(report.baseline.report.cases)}",
        f"  Baseline: {report.baseline_name}",
    ]
    for strategy in report.strategies:
        recall = report.metric(strategy.name, "mean_recall_at_k")
        precision = report.metric(strategy.name, "mean_precision_at_k")
        mrr = report.metric(strategy.name, "mrr")
        line = (
            f"  {strategy.name}: recall@{report.k}={recall:.3f} "
            f"precision@{report.k}={precision:.3f} MRR={mrr:.3f}"
        )
        if strategy.name != report.baseline_name:
            change = report.delta(strategy.name, "mrr")
            line += f" (delta MRR {change:+.3f}, {report.verdict(strategy.name)})"
        lines.append(line)
    return "\n".join(lines)


def render_markdown(
    report: BenchmarkReport, title: str = "Retrieval Strategy Benchmark"
) -> str:
    """Render a benchmark report as a Markdown table for documentation."""
    if not isinstance(title, str) or not title.strip():
        raise ValidationError("title must be a non-empty string")

    rows = [
        f"| Strategy | Recall@{report.k} | Precision@{report.k} | MRR | "
        "Delta MRR | Verdict |",
        "|----------|----------:|------------:|----:|----------:|---------|",
    ]
    for strategy in report.strategies:
        recall = report.metric(strategy.name, "mean_recall_at_k")
        precision = report.metric(strategy.name, "mean_precision_at_k")
        mrr = report.metric(strategy.name, "mrr")
        change = report.delta(strategy.name, "mrr")
        delta_text = "-" if strategy.name == report.baseline_name else f"{change:+.3f}"
        rows.append(
            f"| {_escape_markdown(strategy.name)} | {recall:.3f} | "
            f"{precision:.3f} | {mrr:.3f} | {delta_text} | "
            f"{report.verdict(strategy.name)} |"
        )
    return "\n".join(
        [
            f"# {title}",
            "",
            f"- **k:** {report.k}",
            f"- **Cases:** {len(report.baseline.report.cases)}",
            f"- **Baseline:** {report.baseline_name}",
            "",
            *rows,
        ]
    )


def _escape_markdown(value: str) -> str:
    """Escape table separators in strategy names."""
    return value.replace("|", "\\|")


def _parse_strategy(spec: str) -> tuple[str, Path]:
    """Parse a ``NAME=CONFIG`` CLI argument."""
    name, separator, path = spec.partition("=")
    if not separator:
        raise ValidationError(f"strategy must use NAME=CONFIG, got {spec!r}")
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise ValidationError(f"strategy must use NAME=CONFIG, got {spec!r}")
    return name, Path(path)


def create_parser() -> argparse.ArgumentParser:
    """Build the benchmark CLI parser."""
    parser = argparse.ArgumentParser(
        prog="airag-benchmark",
        description="Compare retrieval strategies on a labelled JSONL fixture",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path("tests/fixtures/queries.jsonl"),
        help="JSONL file with query and relevant_ids (candidates are ignored)",
    )
    parser.add_argument(
        "--baseline-config",
        type=Path,
        help="Config for the baseline strategy (default: environment settings)",
    )
    parser.add_argument(
        "--strategy",
        action="append",
        metavar="NAME=CONFIG",
        help="Named strategy config; repeat for each opt-in strategy",
    )
    parser.add_argument(
        "--baseline",
        default=DEFAULT_BASELINE,
        help=f"Baseline strategy name (default: {DEFAULT_BASELINE})",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help=f"Top-k to evaluate (default: baseline retrieval_top_k or {DEFAULT_K})",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="Print JSON report")
    output.add_argument(
        "--markdown", action="store_true", help="Print a Markdown report"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark CLI; exit 1 on invalid input."""
    args = create_parser().parse_args(argv)
    try:
        base = IngestionConfig.from_settings()
        baseline_config = load_config(args.baseline_config, base=base)
        configs: dict[str, Any] = {args.baseline: baseline_config}
        for spec in args.strategy or []:
            name, path = _parse_strategy(spec)
            if name in configs:
                raise ValidationError(f"duplicate strategy name {name!r}")
            configs[name] = load_config(path, base=baseline_config)
        if len(configs) == 1:
            raise ValidationError("at least one --strategy is required")
        k = args.k if args.k is not None else configs[args.baseline].retrieval_top_k
        cases = load_cases(args.fixture)
        report = compare_configs(
            configs,
            cases,
            k=k,
            baseline=args.baseline,
            retriever_factory=create_retriever,
        )
    except ValidationError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    elif args.markdown:
        print(render_markdown(report))
    else:
        print(format_benchmark(report))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via module CLI
    raise SystemExit(main())


__all__ = [
    "DEFAULT_BASELINE",
    "METRIC_NAMES",
    "BenchmarkReport",
    "StrategyReport",
    "compare_configs",
    "compare_retrievers",
    "create_parser",
    "format_benchmark",
    "main",
    "render_markdown",
]
