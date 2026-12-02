"""
Retrieval evaluation harness (step 6.4).

Computes recall@k, precision@k and MRR from labelled query fixtures. A fixture
can also record candidate IDs, which lets the CLI print a deterministic report
without downloading a model or requiring a populated ChromaDB instance.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.airag.ingestion.config import IngestionConfig, load_config
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import RetrievalResult, Retriever

DEFAULT_K = 5


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One labelled query.

    Attributes:
        query: Query text to evaluate.
        relevant_ids: Chunk IDs that should be retrieved.
        candidates: Optional recorded ranking used by ``FixtureRetriever``.
    """

    query: str
    relevant_ids: tuple[str, ...]
    candidates: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalCase:
        """Build a case from a JSONL record."""
        query = data.get("query")
        relevant = data.get("relevant_ids")
        candidates = data.get("candidates", [])
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("evaluation fixture query must be a non-empty string")
        if not isinstance(relevant, list) or not all(
            isinstance(item, str) for item in relevant
        ):
            raise ValidationError("relevant_ids must be a list of strings")
        if not isinstance(candidates, list) or not all(
            isinstance(item, str) for item in candidates
        ):
            raise ValidationError("candidates must be a list of strings")
        return cls(
            query=query,
            relevant_ids=tuple(relevant),
            candidates=tuple(candidates),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable record."""
        return {
            "query": self.query,
            "relevant_ids": list(self.relevant_ids),
            "candidates": list(self.candidates),
        }


@dataclass(frozen=True, slots=True)
class EvalCaseResult:
    """Metrics for one query."""

    query: str
    retrieved_ids: tuple[str, ...]
    relevant_ids: tuple[str, ...]
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float

    @property
    def hit(self) -> bool:
        """Whether any relevant chunk was retrieved."""
        return bool(set(self.retrieved_ids) & set(self.relevant_ids))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view."""
        return {
            "query": self.query,
            "retrieved_ids": list(self.retrieved_ids),
            "relevant_ids": list(self.relevant_ids),
            "recall_at_k": self.recall_at_k,
            "precision_at_k": self.precision_at_k,
            "reciprocal_rank": self.reciprocal_rank,
            "hit": self.hit,
        }


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Aggregated metrics across labelled queries."""

    k: int
    cases: tuple[EvalCaseResult, ...] = field(default_factory=tuple)

    @property
    def mean_recall_at_k(self) -> float:
        """Average recall@k across cases."""
        return _mean(case.recall_at_k for case in self.cases)

    @property
    def mean_precision_at_k(self) -> float:
        """Average precision@k across cases."""
        return _mean(case.precision_at_k for case in self.cases)

    @property
    def mrr(self) -> float:
        """Mean reciprocal rank across cases."""
        return _mean(case.reciprocal_rank for case in self.cases)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report."""
        return {
            "k": self.k,
            "cases": [case.to_dict() for case in self.cases],
            "mean_recall_at_k": self.mean_recall_at_k,
            "mean_precision_at_k": self.mean_precision_at_k,
            "mrr": self.mrr,
        }


def _mean(values: Any) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def load_cases(path: str | Path) -> list[EvalCase]:
    """Load labelled cases from a JSONL fixture file."""
    source = Path(path)
    if not source.is_file():
        raise ValidationError(f"Evaluation fixture not found: {source}")
    cases: list[EvalCase] = []
    for number, line in enumerate(
        source.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except ValueError as e:
            raise ValidationError(f"Invalid JSON on line {number}: {e}") from e
        if not isinstance(data, dict):
            raise ValidationError(f"Fixture line {number} must be a JSON object")
        cases.append(EvalCase.from_dict(data))
    if not cases:
        raise ValidationError("Evaluation fixture contains no cases")
    return cases


@dataclass(slots=True)
class FixtureRetriever:
    """Deterministic retriever backed by fixture-recorded rankings."""

    rankings: dict[str, list[str]]

    @classmethod
    def from_cases(cls, cases: list[EvalCase]) -> FixtureRetriever:
        """Build rankings from a list of labelled cases."""
        return cls({case.query: list(case.candidates) for case in cases})

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_K,
        *,
        score_threshold: float | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """Return recorded results for a query, best first."""
        ids = self.rankings.get(query, [])[:top_k]
        return [
            RetrievalResult(
                chunk_id=chunk_id,
                text=f"Fixture chunk {chunk_id}",
                score=float(len(ids) - index),
            )
            for index, chunk_id in enumerate(ids)
        ]


def evaluate(retriever: Retriever, cases: list[EvalCase], k: int = DEFAULT_K) -> EvaluationReport:
    """Run labelled queries through a retriever and compute metrics."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValidationError("k must be a positive integer")

    results: list[EvalCaseResult] = []
    for case in cases:
        retrieved = [item.chunk_id for item in retriever.retrieve(case.query, top_k=k)]
        relevant = set(case.relevant_ids)
        hits = len(set(retrieved) & relevant)
        recall = hits / len(relevant) if relevant else 0.0
        precision = hits / len(retrieved) if retrieved else 0.0
        rank = next(
            (index for index, chunk_id in enumerate(retrieved, start=1)
             if chunk_id in relevant),
            None,
        )
        reciprocal_rank = 1.0 / rank if rank else 0.0
        results.append(
            EvalCaseResult(
                query=case.query,
                retrieved_ids=tuple(retrieved),
                relevant_ids=case.relevant_ids,
                recall_at_k=recall,
                precision_at_k=precision,
                reciprocal_rank=reciprocal_rank,
            )
        )
    return EvaluationReport(k=k, cases=tuple(results))


def format_report(report: EvaluationReport) -> str:
    """Format a report for stdout."""
    return "\n".join(
        [
            "Retrieval Evaluation",
            f"  k: {report.k}",
            f"  Cases: {len(report.cases)}",
            f"  Mean recall@{report.k}: {report.mean_recall_at_k:.3f}",
            f"  Mean precision@{report.k}: {report.mean_precision_at_k:.3f}",
            f"  MRR: {report.mrr:.3f}",
        ]
    )


def create_parser() -> argparse.ArgumentParser:
    """Build the evaluation CLI parser."""
    parser = argparse.ArgumentParser(
        prog="airag-evaluate",
        description="Evaluate retrieval quality from a labelled JSONL fixture",
    )
    parser.add_argument(
        "--fixture", type=Path, default=Path("tests/fixtures/queries.jsonl"),
        help="JSONL file with query, relevant_ids and optional candidates",
    )
    parser.add_argument(
        "--config", type=Path,
        help="YAML/JSON config providing the default retrieval_top_k",
    )
    parser.add_argument(
        "--k", type=int, default=None,
        help=f"Top-k to evaluate (default: config retrieval_top_k or {DEFAULT_K})",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    parser.add_argument(
        "--baseline", type=Path, help="Previous JSON report to compare MRR against"
    )
    parser.add_argument(
        "--tolerance", type=float, default=0.0,
        help="Allowed MRR drop before baseline comparison fails",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation CLI; exit 1 on fixture errors or baseline regression."""
    args = create_parser().parse_args(argv)
    try:
        config = load_config(
            args.config, base=IngestionConfig.from_settings()
        )
        k = args.k if args.k is not None else config.retrieval_top_k
        cases = load_cases(args.fixture)
        report = evaluate(FixtureRetriever.from_cases(cases), cases, k=k)
    except ValidationError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    payload = report.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_report(report))

    if args.baseline is not None:
        try:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
            baseline_mrr = float(baseline["mrr"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"Error: invalid baseline: {e}", file=sys.stderr)
            return 1
        if report.mrr + args.tolerance < baseline_mrr:
            print(
                f"Error: MRR regression {report.mrr:.3f} < {baseline_mrr:.3f}",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via module CLI
    raise SystemExit(main())


__all__ = [
    "DEFAULT_K",
    "EvaluationReport",
    "EvalCase",
    "EvalCaseResult",
    "FixtureRetriever",
    "create_parser",
    "evaluate",
    "format_report",
    "load_cases",
    "main",
]
