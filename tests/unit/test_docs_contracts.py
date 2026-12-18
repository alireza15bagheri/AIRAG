"""Static contracts for the 11.7 documentation set.

These tests keep the human-facing guides aligned with the code without
starting a server, a Docker daemon, Ollama or any model. They parse the real
CLI parser, configuration dataclass, API router decorators and error mapping,
then assert that the documents mention every contract they claim to describe.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import fields
from pathlib import Path

import pytest

from src.airag.api.errors import _STATUS_BY_TYPE
from src.airag.ingestion.cli import create_parser
from src.airag.ingestion.config import IngestionConfig
from src.airag.ingestion.factory import supported_extensions

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"

NEW_DOCS = (
    "INGESTION.md",
    "API.md",
    "RUNBOOK.md",
    "DEVELOPMENT_LOG.md",
)
LINK_CHECKED_DOCS = (*NEW_DOCS, "DEPLOYMENT.md", "DECISIONS.md")
LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
ADR_HEADING = re.compile(r"^## ADR-(\d{3}): (.+)$", re.MULTILINE)
ADR_ROW = re.compile(
    r"^\| (\d{3}) \| (.+?) \| (Accepted|Deferred|Proposed|Rejected|Superseded) "
    r"\| (\d{4}-\d{2}-\d{2}) \|$",
    re.MULTILINE,
)
ROUTE_DECORATOR = re.compile(
    r"@router\.(get|post|put|patch|delete)\(\s*[\"']([^\"']+)[\"']",
    re.IGNORECASE,
)


def read(path: Path) -> str:
    """Read a UTF-8 repository file."""
    return path.read_text(encoding="utf-8")


def doc(name: str) -> str:
    """Read a file from ``docs/``."""
    return read(DOCS / name)


def local_links(text: str) -> list[str]:
    """Return relative Markdown link targets, without anchors or externals."""
    targets: list[str] = []
    for raw in LINK_PATTERN.findall(text):
        target = raw.strip().strip("<>")
        if not target or target.startswith(("#", "http://", "https://", "mailto:")):
            continue
        targets.append(target.split("#", 1)[0])
    return targets


def subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """Return the CLI's subcommand parsers keyed by name."""
    action = next(
        item
        for item in parser._actions
        if isinstance(item, argparse._SubParsersAction)
    )
    return dict(action.choices)


def option_strings(parser: argparse.ArgumentParser) -> set[str]:
    """Return the non-help option strings declared by one parser."""
    options: set[str] = set()
    for action in parser._actions:
        options.update(action.option_strings)
    options.discard("-h")
    options.discard("--help")
    return options


@pytest.mark.parametrize("name", NEW_DOCS)
def test_required_documents_exist_and_are_substantial(name: str) -> None:
    path = DOCS / name
    assert path.is_file(), f"missing documentation file: {path}"
    assert len(read(path)) > 1500, f"{name} is too short to be useful"


def test_license_is_mit() -> None:
    text = read(ROOT / "LICENSE")
    assert text.startswith("MIT License")
    assert "Permission is hereby granted, free of charge" in text
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in text
    assert "2026" in text
    assert "MIT" in read(ROOT / "pyproject.toml")
    assert 'org.opencontainers.image.licenses="MIT"' in read(ROOT / "Dockerfile")


@pytest.mark.parametrize(
    ("name", "sections"),
    (
        (
            "INGESTION.md",
            (
                "## 1. What ingestion does",
                "## 2. Quick start",
                "## 3. CLI reference",
                "## 4. Configuration layers",
                "## 5. Chunking strategies",
                "## 6. Embeddings",
                "## 7. Vector storage",
                "## 8. Checkpoints and resume",
                "## 9. Dead-letter queue",
                "## 10. Logging and metrics",
                "## 11. Programmatic usage",
                "## 13. Troubleshooting",
            ),
        ),
        (
            "API.md",
            (
                "## Authentication",
                "## Rate limiting",
                "## Error envelope",
                "## Route index",
                "## Documents",
                "## Dead-letter queue",
                "## Grounded query",
                "## Metrics",
                "## OpenAPI and Swagger",
            ),
        ),
        (
            "RUNBOOK.md",
            (
                "## 3. Daily checks",
                "## 5. Health and readiness",
                "## 7. Metrics and performance",
                "## 8. Incident playbooks",
                "## 9. Backup",
                "## 10. Restore and restore drill",
                "## 11. Key rotation",
                "## 12. Release and rollback",
                "## 13. Disaster recovery",
            ),
        ),
        (
            "DEVELOPMENT_LOG.md",
            (
                "## 3. Step ledger",
                "## 4. Test and coverage baselines",
                "## 5. Release history",
                "## 8. Next development step",
            ),
        ),
    ),
)
def test_required_sections_are_present(name: str, sections: tuple[str, ...]) -> None:
    text = doc(name)
    missing = [section for section in sections if section not in text]
    assert not missing, f"{name} is missing sections: {missing}"


@pytest.mark.parametrize("name", LINK_CHECKED_DOCS)
def test_local_documentation_links_resolve(name: str) -> None:
    source = DOCS / name
    missing = sorted(
        {
            target
            for target in local_links(read(source))
            if not (source.parent / target).resolve().exists()
        }
    )
    assert not missing, f"{name} has broken local links: {missing}"


def test_readme_links_resolve() -> None:
    source = ROOT / "README.md"
    missing = sorted(
        {
            target
            for target in local_links(read(source))
            if not (source.parent / target).resolve().exists()
        }
    )
    assert not missing, f"README.md has broken local links: {missing}"


def test_ingestion_guide_covers_every_config_field() -> None:
    text = doc("INGESTION.md")
    missing = [field.name for field in fields(IngestionConfig) if field.name not in text]
    assert not missing, f"INGESTION.md is missing config fields: {missing}"


def test_ingestion_guide_covers_every_cli_command_and_option() -> None:
    text = doc("INGESTION.md")
    parser = create_parser()
    assert "--log-level" in text
    for name, child in subparsers(parser).items():
        assert name in text, f"INGESTION.md is missing command {name!r}"
        missing = sorted(
            option for option in option_strings(child) if option not in text
        )
        assert not missing, f"INGESTION.md is missing {name} options: {missing}"


def test_ingestion_guide_covers_supported_extensions() -> None:
    text = doc("INGESTION.md")
    missing = [extension for extension in supported_extensions() if extension not in text]
    assert not missing, f"INGESTION.md is missing extensions: {missing}"


def test_api_guide_covers_every_router_route() -> None:
    text = doc("API.md")
    routes: set[str] = set()
    for router in (ROOT / "src" / "airag" / "api" / "routers").glob("*.py"):
        routes.update(path for _method, path in ROUTE_DECORATOR.findall(read(router)))
    assert routes, "no API routes were discovered"
    missing = sorted(path for path in routes if path not in text)
    assert not missing, f"API.md is missing routes: {missing}"
    assert "/openapi.json" in text
    assert "/docs" in text


def test_api_guide_covers_every_error_status_mapping() -> None:
    text = doc("API.md")
    missing = [
        (exc_type.__name__, status)
        for exc_type, status in _STATUS_BY_TYPE
        if exc_type.__name__ not in text or str(status) not in text
    ]
    assert not missing, f"API.md is missing error mappings: {missing}"


def test_api_guide_documents_auth_rate_limit_and_envelope() -> None:
    text = doc("API.md")
    for marker in (
        "X-API-Key",
        "Authorization: Bearer",
        "WWW-Authenticate",
        "X-RateLimit-Limit",
        "X-RateLimit-Remaining",
        "Retry-After",
        "X-Correlation-ID",
        "correlation_id",
        "refused",
    ):
        assert marker in text, f"API.md is missing {marker!r}"


def test_runbook_covers_core_operator_actions() -> None:
    text = doc("RUNBOOK.md")
    for marker in (
        "/healthz",
        "/readyz",
        "/metrics",
        "/documents/dlq/retry",
        "src.airag.reliability backup",
        "src.airag.reliability inspect",
        "src.airag.reliability restore",
        "--force",
        "docker compose up -d --build",
        "docker compose logs",
        "git tag",
        "API_KEY",
    ):
        assert marker in text, f"RUNBOOK.md is missing {marker!r}"


def test_development_log_covers_phase_11_steps() -> None:
    text = doc("DEVELOPMENT_LOG.md")
    for step in ("11.1", "11.2", "11.3", "11.4", "11.5", "11.6", "11.7"):
        assert f"| {step} |" in text, f"DEVELOPMENT_LOG.md is missing step {step}"
    assert "2193 total" in text
    assert "2223 total" in text
    assert "105 passed" in text
    assert "95.56%" in text


def test_decisions_index_matches_adr_sections() -> None:
    text = doc("DECISIONS.md")
    headings = {
        number: title.strip()
        for number, title in ADR_HEADING.findall(text)
    }
    rows = {
        number: (title.strip(), status, date)
        for number, title, status, date in ADR_ROW.findall(text)
    }
    assert set(headings) == set(rows), "ADR index and sections disagree"
    assert set(headings) == {f"{number:03d}" for number in range(1, 14)}
    for number, title in headings.items():
        assert rows[number][0] == title, f"ADR-{number} title mismatch"
        assert rows[number][1] == "Accepted", f"ADR-{number} is not accepted"
        assert rows[number][2] == "2026-12-18" or number in {"001", "002", "003"}


def test_decisions_cover_phase_10_and_11_topics() -> None:
    text = doc("DECISIONS.md")
    for marker in (
        "Chunking strategies",
        "Grounded generation with Ollama",
        "hybrid retrieval",
        "Cross-encoder reranking",
        "Three-stage container build",
        "Static API-key authentication",
        "bounded retries, DLQ replay and checksummed backups",
        "In-process metrics",
        "GitHub Actions CI gates",
        "Documentation set, runbooks",
    ):
        assert marker in text, f"DECISIONS.md is missing {marker!r}"


def test_readme_marks_phase_11_complete_and_links_new_docs() -> None:
    text = read(ROOT / "README.md")
    assert "Phase 11 (Production readiness, 11.1-11.7) ✅ **Complete**" in text
    assert "Phase 12" in text
    for name in NEW_DOCS:
        assert f"docs/{name}" in text, f"README.md does not link {name}"


def test_roadmap_marks_11_7_and_phase_11_complete() -> None:
    text = doc("ROADMAP.md")
    assert "- [x] 11.7 Documentation" in text
    assert "Phase 11 – Production Readiness ✅" in text
    assert "| G | 11 | Production readiness (security, deploy, ops, docs) | A–E | ✅ Completed (11.1-11.7) |" in text
    assert "Phase 12 → Post-readiness hardening" in text


def test_changelog_records_11_7_documentation() -> None:
    text = read(ROOT / "CHANGELOG.md")
    unreleased = text.split("## [Unreleased]", 1)[1].split("## [0.1.0]", 1)[0]
    assert "11.7" in unreleased
    for name in NEW_DOCS:
        assert name in unreleased, f"CHANGELOG.md does not mention {name}"
    assert "LICENSE" in unreleased


def test_deployment_guide_links_the_runbook_and_api_guides() -> None:
    text = doc("DEPLOYMENT.md")
    for name in NEW_DOCS:
        assert f"]({name})" in text, f"DEPLOYMENT.md does not link {name}"
