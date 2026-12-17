"""Release metadata validation for tagged CI releases (step 11.6).

The module is deliberately stdlib-only so the release workflow can execute it
directly with ``python src/airag/release.py`` before installing the project's
runtime dependencies. Tests import it through the package like any other
module.

Validation rules:

- the tag must be ``v`` plus the exact ``[project].version`` from ``pyproject.toml``;
- ``CHANGELOG.md`` must contain a non-empty ``## [version]`` section;
- the extracted section is written verbatim as GitHub release notes.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

_VERSION_PATTERN = r"\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)*"
_PROJECT_SECTION_RE = re.compile(r"(?ms)^\[project\][ \t]*$(.*?)(?=^\[|\Z)")
_PROJECT_VERSION_RE = re.compile(r'(?m)^version[ \t]*=[ \t]*"([^"]+)"[ \t]*$')
_NEXT_HEADING_RE = re.compile(r"^##\s+", re.MULTILINE)


class ReleaseError(ValueError):
    """Raised when release metadata is missing, malformed or inconsistent."""


def read_project_version(pyproject_path: str | Path = "pyproject.toml") -> str:
    """Read and validate ``[project].version`` from a ``pyproject.toml`` file."""
    path = Path(pyproject_path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReleaseError(f"Could not read pyproject file: {path}") from exc
    section = _PROJECT_SECTION_RE.search(text)
    if section is None:
        raise ReleaseError(f"{path} has no [project] section")
    match = _PROJECT_VERSION_RE.search(section.group(1))
    if match is None:
        raise ReleaseError(f"{path} has no [project] version")
    version = match.group(1).strip()
    if re.fullmatch(_VERSION_PATTERN, version) is None:
        raise ReleaseError(f"Invalid project version: {version!r}")
    return version


def validate_release_tag(tag: str, version: str) -> str:
    """Return the validated tag or raise if it does not match ``version``."""
    if not isinstance(tag, str) or not tag.strip():
        raise ReleaseError("Release tag must be a non-empty string")
    if re.fullmatch(_VERSION_PATTERN, version) is None:
        raise ReleaseError(f"Invalid project version: {version!r}")
    expected = f"v{version}"
    if tag != expected:
        raise ReleaseError(
            f"Release tag {tag!r} does not match project version {version!r} "
            f"(expected {expected!r})"
        )
    return expected


def extract_changelog_section(changelog_text: str, version: str) -> str:
    """Return the non-empty changelog body for ``## [version]``."""
    if not isinstance(changelog_text, str) or not changelog_text.strip():
        raise ReleaseError("CHANGELOG is empty")
    heading = re.compile(
        rf"^##\s+\[{re.escape(version)}\](?:\s+-\s+\d{{4}}-\d{{2}}-\d{{2}})?\s*$",
        re.MULTILINE,
    )
    match = heading.search(changelog_text)
    if match is None:
        raise ReleaseError(f"CHANGELOG has no '## [{version}]' section")
    start = match.end()
    next_heading = _NEXT_HEADING_RE.search(changelog_text, start)
    end = next_heading.start() if next_heading is not None else len(changelog_text)
    section = changelog_text[start:end].strip()
    if not section:
        raise ReleaseError(f"CHANGELOG section for {version} is empty")
    return section


def release_notes_for_tag(
    tag: str,
    *,
    pyproject_path: str | Path = "pyproject.toml",
    changelog_path: str | Path = "CHANGELOG.md",
) -> str:
    """Validate ``tag`` and return the matching changelog section."""
    version = read_project_version(pyproject_path)
    validate_release_tag(tag, version)
    path = Path(changelog_path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReleaseError(f"Could not read changelog: {path}") from exc
    return extract_changelog_section(text, version) + "\n"


def write_release_notes(
    tag: str,
    output_path: str | Path,
    *,
    pyproject_path: str | Path = "pyproject.toml",
    changelog_path: str | Path = "CHANGELOG.md",
) -> Path:
    """Write validated release notes and return the output path."""
    notes = release_notes_for_tag(
        tag,
        pyproject_path=pyproject_path,
        changelog_path=changelog_path,
    )
    path = Path(output_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(notes, encoding="utf-8")
    except OSError as exc:
        raise ReleaseError(f"Could not write release notes: {path}") from exc
    return path


def create_parser() -> argparse.ArgumentParser:
    """Create the release-metadata CLI parser."""
    parser = argparse.ArgumentParser(
        prog="airag-release",
        description="Validate a release tag against pyproject.toml and CHANGELOG.md",
    )
    parser.add_argument("--tag", required=True, help="Release tag, for example v0.1.0")
    parser.add_argument(
        "--pyproject",
        type=Path,
        default=Path("pyproject.toml"),
        help="Path to pyproject.toml",
    )
    parser.add_argument(
        "--changelog",
        type=Path,
        default=Path("CHANGELOG.md"),
        help="Path to CHANGELOG.md",
    )
    parser.add_argument(
        "--notes-file",
        type=Path,
        required=True,
        help="Destination file for the extracted release notes",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the release validation CLI and return a process exit code."""
    parser = create_parser()
    args = parser.parse_args(argv)
    try:
        output = write_release_notes(
            args.tag,
            args.notes_file,
            pyproject_path=args.pyproject,
            changelog_path=args.changelog,
        )
    except ReleaseError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Release notes written: {output}")
    return 0


__all__ = [
    "ReleaseError",
    "create_parser",
    "extract_changelog_section",
    "main",
    "read_project_version",
    "release_notes_for_tag",
    "validate_release_tag",
    "write_release_notes",
]

if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
