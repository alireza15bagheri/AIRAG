"""Unit tests for release metadata validation (step 11.6).

These tests are deterministic and model-free: they build temporary
``pyproject.toml``/``CHANGELOG.md`` files and exercise the same CLI that the
release workflow runs directly with ``python src/airag/release.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.airag.release import (
    ReleaseError,
    create_parser,
    extract_changelog_section,
    main,
    read_project_version,
    release_notes_for_tag,
    validate_release_tag,
    write_release_notes,
)

PYPROJECT = """\
[build-system]
requires = ["setuptools>=68.0"]

[project]
name = "airag"
version = "1.2.3"
description = "Example"

[tool.ruff]
line-length = 100
"""

CHANGELOG = """\
# Changelog

## [Unreleased]

- Future work.

## [1.2.3] - 2026-12-17

### Added

- Initial release.
- CI workflow.

## [1.2.2] - 2026-12-01

- Previous release.
"""


def _write_release_files(
    tmp_path: Path,
    *,
    pyproject: str = PYPROJECT,
    changelog: str = CHANGELOG,
) -> tuple[Path, Path]:
    pyproject_path = tmp_path / "pyproject.toml"
    changelog_path = tmp_path / "CHANGELOG.md"
    pyproject_path.write_text(pyproject, encoding="utf-8")
    changelog_path.write_text(changelog, encoding="utf-8")
    return pyproject_path, changelog_path


class TestReadProjectVersion:
    def test_reads_the_project_table_version(self, tmp_path: Path) -> None:
        pyproject_path, _ = _write_release_files(tmp_path)

        assert read_project_version(pyproject_path) == "1.2.3"

    def test_ignores_version_outside_the_project_table(self, tmp_path: Path) -> None:
        text = PYPROJECT.replace('version = "1.2.3"', 'name = "airag"') + (
            '\n[tool.other]\nversion = "9.9.9"\n'
        )
        pyproject_path, _ = _write_release_files(tmp_path, pyproject=text)

        with pytest.raises(ReleaseError, match="no \\[project\\] version"):
            read_project_version(pyproject_path)

    def test_missing_file_raises_release_error(self, tmp_path: Path) -> None:
        with pytest.raises(ReleaseError, match="Could not read pyproject"):
            read_project_version(tmp_path / "missing.toml")

    def test_missing_project_table_raises_release_error(self, tmp_path: Path) -> None:
        pyproject_path, _ = _write_release_files(tmp_path, pyproject='[tool.ruff]\n')

        with pytest.raises(ReleaseError, match="no \\[project\\] section"):
            read_project_version(pyproject_path)

    def test_invalid_version_rejected(self, tmp_path: Path) -> None:
        pyproject_path, _ = _write_release_files(
            tmp_path, pyproject=PYPROJECT.replace("1.2.3", "release-one")
        )

        with pytest.raises(ReleaseError, match="Invalid project version"):
            read_project_version(pyproject_path)

    def test_accepts_prerelease_and_build_versions(self, tmp_path: Path) -> None:
        pyproject_path, _ = _write_release_files(
            tmp_path, pyproject=PYPROJECT.replace("1.2.3", "2.0.0-rc.1+build.5")
        )

        assert read_project_version(pyproject_path) == "2.0.0-rc.1+build.5"

    def test_real_repository_version_is_semver(self) -> None:
        version = read_project_version(Path(__file__).resolve().parents[2] / "pyproject.toml")

        assert version.count(".") >= 2
        assert validate_release_tag(f"v{version}", version) == f"v{version}"


class TestValidateReleaseTag:
    def test_matching_tag_is_returned(self) -> None:
        assert validate_release_tag("v1.2.3", "1.2.3") == "v1.2.3"

    def test_mismatched_tag_rejected(self) -> None:
        with pytest.raises(ReleaseError, match="does not match project version"):
            validate_release_tag("v1.2.4", "1.2.3")

    def test_missing_v_prefix_rejected(self) -> None:
        with pytest.raises(ReleaseError, match="does not match project version"):
            validate_release_tag("1.2.3", "1.2.3")

    @pytest.mark.parametrize("tag", ["", "   ", None])
    def test_empty_or_non_string_tag_rejected(self, tag: object) -> None:
        with pytest.raises(ReleaseError, match="non-empty string"):
            validate_release_tag(tag, "1.2.3")  # type: ignore[arg-type]

    def test_invalid_version_rejected(self) -> None:
        with pytest.raises(ReleaseError, match="Invalid project version"):
            validate_release_tag("vnext", "next")


class TestExtractChangelogSection:
    def test_extracts_only_the_matching_section(self) -> None:
        section = extract_changelog_section(CHANGELOG, "1.2.3")

        assert "### Added" in section
        assert "- Initial release." in section
        assert "Previous release" not in section
        assert "Future work" not in section

    def test_heading_without_date_is_supported(self) -> None:
        text = "# Changelog\n\n## [1.2.3]\n\n- Notes.\n"

        assert extract_changelog_section(text, "1.2.3") == "- Notes."

    def test_missing_section_rejected(self) -> None:
        with pytest.raises(ReleaseError, match="has no '## \\[9.9.9\\]' section"):
            extract_changelog_section(CHANGELOG, "9.9.9")

    def test_prefix_version_does_not_match_longer_version(self) -> None:
        text = "## [1.2.30] - 2026-12-17\n\n- Wrong.\n"

        with pytest.raises(ReleaseError, match="no.*\\[1.2.3\\]"):
            extract_changelog_section(text, "1.2.3")

    def test_empty_changelog_rejected(self) -> None:
        with pytest.raises(ReleaseError, match="CHANGELOG is empty"):
            extract_changelog_section("   \n", "1.2.3")

    def test_empty_section_rejected(self) -> None:
        text = "## [1.2.3] - 2026-12-17\n\n## [1.2.2] - 2026-12-01\n\n- Old.\n"

        with pytest.raises(ReleaseError, match="section for 1.2.3 is empty"):
            extract_changelog_section(text, "1.2.3")

    def test_last_section_runs_to_end_of_file(self) -> None:
        text = "## [1.2.3] - 2026-12-17\n\n- Last.\n"

        assert extract_changelog_section(text, "1.2.3") == "- Last."

    def test_non_string_changelog_rejected(self) -> None:
        with pytest.raises(ReleaseError, match="CHANGELOG is empty"):
            extract_changelog_section(None, "1.2.3")  # type: ignore[arg-type]


class TestReleaseNotes:
    def test_release_notes_combine_validation_and_extraction(self, tmp_path: Path) -> None:
        pyproject_path, changelog_path = _write_release_files(tmp_path)

        notes = release_notes_for_tag(
            "v1.2.3",
            pyproject_path=pyproject_path,
            changelog_path=changelog_path,
        )

        assert notes.startswith("### Added")
        assert notes.endswith("\n")
        assert "Initial release." in notes

    def test_release_notes_reject_mismatched_tag(self, tmp_path: Path) -> None:
        pyproject_path, changelog_path = _write_release_files(tmp_path)

        with pytest.raises(ReleaseError, match="does not match"):
            release_notes_for_tag(
                "v1.2.4",
                pyproject_path=pyproject_path,
                changelog_path=changelog_path,
            )

    def test_missing_changelog_file_rejected(self, tmp_path: Path) -> None:
        pyproject_path, _ = _write_release_files(tmp_path)

        with pytest.raises(ReleaseError, match="Could not read changelog"):
            release_notes_for_tag(
                "v1.2.3",
                pyproject_path=pyproject_path,
                changelog_path=tmp_path / "missing.md",
            )

    def test_write_release_notes_creates_parent_directories(self, tmp_path: Path) -> None:
        pyproject_path, changelog_path = _write_release_files(tmp_path)
        output = tmp_path / "artifacts" / "release-notes.md"

        written = write_release_notes(
            "v1.2.3",
            output,
            pyproject_path=pyproject_path,
            changelog_path=changelog_path,
        )

        assert written == output
        assert output.read_text(encoding="utf-8") == release_notes_for_tag(
            "v1.2.3",
            pyproject_path=pyproject_path,
            changelog_path=changelog_path,
        )

    def test_write_release_notes_reports_write_errors(self, tmp_path: Path) -> None:
        pyproject_path, changelog_path = _write_release_files(tmp_path)
        output_dir = tmp_path / "output-dir"
        output_dir.mkdir()

        with pytest.raises(ReleaseError, match="Could not write release notes"):
            write_release_notes(
                "v1.2.3",
                output_dir,
                pyproject_path=pyproject_path,
                changelog_path=changelog_path,
            )

    def test_real_repository_release_metadata_matches_version(self) -> None:
        root = Path(__file__).resolve().parents[2]
        version = read_project_version(root / "pyproject.toml")
        notes = release_notes_for_tag(
            f"v{version}",
            pyproject_path=root / "pyproject.toml",
            changelog_path=root / "CHANGELOG.md",
        )

        assert "AIRAG" in notes or "RAG" in notes
        assert not notes.startswith("## ")


class TestReleaseCli:
    def test_parser_has_expected_defaults(self) -> None:
        args = create_parser().parse_args(["--tag", "v1.2.3", "--notes-file", "notes.md"])

        assert args.tag == "v1.2.3"
        assert args.pyproject == Path("pyproject.toml")
        assert args.changelog == Path("CHANGELOG.md")
        assert args.notes_file == Path("notes.md")

    def test_main_writes_notes_and_returns_zero(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        pyproject_path, changelog_path = _write_release_files(tmp_path)
        notes_path = tmp_path / "notes.md"

        exit_code = main(
            [
                "--tag",
                "v1.2.3",
                "--pyproject",
                str(pyproject_path),
                "--changelog",
                str(changelog_path),
                "--notes-file",
                str(notes_path),
            ]
        )

        assert exit_code == 0
        assert notes_path.is_file()
        captured = capsys.readouterr()
        assert "Release notes written" in captured.out
        assert captured.err == ""

    def test_main_returns_one_and_prints_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        pyproject_path, changelog_path = _write_release_files(tmp_path)

        exit_code = main(
            [
                "--tag",
                "v9.9.9",
                "--pyproject",
                str(pyproject_path),
                "--changelog",
                str(changelog_path),
                "--notes-file",
                str(tmp_path / "notes.md"),
            ]
        )

        assert exit_code == 1
        captured = capsys.readouterr()
        assert "does not match project version" in captured.err
        assert captured.out == ""
