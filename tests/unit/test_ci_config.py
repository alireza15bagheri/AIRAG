"""Static contract tests for CI/CD and release automation (step 11.6).

These tests parse the GitHub Actions workflows, CHANGELOG and documentation so
the delivery pipeline is verified deterministically without network access or
a GitHub runner. They mirror the deployment-contract tests from step 11.1.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.airag.ingestion.config import read_config_file

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
CI_WORKFLOW = WORKFLOWS / "ci.yml"
RELEASE_WORKFLOW = WORKFLOWS / "release.yml"
CHANGELOG = ROOT / "CHANGELOG.md"
PYPROJECT = ROOT / "pyproject.toml"
DOCKERFILE = ROOT / "Dockerfile"
REQUIREMENTS = ROOT / "requirements.txt"
DOCKERIGNORE = ROOT / ".dockerignore"
README = ROOT / "README.md"
DEPLOYMENT_DOC = ROOT / "docs" / "DEPLOYMENT.md"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _workflow(path: Path) -> dict[str, Any]:
    data = read_config_file(path)
    assert isinstance(data, dict)
    return data


def _job(workflow: dict[str, Any], name: str) -> dict[str, Any]:
    job = workflow["jobs"][name]
    assert isinstance(job, dict)
    return job


def _steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    steps = job["steps"]
    assert isinstance(steps, list)
    return steps


def _run_text(job: dict[str, Any]) -> str:
    return "\n".join(str(step.get("run", "")) for step in _steps(job))


def _uses(job: dict[str, Any]) -> list[str]:
    return [str(step["uses"]) for step in _steps(job) if "uses" in step]


def _step_using(job: dict[str, Any], prefix: str) -> dict[str, Any]:
    matches = [
        step for step in _steps(job) if str(step.get("uses", "")).startswith(prefix)
    ]
    assert len(matches) == 1, f"expected one step using {prefix}, got {matches}"
    return matches[0]


class TestCiWorkflow:
    def test_workflow_parses_and_has_read_only_permissions(self) -> None:
        workflow = _workflow(CI_WORKFLOW)

        assert workflow["name"] == "CI"
        assert workflow["permissions"] == {"contents": "read"}
        assert workflow["concurrency"]["cancel-in-progress"] is True

    def test_triggers_on_master_push_pull_request_and_manual_dispatch(self) -> None:
        triggers = _workflow(CI_WORKFLOW)["on"]

        assert triggers["push"]["branches"] == ["master"]
        assert "pull_request" in triggers
        assert "workflow_dispatch" in triggers

    def test_pins_python_node_and_cpu_torch_versions(self) -> None:
        env = _workflow(CI_WORKFLOW)["env"]

        assert env["PYTHON_VERSION"] == "3.12"
        assert env["NODE_VERSION"] == "22"
        assert env["PYTHONPATH"] == "src"
        assert env["TORCH_INDEX_URL"] == "https://download.pytorch.org/whl/cpu"
        torch_pin = re.search(r"^torch==(\S+)$", _read(REQUIREMENTS), re.MULTILINE)
        docker_torch = re.search(
            r"^ARG TORCH_VERSION=(\S+)$", _read(DOCKERFILE), re.MULTILINE
        )
        assert torch_pin is not None
        assert docker_torch is not None
        assert env["TORCH_VERSION"] == torch_pin.group(1) == docker_torch.group(1)

    def test_backend_job_sets_up_python_with_pip_cache(self) -> None:
        job = _job(_workflow(CI_WORKFLOW), "backend")
        setup = _step_using(job, "actions/setup-python")

        assert job["runs-on"] == "ubuntu-latest"
        assert setup["with"]["python-version"] == "${{ env.PYTHON_VERSION }}"
        assert setup["with"]["cache"] == "pip"
        assert "requirements.txt" in setup["with"]["cache-dependency-path"]
        assert "requirements-dev.txt" in setup["with"]["cache-dependency-path"]

    def test_backend_installs_cpu_torch_and_dev_dependencies(self) -> None:
        run = _run_text(_job(_workflow(CI_WORKFLOW), "backend"))

        assert "pip install" in run
        assert '"torch==${TORCH_VERSION}"' in run
        assert "--extra-index-url" in run
        assert "requirements-dev.txt" in run

    def test_backend_runs_ruff_mypy_and_full_model_free_tests(self) -> None:
        run = _run_text(_job(_workflow(CI_WORKFLOW), "backend"))

        assert "python -m ruff check src/airag tests" in run
        assert "cd src && python -m mypy airag" in run
        assert "python -m pytest -q" in run
        assert "--cov=src.airag" in run
        assert "--cov-report=term-missing" in run

    def test_backend_enforces_the_85_percent_coverage_gate(self) -> None:
        run = _run_text(_job(_workflow(CI_WORKFLOW), "backend"))

        assert "--cov-fail-under=85" in run

    def test_backend_uploads_coverage_even_when_tests_fail(self) -> None:
        job = _job(_workflow(CI_WORKFLOW), "backend")
        upload = _step_using(job, "actions/upload-artifact")

        assert upload["if"] == "always()"
        assert upload["with"]["name"] == "python-coverage"
        assert upload["with"]["path"] == "coverage.xml"
        assert upload["with"]["if-no-files-found"] == "ignore"

    def test_frontend_job_uses_node_with_npm_cache(self) -> None:
        job = _job(_workflow(CI_WORKFLOW), "frontend")
        setup = _step_using(job, "actions/setup-node")

        assert job["runs-on"] == "ubuntu-latest"
        assert job["defaults"]["run"]["working-directory"] == "frontend"
        assert setup["with"]["node-version"] == "${{ env.NODE_VERSION }}"
        assert setup["with"]["cache"] == "npm"
        assert "frontend/package-lock.json" in setup["with"]["cache-dependency-path"]

    def test_frontend_job_runs_tests_build_and_lint_with_locked_install(self) -> None:
        run = _run_text(_job(_workflow(CI_WORKFLOW), "frontend"))

        assert "npm ci" in run
        assert "npm test" in run
        assert "npm run build" in run
        assert "npm run lint" in run

    def test_actions_are_pinned_to_major_versions(self) -> None:
        uses = [
            *sum((_uses(job) for job in _workflow(CI_WORKFLOW)["jobs"].values()), []),
            *sum((_uses(job) for job in _workflow(RELEASE_WORKFLOW)["jobs"].values()), []),
        ]

        assert "actions/checkout@v4" in uses
        assert "actions/setup-python@v5" in uses
        assert "actions/setup-node@v4" in uses
        assert "actions/upload-artifact@v4" in uses
        assert "actions/download-artifact@v4" in uses
        assert all(re.search(r"@v\d+$", action) for action in uses)

    def test_workflows_do_not_interpolate_event_data_into_shell_scripts(self) -> None:
        for path in (CI_WORKFLOW, RELEASE_WORKFLOW):
            for job in _workflow(path)["jobs"].values():
                for step in _steps(job):
                    if "run" not in step:
                        continue
                    run = str(step["run"])
                    assert "${{ github.event" not in run
                    assert "${{ inputs." not in run

    def test_workflows_do_not_contain_api_keys_or_private_keys(self) -> None:
        for path in (CI_WORKFLOW, RELEASE_WORKFLOW):
            text = _read(path)
            assert "API_KEY" not in text
            assert "PRIVATE KEY" not in text
        assert "secrets.GITHUB_TOKEN" in _read(RELEASE_WORKFLOW)


class TestReleaseWorkflow:
    def test_triggers_on_version_tags_and_manual_dispatch(self) -> None:
        triggers = _workflow(RELEASE_WORKFLOW)["on"]

        assert triggers["push"]["tags"] == ["v*.*.*"]
        assert triggers["workflow_dispatch"]["inputs"]["tag"]["required"] is True

    def test_release_workflow_is_concurrency_guarded_and_least_privileged(self) -> None:
        workflow = _workflow(RELEASE_WORKFLOW)

        assert workflow["permissions"] == {"contents": "read"}
        assert workflow["concurrency"]["cancel-in-progress"] is False

    def test_validate_job_runs_standalone_release_metadata_check(self) -> None:
        job = _job(_workflow(RELEASE_WORKFLOW), "validate")
        run = _run_text(job)

        assert "python src/airag/release.py" in run
        assert '--tag "$RELEASE_TAG"' in run
        assert "--pyproject pyproject.toml" in run
        assert "--changelog CHANGELOG.md" in run
        assert "--notes-file release-notes.md" in run

    def test_validate_job_passes_tag_through_environment_not_shell_interpolation(self) -> None:
        job = _job(_workflow(RELEASE_WORKFLOW), "validate")
        validate_step = next(
            step for step in _steps(job) if "release.py" in str(step.get("run", ""))
        )

        assert validate_step["env"]["RELEASE_TAG"] == (
            "${{ github.event_name == 'workflow_dispatch' && inputs.tag || github.ref_name }}"
        )

    def test_validate_job_uploads_non_empty_release_notes(self) -> None:
        job = _job(_workflow(RELEASE_WORKFLOW), "validate")
        upload = _step_using(job, "actions/upload-artifact")

        assert upload["with"]["name"] == "release-notes"
        assert upload["with"]["path"] == "release-notes.md"
        assert upload["with"]["if-no-files-found"] == "error"

    def test_build_job_builds_wheel_and_sdist_with_pinned_build_tool(self) -> None:
        job = _job(_workflow(RELEASE_WORKFLOW), "build")
        run = _run_text(job)
        build_pin = re.search(r"^build==(\S+)$", _read(REQUIREMENTS), re.MULTILINE)

        assert job["needs"] == "validate"
        assert build_pin is not None
        assert f"build=={build_pin.group(1)}" in run
        assert "python -m build" in run
        upload = _step_using(job, "actions/upload-artifact")
        assert upload["with"]["path"] == "dist/"
        assert upload["with"]["if-no-files-found"] == "error"

    def test_image_job_pushes_runtime_image_to_ghcr(self) -> None:
        workflow = _workflow(RELEASE_WORKFLOW)
        job = _job(workflow, "publish-image")

        assert workflow["env"]["REGISTRY"] == "ghcr.io"
        assert workflow["env"]["IMAGE_NAME"] == "${{ github.repository_owner }}/airag"
        assert job["needs"] == "validate"
        assert job["permissions"] == {"contents": "read", "packages": "write"}
        assert "docker/setup-buildx-action@v3" in _uses(job)
        assert "docker/login-action@v3" in _uses(job)
        assert "docker/metadata-action@v5" in _uses(job)
        assert "docker/build-push-action@v6" in _uses(job)

    def test_image_job_uses_semver_tags_and_runtime_target(self) -> None:
        job = _job(_workflow(RELEASE_WORKFLOW), "publish-image")
        metadata = _step_using(job, "docker/metadata-action")
        build = _step_using(job, "docker/build-push-action")

        assert metadata["with"]["images"] == (
            "${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}"
        )
        assert "type=semver,pattern={{version}}" in metadata["with"]["tags"]
        assert build["with"]["target"] == "runtime"
        assert build["with"]["push"] is True
        assert build["with"]["platforms"] == "linux/amd64"
        assert build["with"]["context"] == "."

    def test_image_job_logs_in_with_the_scoped_github_token(self) -> None:
        job = _job(_workflow(RELEASE_WORKFLOW), "publish-image")
        login = _step_using(job, "docker/login-action")

        assert login["with"]["registry"] == "${{ env.REGISTRY }}"
        assert login["with"]["username"] == "${{ github.actor }}"
        assert login["with"]["password"] == "${{ secrets.GITHUB_TOKEN }}"

    def test_release_job_depends_on_build_and_image_publication(self) -> None:
        job = _job(_workflow(RELEASE_WORKFLOW), "release")

        assert job["needs"] == ["build", "publish-image"]
        assert job["permissions"] == {"contents": "write"}

    def test_release_job_downloads_notes_and_distributions(self) -> None:
        job = _job(_workflow(RELEASE_WORKFLOW), "release")
        downloads = [
            step for step in _steps(job) if str(step.get("uses", "")).startswith(
                "actions/download-artifact"
            )
        ]

        assert {step["with"]["name"] for step in downloads} == {
            "release-notes",
            "python-dist",
        }
        dist_download = next(
            step for step in downloads if step["with"]["name"] == "python-dist"
        )
        assert dist_download["with"]["path"] == "dist"

    def test_release_job_creates_or_updates_the_release_with_notes_and_assets(self) -> None:
        job = _job(_workflow(RELEASE_WORKFLOW), "release")
        run = _run_text(job)
        release_step = next(
            step for step in _steps(job) if "gh release" in str(step.get("run", ""))
        )

        assert release_step["env"]["GH_TOKEN"] == "${{ secrets.GITHUB_TOKEN }}"
        assert 'RELEASE_TAG' in release_step["env"]
        assert "gh release view" in run
        assert "gh release edit" in run
        assert "gh release upload" in run
        assert "gh release create" in run
        assert "--verify-tag" in run
        assert "--notes-file release-notes.md" in run
        assert "dist/*" in run


class TestChangelog:
    def test_has_title_unreleased_and_current_version_sections(self) -> None:
        text = _read(CHANGELOG)
        version_match = re.search(
            r'^version\s*=\s*"([^"]+)"', _read(PYPROJECT), re.MULTILINE
        )

        assert version_match is not None
        version = version_match.group(1)
        assert text.startswith("# Changelog")
        assert "## [Unreleased]" in text
        assert re.search(
            rf"^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}$",
            text,
            re.MULTILINE,
        )

    def test_each_version_heading_is_unique_and_dated(self) -> None:
        headings = re.findall(r"^## \[.*$", _read(CHANGELOG), re.MULTILINE)

        assert headings
        assert len(headings) == len(set(headings))
        version_headings = [heading for heading in headings if "Unreleased" not in heading]
        assert version_headings
        for heading in version_headings:
            assert re.fullmatch(
                r"## \[\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)*\] - \d{4}-\d{2}-\d{2}",
                heading,
            )

    def test_documents_ci_cd_and_release_automation(self) -> None:
        text = _read(CHANGELOG)

        assert "11.6" in text
        assert "GitHub Actions" in text
        assert "coverage gate" in text
        assert "GHCR" in text


class TestCiDocumentation:
    def test_readme_shows_ci_badge_status_docs_and_next_step(self) -> None:
        text = _read(README)

        assert "actions/workflows/ci.yml/badge.svg" in text
        assert "11.6 CI/CD" in text or "11.6 CI/CD" in text.replace("**", "")
        assert "11.7" in text
        assert "Phase 11 (Production readiness, 11.1-11.7) ✅ **Complete**" in text
        assert "**Next:** Phase 12" in text
        assert "CHANGELOG.md" in text
        assert ".github/workflows/ci.yml" in text

    def test_deployment_guide_documents_ci_releases_and_ghcr(self) -> None:
        text = _read(DEPLOYMENT_DOC)

        assert "11.6" in text
        assert "ghcr.io" in text
        assert "v*.*.*" in text
        assert "CHANGELOG" in text
        assert "ci.yml" in text

    def test_workflow_metadata_is_excluded_from_docker_build_context(self) -> None:
        patterns = {
            line.strip()
            for line in _read(DOCKERIGNORE).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }

        assert ".github" in patterns

    def test_workflows_cover_master_push_and_pull_requests(self) -> None:
        triggers = _workflow(CI_WORKFLOW)["on"]

        assert triggers["push"]["branches"] == ["master"]
        assert triggers["pull_request"] is None
