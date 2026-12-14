"""
Unit tests for the container deployment baseline (step 11.1).

These tests are static and deterministic: they parse the Dockerfile,
docker-compose.yml and .dockerignore so container contracts are verified without
requiring a Docker daemon. They run in the image's `test` stage as well.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.airag.ingestion.config import read_config_file

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = ROOT / "Dockerfile"
COMPOSE_FILE = ROOT / "docker-compose.yml"
DOCKERIGNORE = ROOT / ".dockerignore"
ENV_EXAMPLE = ROOT / ".env.example"
REQUIREMENTS = ROOT / "requirements.txt"
REQUIREMENTS_DEV = ROOT / "requirements-dev.txt"
DEPLOYMENT_DOC = ROOT / "docs" / "DEPLOYMENT.md"

FROM_RE = re.compile(r"^\s*FROM\s+(\S+)(?:\s+AS\s+(\S+))?\s*$", re.IGNORECASE)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _dockerfile_stages() -> tuple[dict[str, str], dict[str, str]]:
    """Return stage name -> base image and stage name -> body."""
    bases: dict[str, str] = {}
    bodies: dict[str, list[str]] = {}
    current: str | None = None

    for line in _read(DOCKERFILE).splitlines():
        match = FROM_RE.match(line)
        if match:
            base, name = match.groups()
            if name is None:
                current = None
                continue
            current = name.lower()
            bases[current] = base
            bodies[current] = []
            continue
        if current is not None:
            bodies[current].append(line)

    return bases, {name: "\n".join(lines) for name, lines in bodies.items()}


def _compose() -> dict[str, Any]:
    data = read_config_file(COMPOSE_FILE)
    assert isinstance(data, dict)
    return data


class TestDockerfile:
    def test_declares_builder_test_and_runtime_stages(self) -> None:
        bases, _ = _dockerfile_stages()

        assert list(bases) == ["builder", "test", "runtime"]
        assert bases["builder"] == "python:${PYTHON_VERSION}-slim"
        assert bases["test"] == "builder"
        assert bases["runtime"] == "python:${PYTHON_VERSION}-slim"
        assert "ARG PYTHON_VERSION=3.12" in _read(DOCKERFILE)

    def test_builder_installs_pinned_runtime_dependencies(self) -> None:
        _, stages = _dockerfile_stages()
        builder = stages["builder"]

        assert "COPY requirements.txt" in builder
        assert "pip install -r requirements.txt" in builder
        assert "--extra-index-url" in builder
        assert "download.pytorch.org/whl/cpu" in builder

    def test_builder_installs_the_torch_version_pinned_in_requirements(self) -> None:
        text = _read(DOCKERFILE)
        requirements = _read(REQUIREMENTS)
        torch_pin = re.search(r"^torch==(\S+)$", requirements, re.MULTILINE)
        torch_arg = re.search(r"^ARG TORCH_VERSION=(\S+)$", text, re.MULTILINE)

        assert torch_pin is not None
        assert torch_arg is not None
        assert torch_arg.group(1) == torch_pin.group(1)
        assert torch_pin.group(1) in str(_compose()["services"]["airag"]["build"]["args"])

    def test_test_stage_runs_the_model_free_suite(self) -> None:
        _, stages = _dockerfile_stages()
        test_stage = stages["test"]

        assert "COPY requirements-dev.txt" in test_stage
        assert "pip install -r requirements-dev.txt" in test_stage
        assert "ENV PYTHONPATH=/app/src" in test_stage
        assert "COPY . ." in test_stage
        assert "python -m pytest -q" in test_stage

    def test_runtime_stage_excludes_test_and_build_tooling(self) -> None:
        _, stages = _dockerfile_stages()
        runtime = stages["runtime"].lower()

        assert "pytest" not in runtime
        assert "requirements-dev" not in runtime
        assert "build-essential" not in runtime
        assert "copy . ." not in runtime

    def test_runtime_uses_slim_base_with_torch_runtime_library(self) -> None:
        bases, stages = _dockerfile_stages()
        runtime = stages["runtime"]

        assert bases["runtime"] == "python:${PYTHON_VERSION}-slim"
        assert "libgomp1" in runtime
        assert "USER root" not in runtime

    def test_runtime_runs_as_non_root_user(self) -> None:
        _, stages = _dockerfile_stages()
        runtime = stages["runtime"]

        assert "groupadd --gid 10001 airag" in runtime
        assert "useradd --uid 10001 --gid airag" in runtime
        assert "\nUSER airag" in runtime
        assert "USER airag" in runtime.split("HEALTHCHECK")[0]

    def test_runtime_prepares_writable_data_directories(self) -> None:
        _, stages = _dockerfile_stages()
        runtime = stages["runtime"]

        for directory in (
            "/data/chroma",
            "/data/uploads",
            "/data/dlq",
            "/home/airag/.cache/huggingface",
        ):
            assert directory in runtime
        assert "/data/chroma/.keep" in runtime
        assert "/home/airag/.cache/huggingface/.keep" in runtime
        assert "chown -R airag:airag /app /data /home/airag" in runtime

    def test_runtime_exposes_port_and_healthcheck(self) -> None:
        _, stages = _dockerfile_stages()
        runtime = stages["runtime"]

        assert "EXPOSE 8000" in runtime
        assert "HEALTHCHECK" in runtime
        assert "/healthz" in runtime
        assert "urllib.request" in runtime
        assert "--interval=30s" in runtime
        assert "--start-period=30s" in runtime

    def test_json_command_instructions_are_valid(self) -> None:
        command_lines = [
            line.strip()
            for line in _read(DOCKERFILE).splitlines()
            if line.strip().startswith("CMD [")
        ]

        assert command_lines
        for line in command_lines:
            parsed = json.loads(line[line.index("[") :])
            assert isinstance(parsed, list)
            assert all(isinstance(part, str) for part in parsed)

    def test_runtime_command_uses_uvicorn_app_factory(self) -> None:
        _, stages = _dockerfile_stages()
        runtime = stages["runtime"]

        assert "uvicorn" in runtime
        assert "src.airag.api.main:app" in runtime
        assert "${PORT:-8000}" in runtime
        assert "--workers 1" in runtime
        assert "STOPSIGNAL SIGTERM" in runtime


class TestCompose:
    def test_declares_api_and_ollama_services_with_named_volumes(self) -> None:
        compose = _compose()

        assert compose["name"] == "airag"
        assert set(compose["services"]) == {"airag", "ollama"}
        assert {
            "chroma-data",
            "uploads-data",
            "dlq-data",
            "hf-cache",
            "ollama-data",
        } <= set(compose["volumes"])

    def test_api_builds_the_runtime_stage(self) -> None:
        build = _compose()["services"]["airag"]["build"]

        assert build["context"] == "."
        assert build["dockerfile"] == "Dockerfile"
        assert build["target"] == "runtime"

    def test_api_environment_is_container_ready(self) -> None:
        env = _compose()["services"]["airag"]["environment"]

        assert env["APP_ENV"] == "production"
        assert env["DEBUG"] == "false"
        assert env["API_KEY"] == "${API_KEY:?Set API_KEY in .env (see .env.example)}"
        assert env["HOST"] == "0.0.0.0"
        assert env["PORT"] == "8000"
        assert env["UPLOAD_DIR"] == "/data/uploads"
        assert env["CHROMA_PERSIST_DIR"] == "/data/chroma"
        assert env["DLQ_PATH"] == "/data/dlq/dlq.jsonl"
        assert env["EMBEDDING_DEVICE"] == "cpu"
        assert env["OLLAMA_BASE_URL"] == "http://ollama:11434"
        assert env["HF_HOME"] == "/home/airag/.cache/huggingface"

    def test_api_reads_optional_dotenv_without_requiring_it(self) -> None:
        env_file = _compose()["services"]["airag"]["env_file"]

        assert env_file == [{"path": ".env", "required": False}]

    def test_api_mounts_persistent_chroma_uploads_dlq_and_model_cache(self) -> None:
        mounts = _compose()["services"]["airag"]["volumes"]
        targets = {mount.split(":", 1)[1] for mount in mounts}

        assert {
            "/data/chroma",
            "/data/uploads",
            "/data/dlq",
            "/home/airag/.cache/huggingface",
        } <= targets
        assert any(mount.startswith("chroma-data:") for mount in mounts)

    def test_api_waits_for_healthy_ollama(self) -> None:
        depends_on = _compose()["services"]["airag"]["depends_on"]

        assert depends_on["ollama"]["condition"] == "service_healthy"

    def test_ollama_uses_persistent_volume_and_healthcheck(self) -> None:
        ollama = _compose()["services"]["ollama"]

        assert str(ollama["image"]).startswith("ollama/ollama:")
        assert "ollama-data:/root/.ollama" in ollama["volumes"]
        assert "ollama list" in " ".join(ollama["healthcheck"]["test"])

    def test_services_bind_to_localhost_only(self) -> None:
        services = _compose()["services"]

        for service in services.values():
            assert service["ports"]
            assert all(str(port).startswith("127.0.0.1:") for port in service["ports"])

    def test_api_and_ollama_host_port_variables_are_documented(self) -> None:
        services = _compose()["services"]

        assert "${AIRAG_HOST_PORT:-8000}:8000" in services["airag"]["ports"][0]
        assert "${OLLAMA_HOST_PORT:-11434}:11434" in services["ollama"]["ports"][0]

    def test_api_runs_with_restart_and_security_hardening(self) -> None:
        airag = _compose()["services"]["airag"]

        assert airag["init"] is True
        assert airag["restart"] == "unless-stopped"
        assert airag["security_opt"] == ["no-new-privileges:true"]
        assert airag["cap_drop"] == ["ALL"]
        assert airag["stop_grace_period"] == "30s"
        assert airag["healthcheck"]["start_period"] == "20s"
        assert "/healthz" in " ".join(airag["healthcheck"]["test"])

    def test_compose_requires_a_key_without_hardcoding_credentials(self) -> None:
        compose = _compose()
        environment = compose["services"]["airag"]["environment"]
        other_secrets = {"SECRET_KEY", "PASSWORD", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"}

        assert environment["API_KEY"].startswith("${API_KEY:?")
        assert not other_secrets & set(environment)
        text = _read(COMPOSE_FILE).lower()
        assert "secret_key:" not in text
        assert "password:" not in text
        assert not re.search(r'api_key:\s*"(?!\$\{)', text)


class TestDockerignore:
    def test_excludes_secrets_local_state_and_heavy_directories(self) -> None:
        patterns = {
            line.strip()
            for line in _read(DOCKERIGNORE).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }

        assert {
            ".git",
            ".env",
            ".venv/",
            "__pycache__/",
            ".pytest_cache/",
            ".coverage",
            "my_chroma_db/",
            "chroma_db/",
            "frontend/node_modules/",
            "models/",
            ".huggingface/",
        } <= patterns

    def test_keeps_templates_docs_and_tests_in_the_build_context(self) -> None:
        patterns = {
            line.strip()
            for line in _read(DOCKERIGNORE).splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }

        assert ".env.example" not in patterns
        assert "tests/" not in patterns
        assert "docs/" not in patterns
        assert "src/" not in patterns
        assert "config/" not in patterns


class TestDeploymentDocumentation:
    def test_env_example_documents_compose_overrides(self) -> None:
        text = _read(ENV_EXAMPLE)

        assert "AIRAG_HOST_PORT" in text
        assert "OLLAMA_HOST_PORT" in text
        assert "OLLAMA_IMAGE_TAG" in text
        assert "AIRAG_IMAGE_TAG" in text
        assert "TORCH_VERSION" in text
        assert "API_KEY" in text
        assert "RATE_LIMIT_REQUESTS" in text
        assert "RATE_LIMIT_WINDOW_SECONDS" in text

    def test_dev_requirements_pin_the_test_tooling(self) -> None:
        text = _read(REQUIREMENTS_DEV)

        assert "-r requirements.txt" in text
        assert re.search(r"^pytest==\S+$", text, re.MULTILINE)
        assert re.search(r"^pytest-asyncio==\S+$", text, re.MULTILINE)
        assert re.search(r"^pytest-cov==\S+$", text, re.MULTILINE)

    def test_deployment_guide_covers_stages_health_and_limitations(self) -> None:
        text = _read(DEPLOYMENT_DOC)

        for needle in (
            "builder",
            "test",
            "runtime",
            "--target test",
            "--target runtime",
            "docker compose up",
            "/healthz",
            "/readyz",
            "127.0.0.1",
            "UID/GID 10001",
            "11.2",
            "11.3",
            "11.4",
        ):
            assert needle in text

    def test_readme_links_the_deployment_guide(self) -> None:
        text = _read(ROOT / "README.md")

        assert "docs/DEPLOYMENT.md" in text
        assert "docker compose up" in text
