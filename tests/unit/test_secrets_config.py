"""Unit tests for startup configuration and secret hygiene (step 11.2).

The tests are deterministic and model-free: they parse the committed
configuration template, construct ``Settings`` directly and inspect the ignore
rules. No ``.env`` file, model, Ollama instance or Docker daemon is required.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError as PydanticValidationError

from src.airag.config import Settings

ROOT = Path(__file__).resolve().parents[2]
ENV_EXAMPLE = ROOT / ".env.example"
GITIGNORE = ROOT / ".gitignore"
DOCKERIGNORE = ROOT / ".dockerignore"
DEPLOYMENT_DOC = ROOT / "docs" / "DEPLOYMENT.md"

ENV_KEY_RE = re.compile(r"^\s*#?\s*([A-Z][A-Z0-9_]*)=")
SENSITIVE_NAME_RE = re.compile(
    r"(?:^|_)(?:API_KEY|SECRET|SECRET_KEY|PASSWORD|TOKEN|PRIVATE_KEY|ACCESS_KEY)(?:$|_)",
    re.IGNORECASE,
)
SECRET_VALUE_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _env_keys() -> set[str]:
    return {
        match.group(1)
        for line in _read(ENV_EXAMPLE).splitlines()
        if (match := ENV_KEY_RE.match(line))
    }


def _patterns(path: Path) -> list[str]:
    return [
        line.strip()
        for line in _read(path).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove process variables that could override a test dotenv file."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


class TestEnvExample:
    def test_documents_every_settings_field(self) -> None:
        missing = {name.upper() for name in Settings.model_fields} - _env_keys()

        assert not missing

    def test_loads_as_valid_settings(
        self, clean_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = Settings(_env_file=ENV_EXAMPLE)

        assert settings.app_env == "development"
        assert settings.allowed_extensions == ["pdf", "docx", "md", "txt"]
        assert settings.chunk_strategy == "sentence_aware"
        assert settings.retrieval_strategy == "dense"
        assert settings.ollama_base_url == "http://localhost:11434"
        assert settings.api_key is None
        assert settings.rate_limit_enabled is True
        assert settings.rate_limit_requests == 120
        assert settings.rate_limit_window_seconds == 60
        assert settings.embedding_batch_size == 32
        assert settings.embedding_cache_size == 1024

    def test_has_no_uncommented_secret_values(self) -> None:
        for line in _read(ENV_EXAMPLE).splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            name, _, value = stripped.partition("=")
            if SENSITIVE_NAME_RE.search(name):
                assert not value.strip(), f"{name} must stay empty unless supplied locally"

    def test_contains_no_high_confidence_secret_tokens(self) -> None:
        text = _read(ENV_EXAMPLE)

        for pattern in SECRET_VALUE_PATTERNS:
            assert not pattern.search(text), f"secret-like token found: {pattern.pattern}"


class TestSecretHygiene:
    def test_gitignore_excludes_all_dotenv_files_but_the_template(self) -> None:
        patterns = _patterns(GITIGNORE)

        assert ".env" in patterns
        assert ".env.*" in patterns
        assert "!.env.example" in patterns
        assert patterns.index("!.env.example") > patterns.index(".env.*")

    def test_dockerignore_excludes_all_dotenv_files_but_the_template(self) -> None:
        patterns = _patterns(DOCKERIGNORE)

        assert ".env" in patterns
        assert ".env.*" in patterns
        assert "!.env.example" in patterns
        assert patterns.index("!.env.example") > patterns.index(".env.*")

    def test_deployment_guide_documents_secret_rotation(self) -> None:
        text = _read(DEPLOYMENT_DOC)

        for needle in (
            "Secrets and rotation",
            "rotate",
            ".env",
            ".gitignore",
            "API_KEY",
        ):
            assert needle in text


class TestStartupValidation:
    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"app_name": "   "}, "app_name"),
            ({"app_env": "prod"}, "app_env"),
            ({"app_env": "production", "debug": True}, "debug"),
            ({"log_level": "verbose"}, "log_level"),
            ({"port": 0}, "port"),
            ({"port": 70000}, "port"),
            ({"port": True}, "port"),
            ({"max_file_size_mb": 0}, "max_file_size_mb"),
            ({"max_file_size_mb": True}, "max_file_size_mb"),
            ({"allowed_extensions": []}, "allowed_extensions"),
            ({"allowed_extensions": ["pdf", ""]}, "allowed_extensions"),
            ({"chunk_size": 50, "chunk_overlap": 50}, "chunk_overlap"),
            (
                {
                    "chunk_strategy": "parent_child",
                    "chunk_size": 2000,
                    "parent_chunk_size": 2000,
                },
                "parent_chunk_size",
            ),
            ({"embedding_batch_size": 0}, "embedding_batch_size"),
            ({"embedding_cache_size": -1}, "embedding_cache_size"),
            ({"embedding_cache_size": True}, "embedding_cache_size"),
            ({"embedding_max_retries": -1}, "embedding_max_retries"),
            ({"embedding_retry_backoff": -0.1}, "embedding_retry_backoff"),
            (
                {"embedding_max_retry_backoff": float("inf")},
                "embedding_max_retry_backoff",
            ),
            ({"retrieval_strategy": "sparse"}, "retrieval_strategy"),
            ({"hybrid_dense_weight": 0, "hybrid_sparse_weight": 0}, "weight"),
            ({"chroma_distance_function": "dot"}, "chroma_distance_function"),
            ({"similarity_threshold": 1.5}, "similarity_threshold"),
            ({"max_query_tokens": 0}, "max_query_tokens"),
            ({"query_expansion": {"faq": ""}}, "query_expansion"),
            ({"query_rewrites": {"faq": []}}, "query_rewrites"),
            ({"ollama_base_url": "localhost:11434"}, "ollama_base_url"),
            ({"ollama_mode": "complete"}, "ollama_mode"),
            ({"ollama_temperature": 2.5}, "ollama_temperature"),
            ({"ollama_top_p": 0}, "ollama_top_p"),
            ({"ollama_timeout": 0}, "ollama_timeout"),
            ({"ollama_keep_alive": ""}, "ollama_keep_alive"),
            ({"api_key": ""}, "api_key"),
            ({"api_key": "   "}, "api_key"),
            ({"api_key": "bad key"}, "api_key"),
            ({"api_key": 123}, "api_key"),
            ({"rate_limit_requests": 0}, "rate_limit_requests"),
            ({"rate_limit_window_seconds": 0}, "rate_limit_window_seconds"),
            ({"rate_limit_enabled": "maybe"}, "rate_limit_enabled"),
        ],
    )
    def test_rejects_invalid_values(
        self, overrides: dict[str, object], message: str
    ) -> None:
        with pytest.raises(PydanticValidationError, match=message):
            Settings(_env_file=None, **overrides)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"app_env": "production", "debug": False, "api_key": "x" * 16},
            {"chunk_overlap": 0},
            {"similarity_threshold": 0.0},
            {"similarity_threshold": 1.0},
            {"max_query_tokens": 1},
            {"retrieval_strategy": "hybrid"},
            {
                "chunk_strategy": "parent_child",
                "chunk_size": 500,
                "parent_chunk_size": 501,
            },
            {"ollama_temperature": 0.0},
            {"ollama_temperature": 2.0},
            {"ollama_top_p": 1.0},
            {"ollama_keep_alive": 5},
            {"ollama_keep_alive": "5m"},
        ],
    )
    def test_accepts_valid_edge_values(self, overrides: dict[str, object]) -> None:
        settings = Settings(_env_file=None, **overrides)

        assert settings.app_name

    def test_normalizes_choices_and_extensions(self) -> None:
        settings = Settings(
            _env_file=None,
            app_env="PRODUCTION",
            debug=False,
            log_level="debug",
            chunk_strategy="SENTENCE_AWARE",
            retrieval_strategy="HYBRID",
            chroma_distance_function="COSINE",
            ollama_mode="CHAT",
            embedding_device="CUDA",
            allowed_extensions="pdf, .MD ,txt",
            api_key="  production-key-1234567890  ",
        )

        assert settings.app_env == "production"
        assert settings.api_key == "production-key-1234567890"
        assert settings.log_level == "DEBUG"
        assert settings.chunk_strategy == "sentence_aware"
        assert settings.retrieval_strategy == "hybrid"
        assert settings.chroma_distance_function == "cosine"
        assert settings.ollama_mode == "chat"
        assert settings.embedding_device == "cuda"
        assert settings.allowed_extensions == ["pdf", "md", "txt"]

    def test_allowed_extensions_accepts_a_json_array_string(self) -> None:
        settings = Settings(
            _env_file=None,
            allowed_extensions='["PDF", "docx"]',
        )

        assert settings.allowed_extensions == ["pdf", "docx"]

    def test_allowed_extensions_accepts_comma_separated_dotenv(
        self, tmp_path: Path, clean_env: None
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("ALLOWED_EXTENSIONS=pdf, .DOCX ,md\n", encoding="utf-8")

        settings = Settings(_env_file=env_file)

        assert settings.allowed_extensions == ["pdf", "docx", "md"]

    def test_invalid_dotenv_fails_at_startup(
        self, tmp_path: Path, clean_env: None
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("PORT=not-a-port\n", encoding="utf-8")

        with pytest.raises(PydanticValidationError, match="port"):
            Settings(_env_file=env_file)

    def test_production_dotenv_requires_debug_false(
        self, tmp_path: Path, clean_env: None
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("APP_ENV=production\nDEBUG=true\n", encoding="utf-8")

        with pytest.raises(PydanticValidationError, match="debug"):
            Settings(_env_file=env_file)

    def test_production_requires_api_key(self) -> None:
        with pytest.raises(PydanticValidationError, match="api_key is required"):
            Settings(_env_file=None, app_env="production", debug=False)

    def test_production_rejects_short_api_key(self) -> None:
        with pytest.raises(PydanticValidationError, match="at least 16"):
            Settings(
                _env_file=None,
                app_env="production",
                debug=False,
                api_key="too-short",
            )

    def test_production_accepts_a_full_api_key(self) -> None:
        settings = Settings(
            _env_file=None,
            app_env="production",
            debug=False,
            api_key="x" * 16,
        )

        assert settings.api_key == "x" * 16
        assert settings.app_env == "production"
