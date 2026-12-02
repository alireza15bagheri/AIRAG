"""
Unit tests for LLM configuration (step 7.1).

Covers ``OllamaConfig`` defaults/validation, the env-to-config bridge, YAML/JSON
layering (nested ``generation:`` and flat ``ollama_*`` keys) and the sample
``config/ingestion.yaml``. Everything is offline; the optional live smoke test
is skipped unless ``AIRAG_LIVE_OLLAMA=1`` is set.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.airag.generation import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT,
    OllamaConfig,
    load_generation_config,
)
from src.airag.ingestion.exceptions import ValidationError


class TestDefaults:
    def test_client_defaults(self) -> None:
        config = OllamaConfig()

        assert config.model == DEFAULT_MODEL
        assert config.base_url == DEFAULT_BASE_URL
        assert config.temperature == 0.1
        assert config.top_p == 0.9
        assert config.num_predict is None
        assert config.timeout == DEFAULT_TIMEOUT
        assert config.max_retries == 2
        assert config.retry_backoff == 0.5
        assert config.max_retry_backoff == 8.0
        assert config.mode == "generate"
        assert config.keep_alive is None

    def test_to_dict_round_trip(self) -> None:
        config = OllamaConfig(model="phi3:mini", timeout=30.0, max_retries=0)

        rebuilt = OllamaConfig(**config.to_dict())

        assert rebuilt == config


class TestValidation:
    @pytest.mark.parametrize(
        ("values", "message"),
        [
            ({"model": ""}, "model must be a non-empty string"),
            ({"model": "   "}, "model must be a non-empty string"),
            ({"model": 7}, "model must be a non-empty string"),
            ({"base_url": ""}, "base_url must be a non-empty URL"),
            ({"base_url": "localhost:11434"}, "base_url must be an http"),
            ({"base_url": "ftp://host"}, "base_url must be an http"),
            ({"temperature": "hot"}, "temperature must be a number"),
            ({"temperature": float("inf")}, "temperature must be finite"),
            ({"temperature": -0.1}, "temperature must be between 0 and 2"),
            ({"temperature": 2.5}, "temperature must be between 0 and 2"),
            ({"top_p": True}, "top_p must be a number"),
            ({"top_p": 0.0}, "top_p must be greater than 0"),
            ({"top_p": 1.5}, "top_p must be greater than 0"),
            ({"num_predict": 0}, "num_predict must be a positive integer"),
            ({"num_predict": 2.5}, "num_predict must be a positive integer"),
            ({"timeout": 0}, "timeout must be greater than zero"),
            ({"timeout": "long"}, "timeout must be a number"),
            ({"timeout": float("nan")}, "timeout must be finite"),
            ({"max_retries": -1}, "max_retries must be a non-negative"),
            ({"max_retries": 1.5}, "max_retries must be a non-negative"),
            ({"retry_backoff": -0.5}, "retry_backoff must be non-negative"),
            ({"retry_backoff": "fast"}, "retry_backoff must be a number"),
            ({"max_retry_backoff": -1}, "max_retry_backoff must be non-negative"),
            ({"max_retry_backoff": object()}, "max_retry_backoff must be a number"),
            ({"mode": "complete"}, "mode must be one of generate, chat"),
            ({"keep_alive": True}, "keep_alive must be a number, string or null"),
        ],
    )
    def test_invalid_values(self, values: dict[str, Any], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            OllamaConfig(**values)

    @pytest.mark.parametrize(
        "values",
        [
            {"temperature": 0.0},
            {"temperature": 2.0},
            {"top_p": 1.0},
            {"top_p": 0.01},
            {"num_predict": 1},
            {"timeout": 0.5},
            {"max_retries": 0},
            {"retry_backoff": 0.0},
            {"mode": "chat"},
            {"keep_alive": "5m"},
            {"keep_alive": -1},
            {"keep_alive": 300.0},
            {"base_url": "https://ollama.internal:443"},
        ],
    )
    def test_valid_edge_values(self, values: dict[str, Any]) -> None:
        config = OllamaConfig(**values)
        assert config.to_dict()

    def test_validate_can_be_called_directly(self) -> None:
        config = OllamaConfig()
        config.model = "changed"
        config.validate()
        assert config.model == "changed"

        config.mode = "nope"
        with pytest.raises(ValidationError, match="mode"):
            config.validate()


class TestFromSettings:
    def test_maps_environment_names(self) -> None:
        settings = SimpleNamespace(
            ollama_model="phi3:mini",
            ollama_base_url="http://gpu-box:11434",
            ollama_temperature=0.0,
            ollama_top_p=0.8,
            ollama_num_predict=256,
            ollama_timeout=45.0,
            ollama_max_retries=4,
            ollama_retry_backoff=0.25,
            ollama_max_retry_backoff=2.0,
            ollama_mode="chat",
            ollama_keep_alive="10m",
        )

        config = OllamaConfig.from_settings(settings)

        assert config.model == "phi3:mini"
        assert config.base_url == "http://gpu-box:11434"
        assert config.temperature == 0.0
        assert config.top_p == 0.8
        assert config.num_predict == 256
        assert config.timeout == 45.0
        assert config.max_retries == 4
        assert config.retry_backoff == 0.25
        assert config.max_retry_backoff == 2.0
        assert config.mode == "chat"
        assert config.keep_alive == "10m"

    def test_missing_attributes_use_defaults(self) -> None:
        config = OllamaConfig.from_settings(SimpleNamespace())

        assert config.model == DEFAULT_MODEL
        assert config.base_url == DEFAULT_BASE_URL
        assert config.timeout == DEFAULT_TIMEOUT
        assert config.mode == "generate"

    def test_default_uses_application_settings(self) -> None:
        config = OllamaConfig.from_settings()

        assert isinstance(config, OllamaConfig)
        assert config.timeout > 0

    def test_application_settings_are_loadable(self) -> None:
        from src.airag.config import settings

        config = OllamaConfig.from_settings(settings)

        assert config.model == settings.ollama_model
        assert config.base_url == settings.ollama_base_url

    def test_application_settings_expose_every_client_field(self) -> None:
        from src.airag.config import Settings

        settings = Settings(_env_file=None)
        config = OllamaConfig.from_settings(settings)

        assert config.model == settings.ollama_model
        assert config.base_url == settings.ollama_base_url
        assert config.temperature == settings.ollama_temperature
        assert config.top_p == settings.ollama_top_p
        assert config.num_predict == settings.ollama_num_predict
        assert config.timeout == settings.ollama_timeout
        assert config.max_retries == settings.ollama_max_retries
        assert config.retry_backoff == settings.ollama_retry_backoff
        assert config.max_retry_backoff == settings.ollama_max_retry_backoff
        assert config.mode == settings.ollama_mode
        assert config.keep_alive == settings.ollama_keep_alive

    def test_environment_overrides_reach_the_client_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.airag.config import Settings

        monkeypatch.setenv("OLLAMA_TIMEOUT", "42.5")
        monkeypatch.setenv("OLLAMA_MAX_RETRIES", "0")
        monkeypatch.setenv("OLLAMA_MODE", "chat")
        monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "5m")

        config = OllamaConfig.from_settings(Settings(_env_file=None))

        assert config.timeout == 42.5
        assert config.max_retries == 0
        assert config.mode == "chat"
        assert config.keep_alive == "5m"


class TestLoadGenerationConfig:
    def test_none_returns_base(self) -> None:
        base = OllamaConfig(model="base-model")

        assert load_generation_config(None, base=base) is base

    def test_from_mapping_none_returns_base(self) -> None:
        base = OllamaConfig(model="base-model")

        assert OllamaConfig.from_mapping(None, base=base) is base

    def test_from_mapping_none_without_base_uses_defaults(self) -> None:
        assert OllamaConfig.from_mapping(None).model == DEFAULT_MODEL

    @pytest.mark.parametrize("data", [["model"], "model", 5])
    def test_from_mapping_requires_mapping(self, data: Any) -> None:
        with pytest.raises(ValidationError, match="Generation config must be a mapping"):
            OllamaConfig.from_mapping(data)

    def test_from_mapping_applies_overrides(self) -> None:
        base = OllamaConfig(model="base", timeout=10.0)

        config = OllamaConfig.from_mapping({"generation": {"timeout": 20}}, base=base)

        assert config.timeout == 20.0
        assert config.model == "base"

    def test_none_without_base_returns_defaults(self) -> None:
        assert load_generation_config(None).model == DEFAULT_MODEL

    def test_config_object_is_returned_as_is(self) -> None:
        config = OllamaConfig(model="passed")

        assert load_generation_config(config) is config

    def test_nested_generation_section(self, tmp_path: Path) -> None:
        path = tmp_path / "gen.yaml"
        path.write_text(
            "generation:\n"
            "  model: nested-model\n"
            "  timeout: 15\n"
            "  max_retries: 1\n",
            encoding="utf-8",
        )

        config = load_generation_config(path)

        assert config.model == "nested-model"
        assert config.timeout == 15.0
        assert config.max_retries == 1

    def test_flat_ollama_keys(self, tmp_path: Path) -> None:
        path = tmp_path / "gen.yaml"
        path.write_text(
            "ollama_model: flat-model\nollama_temperature: 0.3\n",
            encoding="utf-8",
        )

        config = load_generation_config(path)

        assert config.model == "flat-model"
        assert config.temperature == 0.3

    def test_flat_field_names(self, tmp_path: Path) -> None:
        path = tmp_path / "gen.json"
        path.write_text('{"model": "json-model", "top_p": 0.7}', encoding="utf-8")

        config = load_generation_config(path)

        assert config.model == "json-model"
        assert config.top_p == 0.7

    def test_nested_wins_over_flat(self, tmp_path: Path) -> None:
        path = tmp_path / "gen.yaml"
        path.write_text(
            "model: flat\nollama_model: flat_env_prefix\ngeneration:\n  model: nested\n",
            encoding="utf-8",
        )

        assert load_generation_config(path).model == "nested"

    def test_file_overrides_base(self, tmp_path: Path) -> None:
        path = tmp_path / "gen.yaml"
        path.write_text("generation:\n  timeout: 7\n", encoding="utf-8")
        base = OllamaConfig(model="keep-me", timeout=99.0, max_retries=5)

        config = load_generation_config(path, base=base)

        assert config.timeout == 7.0
        assert config.model == "keep-me"
        assert config.max_retries == 5

    def test_unrelated_ingestion_keys_are_ignored(self, tmp_path: Path) -> None:
        path = tmp_path / "mixed.yaml"
        path.write_text(
            "chunker: fixed\ngeneration:\n  model: mixed-model\n",
            encoding="utf-8",
        )

        assert load_generation_config(path).model == "mixed-model"

    def test_nested_section_must_be_mapping(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("generation: [1, 2]\n", encoding="utf-8")

        with pytest.raises(ValidationError, match="generation config section"):
            load_generation_config(path)

    def test_unknown_nested_key_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("generation:\n  modle: typo\n", encoding="utf-8")

        with pytest.raises(ValidationError, match="Unknown generation config key"):
            load_generation_config(path)

    def test_missing_file_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="Config file not found"):
            load_generation_config(tmp_path / "nope.yaml")

    def test_non_mapping_root_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "list.yaml"
        path.write_text("- a\n- b\n", encoding="utf-8")

        with pytest.raises(ValidationError, match="Config root must be a mapping"):
            load_generation_config(path)

    def test_invalid_file_value_is_validated(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("generation:\n  timeout: 0\n", encoding="utf-8")

        with pytest.raises(ValidationError, match="timeout must be greater than zero"):
            load_generation_config(path)

    def test_empty_file_keeps_base(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.yaml"
        path.write_text("\n", encoding="utf-8")

        assert load_generation_config(path).model == DEFAULT_MODEL


class TestSampleConfig:
    def test_sample_yaml_contains_generation_defaults(self) -> None:
        config = load_generation_config(Path("config/ingestion.yaml"))

        assert config.model == "llama3.2:3b"
        assert config.timeout == 120.0
        assert config.max_retries == 2
        assert config.mode == "generate"

    def test_sample_yaml_keeps_ingestion_readable(self) -> None:
        from src.airag.ingestion.config import load_config

        ingestion = load_config(Path("config/ingestion.yaml"))

        assert ingestion.chunker == "fixed"
        assert ingestion.retrieval_top_k == 5


@pytest.mark.skipif(
    os.environ.get("AIRAG_LIVE_OLLAMA") != "1",
    reason="set AIRAG_LIVE_OLLAMA=1 to run a real Ollama round-trip",
)
class TestLiveOllamaSmoke:
    async def test_real_generate_round_trip(self) -> None:
        from src.airag.generation import OllamaClient

        client = OllamaClient(OllamaConfig(max_retries=0, timeout=60.0))

        result = await client.generate("Reply with the single word: pong")

        assert result.text.strip()
        assert result.model
