"""
LLM configuration for the Ollama client (step 7.1).

``OllamaConfig`` holds every setting the client needs and validates it eagerly,
so a bad URL or timeout fails at configuration time instead of on the first
request. ``OllamaConfig.from_settings`` mirrors ``IngestionConfig.from_settings``
(step 6.5): environment ``Settings`` are the first layer, and a config file or
explicit arguments override them.

``load_generation_config`` reads the generation section of a YAML/JSON file over
``base``. It accepts both a nested ``generation:`` mapping and flat
``ollama_*`` keys, so one operational file can carry both pipeline and
generation settings.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlparse

from src.airag.ingestion.config import read_config_file
from src.airag.ingestion.exceptions import ValidationError

VALID_MODES = ("generate", "chat")
DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:3b"
DEFAULT_TIMEOUT = 120.0


@dataclass(slots=True)
class OllamaConfig:
    """Validated Ollama client settings.

    Attributes:
        model: Ollama model tag, e.g. ``llama3.2:3b``.
        base_url: Ollama HTTP endpoint (``http://host:port``).
        temperature: Sampling temperature; ``0`` is deterministic.
        top_p: Nucleus sampling probability mass.
        num_predict: Optional cap on generated tokens (``None`` = model default).
        timeout: Per-request timeout in seconds.
        max_retries: Retries after the first failed request.
        retry_backoff: Base backoff in seconds, doubled after each retry.
        max_retry_backoff: Cap for a single backoff sleep, in seconds.
        mode: Default client mode, ``generate`` (completion) or ``chat``.
        keep_alive: Optional Ollama ``keep_alive`` value (e.g. ``"5m"``, ``-1``).
    """

    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    temperature: float = 0.1
    top_p: float = 0.9
    num_predict: int | None = None
    timeout: float = DEFAULT_TIMEOUT
    max_retries: int = 2
    retry_backoff: float = 0.5
    max_retry_backoff: float = 8.0
    mode: str = "generate"
    keep_alive: float | str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ``ValidationError`` when any setting is invalid."""
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValidationError("model must be a non-empty string")
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise ValidationError("base_url must be a non-empty URL string")
        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValidationError(
                f"base_url must be an http(s) URL, got {self.base_url!r}"
            )
        self._require_number("temperature", self.temperature)
        if not 0.0 <= float(self.temperature) <= 2.0:
            raise ValidationError("temperature must be between 0 and 2")
        self._require_number("top_p", self.top_p)
        if not 0.0 < float(self.top_p) <= 1.0:
            raise ValidationError("top_p must be greater than 0 and at most 1")
        if self.num_predict is not None and (
            isinstance(self.num_predict, bool)
            or not isinstance(self.num_predict, int)
            or self.num_predict <= 0
        ):
            raise ValidationError("num_predict must be a positive integer or null")
        self._require_number("timeout", self.timeout)
        if float(self.timeout) <= 0:
            raise ValidationError("timeout must be greater than zero")
        if (
            isinstance(self.max_retries, bool)
            or not isinstance(self.max_retries, int)
            or self.max_retries < 0
        ):
            raise ValidationError("max_retries must be a non-negative integer")
        self._require_number("retry_backoff", self.retry_backoff)
        if float(self.retry_backoff) < 0:
            raise ValidationError("retry_backoff must be non-negative")
        self._require_number("max_retry_backoff", self.max_retry_backoff)
        if float(self.max_retry_backoff) < 0:
            raise ValidationError("max_retry_backoff must be non-negative")
        if self.mode not in VALID_MODES:
            raise ValidationError(
                f"mode must be one of {', '.join(VALID_MODES)}, got {self.mode!r}"
            )
        if self.keep_alive is not None and (
            isinstance(self.keep_alive, bool)
            or not isinstance(self.keep_alive, (int, float, str))
        ):
            raise ValidationError("keep_alive must be a number, string or null")

    @staticmethod
    def _require_number(name: str, value: Any) -> None:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValidationError(f"{name} must be a number, got {value!r}")
        if not math.isfinite(float(value)):
            raise ValidationError(f"{name} must be finite")

    @classmethod
    def from_settings(cls, settings: Any | None = None) -> OllamaConfig:
        """Build generation defaults from application settings.

        Environment names map onto client fields here and nowhere else, so the
        ``.env`` contract and the client API cannot silently diverge.
        ``ollama_timeout`` is in seconds, as ``.env.example`` documents.
        """
        if settings is None:
            from src.airag.config import settings as app_settings

            settings = app_settings

        return cls(
            model=str(getattr(settings, "ollama_model", DEFAULT_MODEL)),
            base_url=str(getattr(settings, "ollama_base_url", DEFAULT_BASE_URL)),
            temperature=float(getattr(settings, "ollama_temperature", 0.1)),
            top_p=float(getattr(settings, "ollama_top_p", 0.9)),
            num_predict=getattr(settings, "ollama_num_predict", None),
            timeout=float(getattr(settings, "ollama_timeout", DEFAULT_TIMEOUT)),
            max_retries=int(getattr(settings, "ollama_max_retries", 2)),
            retry_backoff=float(getattr(settings, "ollama_retry_backoff", 0.5)),
            max_retry_backoff=float(
                getattr(settings, "ollama_max_retry_backoff", 8.0)
            ),
            mode=str(getattr(settings, "ollama_mode", "generate")),
            keep_alive=getattr(settings, "ollama_keep_alive", None),
        )

    @classmethod
    def from_mapping(
        cls, data: Any, base: OllamaConfig | None = None
    ) -> OllamaConfig:
        """Build a config from a mapping over ``base`` (step 7.1 layering).

        Accepts a nested ``generation`` mapping, flat ``ollama_*`` keys or plain
        field names. Nested values win over flat ones and ``data`` wins over
        ``base``. Unknown keys raise ``ValidationError`` so typos are loud.
        ``None`` values keep the base value, which is how ``null`` in YAML
        means "unset".
        """
        base_config = base if base is not None else cls()
        if data is None:
            return base_config
        if not isinstance(data, dict):
            raise ValidationError("Generation config must be a mapping")

        values = base_config.to_dict()

        # Flat keys first, then the nested section: ``generation:`` is the
        # canonical layout and must win over convenience ``ollama_*`` aliases.
        for key, value in data.items():
            if key == "generation":
                continue
            if key.startswith("ollama_"):
                values[key[len("ollama_"):]] = value
            elif key in values:
                values[key] = value

        nested = data.get("generation")
        if nested is not None:
            if not isinstance(nested, dict):
                raise ValidationError("generation config section must be a mapping")
            values.update(_without_none(nested))

        try:
            return cls(**_without_none(values))
        except TypeError as e:
            raise ValidationError(f"Unknown generation config key: {e}") from e

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict, e.g. for JSON output or round-trip tests."""
        return asdict(self)


def _without_none(values: dict[str, Any]) -> dict[str, Any]:
    """Drop ``None`` entries so a YAML ``null`` keeps the base/default value."""
    return {key: value for key, value in values.items() if value is not None}


def load_generation_config(
    path: str | Any | None = None, *, base: OllamaConfig | None = None
) -> OllamaConfig:
    """Load generation settings from a YAML/JSON file over ``base``.

    The file may also carry ingestion keys; they are ignored here and
    validated by ``IngestionConfig``. See ``OllamaConfig.from_mapping`` for the
    accepted layouts.
    """
    if isinstance(path, OllamaConfig):
        return path
    if path is None:
        return base if base is not None else OllamaConfig()
    return OllamaConfig.from_mapping(read_config_file(path), base)


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DEFAULT_TIMEOUT",
    "OllamaConfig",
    "VALID_MODES",
    "load_generation_config",
]
