"""
Query preprocessing for retrieval (step 6.3).

Whitespace normalization, optional lowercase/expansion and an optional token
length guard. The tokenizer is injectable; when omitted, ``tiktoken``'s
``cl100k_base`` encoding is loaded lazily only if a token limit is configured.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.airag.ingestion.exceptions import ValidationError

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class QueryPreprocessor:
    """Normalize and optionally shorten a query before embedding it.

    Attributes:
        collapse_whitespace: Collapse runs of whitespace to a single space.
        lowercase: Lowercase the query before expansion.
        expansion_map: Term/phrase replacements applied with word boundaries.
        max_tokens: Optional hard cap; ``None`` disables token truncation.
        tokenizer: Optional object exposing ``encode(text)`` and ``decode(tokens)``.
    """

    collapse_whitespace: bool = True
    lowercase: bool = False
    expansion_map: dict[str, str] = field(default_factory=dict)
    max_tokens: int | None = None
    tokenizer: Any | None = None

    def __post_init__(self) -> None:
        if self.max_tokens is not None and (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens <= 0
        ):
            raise ValidationError("max_tokens must be a positive integer or None")
        for source, target in self.expansion_map.items():
            if not isinstance(source, str) or not isinstance(target, str):
                raise ValidationError("expansion_map keys and values must be strings")

    def normalize(self, query: str) -> str:
        """Validate, trim, normalize whitespace and expand known terms."""
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("query must be a non-empty string")
        text = query.strip()
        if self.collapse_whitespace:
            text = _WHITESPACE_RE.sub(" ", text)
        if self.lowercase:
            text = text.lower()
        for source, target in sorted(
            self.expansion_map.items(), key=lambda item: len(item[0]), reverse=True
        ):
            pattern = re.compile(
                r"(?<!\w)" + re.escape(source) + r"(?!\w)", re.IGNORECASE
            )
            text = pattern.sub(target, text)
        return text

    def _tokenizer(self) -> Any:
        if self.tokenizer is not None:
            return self.tokenizer
        try:
            import tiktoken
        except ImportError as e:
            raise ValidationError(
                "tiktoken is required for query token limiting"
            ) from e
        return tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, query: str) -> int:
        """Count tokens in the normalized query."""
        return len(self._tokenizer().encode(self.normalize(query)))

    def preprocess(self, query: str) -> str:
        """Return the normalized query, truncated to ``max_tokens`` when set."""
        text = self.normalize(query)
        if self.max_tokens is None:
            return text
        tokenizer = self._tokenizer()
        tokens = tokenizer.encode(text)
        if len(tokens) <= self.max_tokens:
            return text
        return str(tokenizer.decode(tokens[: self.max_tokens])).strip()


__all__ = ["QueryPreprocessor"]
