"""
Context assembly for grounded generation (step 7.3).

``ContextAssembler`` turns ranked ``RetrievalResult`` objects into one
citation-ready context block:

    * duplicates are removed by chunk ID and by normalized text, keeping the
      highest-ranked occurrence;
    * each entry is headed by its canonical ``[source, page]`` citation;
    * the rendered block is kept within a token budget;
    * an entry that would overflow the budget is truncated instead of silently
      dropping the best-ranked chunk;
    * the tokenizer is injectable and loaded lazily, so an empty result list or
      tests never need ``tiktoken``.

The assembler does not know about prompts or the LLM client; ``PromptTemplates``
inserts the returned ``AssembledContext.text`` into the user prompt (7.2/7.5).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Final

from src.airag.generation.prompts import Citation
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import RetrievalResult

DEFAULT_MAX_CONTEXT_TOKENS: Final = 4000
DEFAULT_SEPARATOR: Final = "\n\n"

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class ContextEntry:
    """One assembled context chunk with its citation.

    Attributes:
        chunk_id: Stable retrieval/vector-store ID.
        citation: Source/page citation printed above the text.
        text: Chunk text included in the context block.
        score: Retrieval similarity score.
        truncated: Whether the text was shortened to fit the token budget.
    """

    chunk_id: str
    citation: Citation
    text: str
    score: float
    truncated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.chunk_id, str) or not self.chunk_id.strip():
            raise ValidationError("context entry chunk_id must be a non-empty string")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValidationError("context entry text must be a non-empty string")
        object.__setattr__(self, "text", self.text.strip())

    def render(self) -> str:
        """Render the citation header followed by the chunk text."""
        return f"{self.citation.format()}\n{self.text}"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view for the future API layer."""
        return {
            "chunk_id": self.chunk_id,
            "citation": self.citation.to_dict(),
            "text": self.text,
            "score": self.score,
            "truncated": self.truncated,
        }


@dataclass(frozen=True, slots=True)
class AssembledContext:
    """The rendered context block plus assembly statistics.

    Attributes:
        text: Citation-ready context block; empty when nothing was included.
        entries: Included chunks in original ranking order.
        token_count: Tokens in ``text`` as counted by the assembler's tokenizer.
        total_results: Number of retrieval results supplied.
        duplicate_count: Results removed as duplicate IDs/text.
        dropped_count: Non-duplicate results that did not fit the budget.
        truncated: Whether any included chunk was shortened.
    """

    text: str = ""
    entries: tuple[ContextEntry, ...] = ()
    token_count: int = 0
    total_results: int = 0
    duplicate_count: int = 0
    dropped_count: int = 0
    truncated: bool = False

    @property
    def is_empty(self) -> bool:
        """Whether no chunk fitted the context budget."""
        return not self.entries

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view for the future API layer."""
        return {
            "text": self.text,
            "entries": [entry.to_dict() for entry in self.entries],
            "entry_count": len(self.entries),
            "token_count": self.token_count,
            "total_results": self.total_results,
            "duplicate_count": self.duplicate_count,
            "dropped_count": self.dropped_count,
            "truncated": self.truncated,
        }


@dataclass(slots=True)
class ContextAssembler:
    """Build a deduplicated, token-budgeted context block.

    Attributes:
        max_tokens: Hard token budget for the rendered block.
        separator: String between entries (default: one blank line).
        tokenizer: Optional object exposing ``encode(text)`` and ``decode(tokens)``.
            ``decode`` is only needed when a chunk must be truncated. When
            omitted, ``tiktoken``'s ``cl100k_base`` encoding is loaded lazily.
    """

    max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    separator: str = DEFAULT_SEPARATOR
    tokenizer: Any | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens <= 0
        ):
            raise ValidationError("max_tokens must be a positive integer")
        if not isinstance(self.separator, str):
            raise ValidationError("separator must be a string")

    @classmethod
    def from_settings(cls, settings: Any | None = None) -> ContextAssembler:
        """Build an assembler from the application ``max_context_tokens``."""
        if settings is None:
            from src.airag.config import settings as app_settings

            settings = app_settings
        return cls(
            max_tokens=int(getattr(settings, "max_context_tokens", DEFAULT_MAX_CONTEXT_TOKENS))
        )

    def count_tokens(self, text: str) -> int:
        """Count tokens in ``text`` with the configured/lazy tokenizer."""
        return len(self._get_tokenizer().encode(text))

    def assemble(self, results: Iterable[RetrievalResult]) -> AssembledContext:
        """Deduplicate, rank-preserve and budget ``results`` into one block."""
        candidates = _coerce_results(results)
        total_results = len(candidates)

        deduplicated: list[RetrievalResult] = []
        seen_ids: set[str] = set()
        seen_text: set[str] = set()
        duplicate_count = 0
        for result in candidates:
            text_key = _normalize_text(result.text)
            if result.chunk_id in seen_ids or text_key in seen_text:
                duplicate_count += 1
                continue
            seen_ids.add(result.chunk_id)
            seen_text.add(text_key)
            deduplicated.append(result)

        if not deduplicated:
            return AssembledContext(
                total_results=total_results,
                duplicate_count=duplicate_count,
            )

        tokenizer = self._get_tokenizer()
        entries: list[ContextEntry] = []
        text = ""
        token_count = 0
        dropped_count = 0
        truncated = False

        for position, result in enumerate(deduplicated):
            entry = _make_entry(result)
            if entry is None:
                dropped_count += 1
                continue

            rendered = entry.render()
            prefix = self.separator if entries else ""
            candidate_text = f"{text}{prefix}{rendered}"
            candidate_tokens = _count(tokenizer, candidate_text)
            if candidate_tokens <= self.max_tokens:
                entries.append(entry)
                text = candidate_text
                token_count = candidate_tokens
                continue

            # The full entry does not fit. Keep as much of the best-ranked
            # chunk as the remaining budget allows, then stop: later chunks are
            # lower-ranked and would only follow truncated text.
            header_prefix = f"{text}{prefix}{entry.citation.format()}\n"
            if _count(tokenizer, header_prefix) < self.max_tokens:
                body = self._truncate_to_fit(tokenizer, header_prefix, entry.text)
                if body:
                    final_text = f"{header_prefix}{body}"
                    entries.append(
                        ContextEntry(
                            chunk_id=entry.chunk_id,
                            citation=entry.citation,
                            text=body,
                            score=entry.score,
                            truncated=body != entry.text,
                        )
                    )
                    text = final_text
                    token_count = _count(tokenizer, final_text)
                    truncated = body != entry.text
                    dropped_count += len(deduplicated) - position - 1
                    break

            dropped_count += 1

        return AssembledContext(
            text=text,
            entries=tuple(entries),
            token_count=token_count,
            total_results=total_results,
            duplicate_count=duplicate_count,
            dropped_count=dropped_count,
            truncated=truncated,
        )

    def _truncate_to_fit(self, tokenizer: Any, prefix: str, text: str) -> str:
        """Return the longest token-prefix of ``text`` that fits with ``prefix``."""
        token_ids = list(tokenizer.encode(text))
        while token_ids:
            body = str(tokenizer.decode(token_ids)).strip()
            if not body:
                token_ids = token_ids[:-1]
                continue
            candidate = f"{prefix}{body}"
            candidate_tokens = _count(tokenizer, candidate)
            if candidate_tokens <= self.max_tokens:
                return body
            excess = candidate_tokens - self.max_tokens
            token_ids = token_ids[: len(token_ids) - max(1, excess)]
        return ""

    def _get_tokenizer(self) -> Any:
        if self.tokenizer is not None:
            return self.tokenizer
        try:
            import tiktoken
        except ImportError as e:
            raise ValidationError("tiktoken is required for context token budgeting") from e
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        return self.tokenizer


def assemble_context(
    results: Iterable[RetrievalResult],
    *,
    max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    tokenizer: Any | None = None,
) -> AssembledContext:
    """Convenience wrapper around ``ContextAssembler.assemble``."""
    return ContextAssembler(max_tokens=max_tokens, tokenizer=tokenizer).assemble(results)


def _coerce_results(results: Iterable[RetrievalResult]) -> list[RetrievalResult]:
    if results is None or isinstance(results, (str, bytes)):
        raise ValidationError("results must be an iterable of RetrievalResult")
    try:
        items = list(results)
    except TypeError as e:
        raise ValidationError("results must be an iterable of RetrievalResult") from e
    for item in items:
        if not isinstance(item, RetrievalResult):
            raise ValidationError(
                f"results must contain only RetrievalResult objects, got {type(item).__name__}"
            )
    return items


def _make_entry(result: RetrievalResult) -> ContextEntry | None:
    text = result.text.strip()
    if not text:
        return None
    source = _WHITESPACE_RE.sub(" ", str(result.source or "")).strip() or "unknown"
    source = source.replace("[", "(").replace("]", ")")
    page = result.page
    if isinstance(page, bool) or not isinstance(page, int) or page <= 0:
        page = None
    return ContextEntry(
        chunk_id=result.chunk_id,
        citation=Citation(source=source, page=page),
        text=text,
        score=result.score,
    )


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip()).casefold()


def _count(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text))


__all__ = [
    "DEFAULT_MAX_CONTEXT_TOKENS",
    "DEFAULT_SEPARATOR",
    "AssembledContext",
    "ContextAssembler",
    "ContextEntry",
    "assemble_context",
]
