"""
Grounded-generation prompt templates (step 7.2).

The prompt layer is deliberately separate from retrieval and the LLM client:
it defines the system instruction that forbids outside knowledge, the
user/context template, the refusal string used when context is insufficient,
and the citation format shared by prompts and answer validation.

Templates are validated eagerly. ``PromptTemplates.render_user`` inserts the
question and context with ``str.format``; inserted text is never re-parsed, so
braces or prompt-injection text in retrieved content stay literal.

Citation format:
    * ``[source, page]`` when the source is paginated.
    * ``[source]`` when no page is known.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import Any, Final

from src.airag.ingestion.exceptions import ValidationError

DEFAULT_SYSTEM_PROMPT: Final = (
    "You are a retrieval-augmented assistant. Answer the question using ONLY "
    "the provided context. Do not use outside knowledge or assumptions. "
    "If the context does not contain enough information, reply exactly: "
    '"I don\'t know based on the provided context." '
    "Cite every factual claim using the format [source, page], omitting the "
    "page when it is unknown. Only cite sources present in the context; never "
    "invent sources or citations."
)

DEFAULT_USER_TEMPLATE: Final = (
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer using only the context above and cite sources as [source, page]."
)

DEFAULT_REFUSAL_MESSAGE: Final = "I don't know based on the provided context."
CITATION_FORMAT: Final = "[source, page]"
REQUIRED_USER_PLACEHOLDERS: Final = frozenset({"context", "question"})

CITATION_PATTERN: Final = re.compile(
    r"\[(?P<source>[^\[\]\n]+?)(?:,\s*(?P<page>\d+))?\]"
)


@dataclass(frozen=True, slots=True)
class Citation:
    """One source citation in the ``[source, page]`` format.

    Attributes:
        source: Document path or name as it appears in retrieval metadata.
        page: Optional one-based page number.
    """

    source: str
    page: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValidationError("citation source must be a non-empty string")
        source = self.source.strip()
        if any(character in source for character in "[]\n\r"):
            raise ValidationError(
                "citation source must not contain brackets or newlines"
            )
        object.__setattr__(self, "source", source)

        if self.page is not None and (
            isinstance(self.page, bool)
            or not isinstance(self.page, int)
            or self.page <= 0
        ):
            raise ValidationError("citation page must be a positive integer or null")

    def format(self) -> str:
        """Render the citation, including the page when it is known."""
        if self.page is None:
            return f"[{self.source}]"
        return f"[{self.source}, {self.page}]"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view for the future API layer."""
        return {"source": self.source, "page": self.page}


def format_citation(source: str, page: int | None = None) -> str:
    """Format one citation as ``[source, page]`` or ``[source]``."""
    return Citation(source=source, page=page).format()


def parse_citations(text: str) -> list[Citation]:
    """Extract every well-formed citation from ``text``, in order.

    Malformed or partial brackets are ignored rather than raising, because the
    answer text is model output. ``Citation`` still validates each match.
    """
    if not isinstance(text, str):
        raise ValidationError("citation text must be a string")
    citations: list[Citation] = []
    for match in CITATION_PATTERN.finditer(text):
        source = match.group("source").strip()
        if not source:
            continue
        raw_page = match.group("page")
        citations.append(
            Citation(
                source=source,
                page=int(raw_page) if raw_page is not None else None,
            )
        )
    return citations


@dataclass(frozen=True, slots=True)
class PromptTemplates:
    """Validated system/user templates plus the grounding refusal string.

    Attributes:
        system: System instruction enforcing context-only answers and citations.
        user: User template with ``{context}`` and ``{question}`` placeholders.
        refusal: Exact answer returned when the grounding gate rejects context.
    """

    system: str = DEFAULT_SYSTEM_PROMPT
    user: str = DEFAULT_USER_TEMPLATE
    refusal: str = DEFAULT_REFUSAL_MESSAGE

    def __post_init__(self) -> None:
        for name in ("system", "user", "refusal"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValidationError(f"{name} prompt must be a non-empty string")
        self._validate_placeholders()

    def _validate_placeholders(self) -> None:
        try:
            parsed = list(string.Formatter().parse(self.user))
        except ValueError as e:
            raise ValidationError(f"user prompt template is malformed: {e}") from e

        fields = [field for _, field, _, _ in parsed if field is not None]
        if any(not field for field in fields):
            raise ValidationError(
                "user prompt template must use named placeholders, not positional ones"
            )
        seen = set(fields)
        missing = REQUIRED_USER_PLACEHOLDERS - seen
        unknown = seen - REQUIRED_USER_PLACEHOLDERS
        if missing:
            raise ValidationError(
                "user prompt template is missing placeholder(s): "
                + ", ".join(sorted(missing))
            )
        if unknown:
            raise ValidationError(
                "user prompt template has unknown placeholder(s): "
                + ", ".join(sorted(unknown))
            )

    def render_user(self, question: str, context: str) -> str:
        """Render the user/context prompt for one question.

        Args:
            question: Natural-language user question.
            context: Already assembled, citation-ready context block.

        Returns:
            The rendered user message/prompt.

        Raises:
            ValidationError: If either argument is empty or not a string.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValidationError("question must be a non-empty string")
        if not isinstance(context, str) or not context.strip():
            raise ValidationError("context must be a non-empty string")
        return self.user.format(
            question=question.strip(),
            context=context.strip(),
        )

    def build_messages(
        self, question: str, context: str
    ) -> list[dict[str, str]]:
        """Build role-based messages for ``OllamaClient.chat``."""
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.render_user(question, context)},
        ]

    @classmethod
    def from_settings(cls, settings: Any | None = None) -> PromptTemplates:
        """Build templates from application settings.

        ``system_prompt`` is the existing environment setting. Optional
        ``user_prompt_template`` / ``refusal_message`` attributes are honoured
        when present, so callers can inject a ``SimpleNamespace`` in tests.
        """
        if settings is None:
            from src.airag.config import settings as app_settings

            settings = app_settings

        return cls(
            system=str(getattr(settings, "system_prompt", DEFAULT_SYSTEM_PROMPT)),
            user=str(getattr(settings, "user_prompt_template", DEFAULT_USER_TEMPLATE)),
            refusal=str(getattr(settings, "refusal_message", DEFAULT_REFUSAL_MESSAGE)),
        )


__all__ = [
    "CITATION_FORMAT",
    "CITATION_PATTERN",
    "DEFAULT_REFUSAL_MESSAGE",
    "DEFAULT_SYSTEM_PROMPT",
    "DEFAULT_USER_TEMPLATE",
    "Citation",
    "PromptTemplates",
    "format_citation",
    "parse_citations",
]
