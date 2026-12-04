"""
Unit tests for context assembly (step 7.3).

Covers deduplication, rank preservation, citation headers, token budgeting,
truncation, settings wiring and prompt integration. A character-level fake
tokenizer keeps the budget assertions exact and model-free; one test also
exercises the real lazy ``tiktoken`` path.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

import src.airag.generation as generation_package
from src.airag.config import Settings
from src.airag.generation import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_SEPARATOR,
    AssembledContext,
    Citation,
    ContextAssembler,
    ContextEntry,
    PromptTemplates,
    assemble_context,
)
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval.base import RetrievalResult


class CharTokenizer:
    """One character per token; ``decode(encode(text)) == text`` exactly."""

    def __init__(self) -> None:
        self.encode_calls = 0
        self.decode_calls = 0

    def encode(self, text: str) -> list[str]:
        self.encode_calls += 1
        return list(text)

    def decode(self, tokens: list[str]) -> str:
        self.decode_calls += 1
        return "".join(tokens)


class ExplodingTokenizer:
    """Fail if touched; proves the tokenizer is loaded lazily."""

    def encode(self, text: str) -> list[str]:
        raise AssertionError("tokenizer.encode must not be called")

    def decode(self, tokens: list[str]) -> str:
        raise AssertionError("tokenizer.decode must not be called")


def make_result(
    chunk_id: str = "c1",
    text: str = "hello world",
    score: float = 0.9,
    **kwargs: Any,
) -> RetrievalResult:
    return RetrievalResult(chunk_id=chunk_id, text=text, score=score, **kwargs)


class TestDefaultsAndExports:
    def test_constants(self) -> None:
        assert DEFAULT_MAX_CONTEXT_TOKENS == 4000
        assert DEFAULT_SEPARATOR == "\n\n"

    def test_assembler_defaults(self) -> None:
        assembler = ContextAssembler()

        assert assembler.max_tokens == DEFAULT_MAX_CONTEXT_TOKENS
        assert assembler.separator == DEFAULT_SEPARATOR
        assert assembler.tokenizer is None

    def test_package_reexports(self) -> None:
        assert generation_package.ContextAssembler is ContextAssembler
        assert generation_package.ContextEntry is ContextEntry
        assert generation_package.AssembledContext is AssembledContext
        assert generation_package.assemble_context is assemble_context
        assert set(generation_package.__all__) >= {
            "DEFAULT_MAX_CONTEXT_TOKENS",
            "DEFAULT_SEPARATOR",
            "AssembledContext",
            "ContextAssembler",
            "ContextEntry",
            "assemble_context",
        }

    def test_empty_assembled_context(self) -> None:
        assembled = AssembledContext()

        assert assembled.is_empty is True
        assert assembled.text == ""
        assert assembled.entries == ()
        assert assembled.token_count == 0

    def test_assembled_context_to_dict(self) -> None:
        entry = ContextEntry(
            chunk_id="c1",
            citation=Citation("a.md", 2),
            text="hello",
            score=0.9,
        )
        assembled = AssembledContext(
            text="[a.md, 2]\nhello",
            entries=(entry,),
            token_count=14,
            total_results=3,
            duplicate_count=1,
            dropped_count=1,
            truncated=True,
        )

        payload = assembled.to_dict()

        assert payload["entry_count"] == 1
        assert payload["token_count"] == 14
        assert payload["total_results"] == 3
        assert payload["duplicate_count"] == 1
        assert payload["dropped_count"] == 1
        assert payload["truncated"] is True
        assert payload["entries"] == [
            {
                "chunk_id": "c1",
                "citation": {"source": "a.md", "page": 2},
                "text": "hello",
                "score": 0.9,
                "truncated": False,
            }
        ]


class TestValidation:
    @pytest.mark.parametrize("max_tokens", [0, -1, True, 1.5, "10"])
    def test_invalid_max_tokens(self, max_tokens: Any) -> None:
        with pytest.raises(ValidationError, match="max_tokens"):
            ContextAssembler(max_tokens=max_tokens)

    @pytest.mark.parametrize("separator", [None, 5, ["x"]])
    def test_invalid_separator(self, separator: Any) -> None:
        with pytest.raises(ValidationError, match="separator"):
            ContextAssembler(separator=separator)

    @pytest.mark.parametrize("results", [None, "nope", b"nope", 42])
    def test_invalid_results_iterable(self, results: Any) -> None:
        with pytest.raises(ValidationError, match="results must be an iterable"):
            ContextAssembler(max_tokens=100).assemble(results)

    def test_invalid_result_item(self) -> None:
        with pytest.raises(ValidationError, match="RetrievalResult"):
            ContextAssembler(max_tokens=100).assemble([object()])

    @pytest.mark.parametrize("chunk_id", ["", "   ", None, 5])
    def test_context_entry_requires_chunk_id(self, chunk_id: Any) -> None:
        with pytest.raises(ValidationError, match="chunk_id"):
            ContextEntry(
                chunk_id=chunk_id,
                citation=Citation("a.md"),
                text="hello",
                score=0.5,
            )

    @pytest.mark.parametrize("text", ["", "   ", None, 5])
    def test_context_entry_requires_text(self, text: Any) -> None:
        with pytest.raises(ValidationError, match="text"):
            ContextEntry(
                chunk_id="c1",
                citation=Citation("a.md"),
                text=text,
                score=0.5,
            )

    def test_context_entry_strips_text_and_renders(self) -> None:
        entry = ContextEntry(
            chunk_id="c1",
            citation=Citation("a.md", 2),
            text="  hello  ",
            score=0.5,
        )

        assert entry.text == "hello"
        assert entry.render() == "[a.md, 2]\nhello"

    def test_context_entry_is_frozen(self) -> None:
        entry = ContextEntry(
            chunk_id="c1",
            citation=Citation("a.md"),
            text="hello",
            score=0.5,
        )

        with pytest.raises(AttributeError):
            entry.text = "changed"


class TestSettings:
    def test_from_settings_reads_max_context_tokens(self) -> None:
        assembler = ContextAssembler.from_settings(SimpleNamespace(max_context_tokens=1280))

        assert assembler.max_tokens == 1280

    def test_from_settings_coerces_integer_strings(self) -> None:
        assembler = ContextAssembler.from_settings(SimpleNamespace(max_context_tokens="512"))

        assert assembler.max_tokens == 512

    def test_from_settings_falls_back_to_default(self) -> None:
        assembler = ContextAssembler.from_settings(SimpleNamespace())

        assert assembler.max_tokens == DEFAULT_MAX_CONTEXT_TOKENS

    def test_from_settings_uses_application_settings(self) -> None:
        assembler = ContextAssembler.from_settings(Settings(_env_file=None))

        assert assembler.max_tokens == 4000

    def test_from_settings_defaults_to_application_settings(self) -> None:
        assembler = ContextAssembler.from_settings()

        assert assembler.max_tokens == Settings().max_context_tokens


class TestAssembly:
    def test_single_result_renders_citation_header(self) -> None:
        result = make_result(source="docs/a.md", page=3, text="hello world")

        assembled = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer()).assemble([result])

        assert assembled.text == "[docs/a.md, 3]\nhello world"
        assert assembled.token_count == len(assembled.text)
        assert assembled.truncated is False
        assert assembled.entries[0].citation.format() == "[docs/a.md, 3]"
        assert assembled.entries[0].chunk_id == "c1"
        assert assembled.entries[0].score == 0.9

    def test_missing_page_uses_short_citation(self) -> None:
        result = make_result(source="faq.txt", page=None)

        assembled = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer()).assemble([result])

        assert assembled.text.startswith("[faq.txt]\n")

    def test_missing_source_uses_unknown(self) -> None:
        result = make_result(source="")

        assembled = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer()).assemble([result])

        assert assembled.text == "[unknown]\nhello world"

    def test_source_is_sanitized_for_citation(self) -> None:
        result = make_result(source="  docs/\n[a].md  ")

        assembled = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer()).assemble([result])

        assert assembled.text == "[docs/ (a).md]\nhello world"

    @pytest.mark.parametrize("page", [0, -1, True, 2.5, "3"])
    def test_non_positive_or_invalid_page_is_omitted(self, page: Any) -> None:
        result = make_result(source="a.md", page=page)

        assembled = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer()).assemble([result])

        assert assembled.text == "[a.md]\nhello world"

    def test_rank_order_is_preserved(self) -> None:
        results = [
            make_result("c1", "first", source="a.md"),
            make_result("c2", "second", source="b.md"),
            make_result("c3", "third", source="c.md"),
        ]

        assembled = ContextAssembler(max_tokens=200, tokenizer=CharTokenizer()).assemble(results)

        assert [entry.chunk_id for entry in assembled.entries] == ["c1", "c2", "c3"]
        assert assembled.text.index("first") < assembled.text.index("second")

    def test_entries_separated_by_blank_line(self) -> None:
        results = [
            make_result("c1", "one", source="a.md"),
            make_result("c2", "two", source="b.md"),
        ]

        assembled = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer()).assemble(results)

        assert assembled.text == "[a.md]\none\n\n[b.md]\ntwo"

    def test_custom_separator_is_used_between_entries(self) -> None:
        results = [
            make_result("c1", "one", source="a.md"),
            make_result("c2", "two", source="b.md"),
        ]

        assembled = ContextAssembler(
            max_tokens=100, separator="\n---\n", tokenizer=CharTokenizer()
        ).assemble(results)

        assert assembled.text == "[a.md]\none\n---\n[b.md]\ntwo"
        assert not assembled.text.startswith("\n---\n")

    def test_empty_results_do_not_touch_tokenizer(self) -> None:
        assembler = ContextAssembler(max_tokens=10, tokenizer=ExplodingTokenizer())

        assembled = assembler.assemble([])

        assert assembled.is_empty is True
        assert assembled.text == ""
        assert assembled.total_results == 0
        assert assembled.duplicate_count == 0
        assert assembled.dropped_count == 0

    def test_default_tokenizer_is_lazy_for_empty_results(self) -> None:
        assembled = ContextAssembler(max_tokens=10).assemble([])

        assert assembled.is_empty is True

    def test_whitespace_only_text_is_dropped(self) -> None:
        result = make_result(text="   ")

        assembled = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer()).assemble([result])

        assert assembled.is_empty is True
        assert assembled.total_results == 1
        assert assembled.dropped_count == 1

    def test_assemble_context_helper(self) -> None:
        result = make_result(source="a.md")

        assembled = assemble_context([result], max_tokens=100, tokenizer=CharTokenizer())

        assert assembled.text == "[a.md]\nhello world"

    def test_count_tokens_uses_tokenizer(self) -> None:
        assembler = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer())

        assert assembler.count_tokens("abc de") == 6


class TestDeduplication:
    def test_duplicate_chunk_id_keeps_highest_ranked(self) -> None:
        results = [
            make_result("c1", "first version", source="a.md", score=0.9),
            make_result("c1", "second version", source="b.md", score=0.8),
        ]

        assembled = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer()).assemble(results)

        assert assembled.total_results == 2
        assert assembled.duplicate_count == 1
        assert len(assembled.entries) == 1
        assert assembled.text == "[a.md]\nfirst version"

    def test_duplicate_normalized_text_keeps_highest_ranked(self) -> None:
        results = [
            make_result("c1", "Hello   World", source="a.md", score=0.9),
            make_result("c2", "hello world", source="b.md", score=0.8),
        ]

        assembled = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer()).assemble(results)

        assert assembled.duplicate_count == 1
        assert [entry.chunk_id for entry in assembled.entries] == ["c1"]
        assert assembled.text == "[a.md]\nHello   World"

    def test_distinct_results_are_not_deduplicated(self) -> None:
        results = [
            make_result("c1", "alpha", source="a.md"),
            make_result("c2", "beta", source="b.md"),
        ]

        assembled = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer()).assemble(results)

        assert assembled.duplicate_count == 0
        assert len(assembled.entries) == 2

    def test_whitespace_only_duplicates_count_as_duplicates(self) -> None:
        results = [
            make_result("c1", "   ", source="a.md"),
            make_result("c2", " \t\n ", source="b.md"),
        ]

        assembled = ContextAssembler(max_tokens=100, tokenizer=CharTokenizer()).assemble(results)

        assert assembled.is_empty is True
        assert assembled.duplicate_count == 1
        assert assembled.dropped_count == 1


class TestTokenBudget:
    def test_all_entries_fit_within_budget(self) -> None:
        results = [
            make_result("c1", "one", source="a.md"),
            make_result("c2", "two", source="b.md"),
        ]

        assembled = ContextAssembler(max_tokens=22, tokenizer=CharTokenizer()).assemble(results)

        assert len(assembled.entries) == 2
        assert assembled.token_count == len(assembled.text)
        assert assembled.token_count == 22
        assert assembled.truncated is False
        assert assembled.dropped_count == 0

    def test_lower_ranked_entry_is_dropped_when_budget_is_full(self) -> None:
        results = [
            make_result("c1", "one", source="a.md"),
            make_result("c2", "two", source="b.md"),
        ]

        assembled = ContextAssembler(max_tokens=10, tokenizer=CharTokenizer()).assemble(results)

        assert assembled.text == "[a.md]\none"
        assert len(assembled.entries) == 1
        assert assembled.dropped_count == 1
        assert assembled.truncated is False

    def test_overflowing_best_ranked_chunk_is_truncated(self) -> None:
        result = make_result("c1", "abcdefghij", source="a.md")

        assembled = ContextAssembler(max_tokens=11, tokenizer=CharTokenizer()).assemble([result])

        assert assembled.text == "[a.md]\nabcd"
        assert assembled.token_count == 11
        assert assembled.entries[0].text == "abcd"
        assert assembled.entries[0].truncated is True
        assert assembled.truncated is True
        assert assembled.dropped_count == 0

    def test_truncated_entry_drops_remaining_lower_ranked_results(self) -> None:
        results = [
            make_result("c1", "one", source="a.md"),
            make_result("c2", "two", source="b.md"),
            make_result("c3", "six", source="c.md"),
        ]

        assembled = ContextAssembler(max_tokens=20, tokenizer=CharTokenizer()).assemble(results)

        assert assembled.text == "[a.md]\none\n\n[b.md]\nt"
        assert len(assembled.entries) == 2
        assert assembled.entries[-1].truncated is True
        assert assembled.dropped_count == 1
        assert assembled.token_count == 20

    def test_entry_is_dropped_when_even_citation_header_does_not_fit(self) -> None:
        result = make_result("c1", "abcdef", source="a.md")

        assembled = ContextAssembler(max_tokens=4, tokenizer=CharTokenizer()).assemble([result])

        assert assembled.is_empty is True
        assert assembled.text == ""
        assert assembled.dropped_count == 1

    def test_multiple_entries_dropped_when_budget_only_fits_first(self) -> None:
        results = [
            make_result("c1", "one", source="a.md"),
            make_result("c2", "two", source="b.md"),
            make_result("c3", "six", source="c.md"),
        ]

        assembled = ContextAssembler(max_tokens=10, tokenizer=CharTokenizer()).assemble(results)

        assert assembled.text == "[a.md]\none"
        assert assembled.dropped_count == 2

    def test_budget_is_never_exceeded(self) -> None:
        results = [
            make_result("c1", "one two three", source="a.md"),
            make_result("c2", "four five six", source="b.md"),
            make_result("c3", "seven eight nine", source="c.md"),
        ]

        assembled = ContextAssembler(max_tokens=40, tokenizer=CharTokenizer()).assemble(results)

        assert assembled.token_count <= 40
        assert assembled.token_count == len(assembled.text)

    def test_real_tiktoken_tokenizer_counts_tokens(self) -> None:
        result = make_result("c1", "hello world", source="a.md")

        assembled = ContextAssembler(max_tokens=1000).assemble([result])

        assert assembled.text == "[a.md]\nhello world"
        assert assembled.token_count > 0
        assert assembled.truncated is False

    def test_truncation_returns_empty_when_decoded_body_is_blank(self) -> None:
        class WhitespaceTokenizer:
            def encode(self, text: str) -> list[str]:
                return [" ", "\t"]

            def decode(self, tokens: list[str]) -> str:
                return "".join(tokens)

        tokenizer = WhitespaceTokenizer()
        assembler = ContextAssembler(max_tokens=5, tokenizer=tokenizer)

        assert assembler._truncate_to_fit(tokenizer, "[a]\n", "ignored") == ""

    def test_missing_tiktoken_raises_validation_error(self, monkeypatch: Any) -> None:
        monkeypatch.setitem(sys.modules, "tiktoken", None)

        with pytest.raises(ValidationError, match="tiktoken"):
            ContextAssembler(max_tokens=10).count_tokens("hello")


class TestPromptIntegration:
    def test_assembled_context_feeds_prompt_template(self) -> None:
        result = make_result("c1", "The sky is blue.", source="faq.txt", page=2, score=0.95)
        assembled = ContextAssembler(max_tokens=200, tokenizer=CharTokenizer()).assemble([result])

        prompt = PromptTemplates().render_user("Why is the sky blue?", assembled.text)

        assert "Context:\n[faq.txt, 2]\nThe sky is blue." in prompt
        assert "Question: Why is the sky blue?" in prompt

    def test_empty_assembly_is_rejected_by_prompt_renderer(self) -> None:
        assembled = ContextAssembler(max_tokens=10, tokenizer=CharTokenizer()).assemble([])

        with pytest.raises(ValidationError, match="context"):
            PromptTemplates().render_user("question", assembled.text)
