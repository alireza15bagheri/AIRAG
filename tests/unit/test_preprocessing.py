"""
Unit tests for query preprocessing (step 6.3).

Covers normalization, expansion, token limiting with an injectable tokenizer,
lazy tiktoken fallback and ChromaRetriever integration.
"""

from __future__ import annotations

from typing import Any

import pytest

import src.airag.retrieval as retrieval_package
from src.airag.ingestion.exceptions import ValidationError
from src.airag.retrieval import ChromaRetriever, QueryPreprocessor


class FakeTokenizer:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: str | list[str]) -> list[list[float]]:
        self.calls.append([texts] if isinstance(texts, str) else texts)
        return [[1.0, 0.0]]


class FakeCollection:
    def query(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "ids": [[]],
            "distances": [[]],
            "metadatas": [[]],
            "documents": [[]],
        }


class TestNormalization:
    def test_collapses_whitespace(self) -> None:
        preprocessor = QueryPreprocessor()
        assert preprocessor.normalize("  alpha \n  beta\t gamma  ") == (
            "alpha beta gamma"
        )

    def test_can_preserve_internal_whitespace(self) -> None:
        preprocessor = QueryPreprocessor(collapse_whitespace=False)
        assert preprocessor.normalize("  alpha \n beta  ") == "alpha \n beta"

    def test_lowercase(self) -> None:
        preprocessor = QueryPreprocessor(lowercase=True)
        assert preprocessor.normalize("  How  To  RAG? ") == "how to rag?"

    @pytest.mark.parametrize("query", ["", "   ", None, 123])
    def test_invalid_query(self, query: Any) -> None:
        with pytest.raises(ValidationError, match="non-empty string"):
            QueryPreprocessor().normalize(query)


class TestExpansion:
    def test_expands_known_terms_case_insensitively(self) -> None:
        preprocessor = QueryPreprocessor(
            lowercase=True,
            expansion_map={"faq": "frequently asked questions", "ai": "artificial intelligence"},
        )
        assert preprocessor.normalize("FAQ about AI") == (
            "frequently asked questions about artificial intelligence"
        )

    def test_longest_term_wins(self) -> None:
        preprocessor = QueryPreprocessor(
            expansion_map={"ai": "short", "ai model": "long"}
        )
        assert preprocessor.normalize("ai model") == "long"

    def test_respects_word_boundaries(self) -> None:
        preprocessor = QueryPreprocessor(expansion_map={"faq": "help"})
        assert preprocessor.normalize("FAQs about setup") == "FAQs about setup"


class TestTokenLimit:
    def test_count_tokens_with_injected_tokenizer(self) -> None:
        preprocessor = QueryPreprocessor(tokenizer=FakeTokenizer())
        assert preprocessor.count_tokens("one  two three") == 3

    def test_truncates_to_max_tokens(self) -> None:
        preprocessor = QueryPreprocessor(
            max_tokens=2, tokenizer=FakeTokenizer()
        )
        assert preprocessor.preprocess("one two three four") == "one two"

    def test_short_query_is_unchanged(self) -> None:
        preprocessor = QueryPreprocessor(
            max_tokens=5, tokenizer=FakeTokenizer()
        )
        assert preprocessor.preprocess("  one   two ") == "one two"

    def test_no_limit_skips_tokenizer(self, monkeypatch: Any) -> None:
        import builtins

        real_import = builtins.__import__

        def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "tiktoken":
                raise AssertionError("tiktoken must not be imported without a limit")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        assert QueryPreprocessor().preprocess("hello world") == "hello world"

    def test_lazy_tiktoken_fallback(self) -> None:
        pytest.importorskip("tiktoken")
        preprocessor = QueryPreprocessor(max_tokens=1)
        result = preprocessor.preprocess("hello world")
        assert result
        assert preprocessor.count_tokens(result) <= 1

    def test_missing_tiktoken_is_wrapped(self, monkeypatch: Any) -> None:
        import builtins

        real_import = builtins.__import__

        def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "tiktoken":
                raise ImportError("blocked")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(ValidationError, match="tiktoken is required"):
            QueryPreprocessor(max_tokens=1).preprocess("hello world")

    @pytest.mark.parametrize("invalid", [0, -1, True, 1.5, "5"])
    def test_invalid_max_tokens(self, invalid: Any) -> None:
        with pytest.raises(ValidationError, match="positive integer"):
            QueryPreprocessor(max_tokens=invalid)

    def test_invalid_expansion_map(self) -> None:
        with pytest.raises(ValidationError, match="strings"):
            QueryPreprocessor(expansion_map={"faq": 123})  # type: ignore[dict-item]


class TestRetrieverIntegration:
    def test_retriever_embeds_preprocessed_query(self) -> None:
        embedder = FakeEmbedder()
        preprocessor = QueryPreprocessor(
            lowercase=True,
            expansion_map={"faq": "frequently asked questions"},
        )
        retriever = ChromaRetriever(
            embedder, FakeCollection(), preprocessor=preprocessor
        )

        assert retriever.retrieve("  FAQ   about setup  ") == []
        assert embedder.calls == [["frequently asked questions about setup"]]

    def test_default_retriever_normalizes_whitespace(self) -> None:
        embedder = FakeEmbedder()
        ChromaRetriever(embedder, FakeCollection()).retrieve("  alpha   beta  ")
        assert embedder.calls == [["alpha beta"]]

    def test_package_reexport(self) -> None:
        assert retrieval_package.QueryPreprocessor is QueryPreprocessor
        assert "QueryPreprocessor" in retrieval_package.__all__
