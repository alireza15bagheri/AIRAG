"""
Unit tests for the parent-child chunker (step 10.4).

Covers parent/child boundaries, metadata links, page and offset propagation,
overlap, injected splitters/tokenizers and validation. All tests are model-free.
"""

from __future__ import annotations

import pytest

from src.airag.ingestion.chunking.base import ChunkConfig, Chunker
from src.airag.ingestion.chunking.parent_child import ParentChildChunker
from src.airag.ingestion.exceptions import ChunkError
from src.airag.ingestion.models import ExtractedDocument


def make_document(text: str, pages: list[str] | None = None) -> ExtractedDocument:
    return ExtractedDocument(
        text=text,
        metadata={"source": "doc.txt", "format": "text"},
        pages=pages if pages is not None else [text],
    )


class FakeTokenizer:
    """One token per ASCII character."""

    def encode(self, text: str) -> list[int]:
        return [ord(char) for char in text]


class TestParentChildBoundaries:
    def test_child_chunks_link_to_larger_parents(self) -> None:
        document = make_document("One. Two. Three. Four. Five. Six.")

        chunks = ParentChildChunker(
            ChunkConfig(chunk_size=10), parent_chunk_size=24
        ).chunk(document)

        assert [chunk.text for chunk in chunks] == [
            "One. Two.",
            "Three.",
            "Four.",
            "Five. Six.",
        ]
        assert [chunk.metadata["parent_index"] for chunk in chunks] == [
            0,
            0,
            0,
            1,
        ]
        assert [chunk.metadata["child_index"] for chunk in chunks] == [
            0,
            1,
            2,
            0,
        ]
        assert [chunk.metadata["parent_text"] for chunk in chunks] == [
            "One. Two. Three. Four.",
            "One. Two. Three. Four.",
            "One. Two. Three. Four.",
            "Five. Six.",
        ]
        assert [chunk.chunk_index for chunk in chunks] == [0, 1, 2, 3]

    def test_parent_and_child_offsets_are_absolute(self) -> None:
        document = make_document("One. Two. Three. Four. Five. Six.")

        chunks = ParentChildChunker(
            ChunkConfig(chunk_size=10), parent_chunk_size=24
        ).chunk(document)

        for chunk in chunks:
            parent_start = chunk.metadata["parent_start_char"]
            parent_end = chunk.metadata["parent_end_char"]
            assert document.text[chunk.start_char : chunk.end_char] == chunk.text
            assert (
                document.text[parent_start:parent_end]
                == chunk.metadata["parent_text"]
            )
            assert parent_start <= chunk.start_char
            assert chunk.end_char <= parent_end

    def test_metadata_is_inherited(self) -> None:
        document = make_document("One. Two.")

        chunks = ParentChildChunker(
            ChunkConfig(chunk_size=5), parent_chunk_size=20
        ).chunk(document)

        for index, chunk in enumerate(chunks):
            assert chunk.metadata["source"] == "doc.txt"
            assert chunk.metadata["format"] == "text"
            assert chunk.metadata["hash"] == document.content_hash
            assert chunk.metadata["ingested_at"] == document.ingested_at
            assert chunk.metadata["page"] == 1
            assert chunk.metadata["chunk_index"] == index
            assert chunk.metadata["chunk_level"] == "child"

    def test_parent_size_cap_creates_multiple_parents(self) -> None:
        document = make_document("One. Two. Three. Four.")

        chunks = ParentChildChunker(
            ChunkConfig(chunk_size=5), parent_chunk_size=10
        ).chunk(document)

        assert [chunk.text for chunk in chunks] == [
            "One.",
            "Two.",
            "Three.",
            "Four.",
        ]
        assert [chunk.metadata["parent_index"] for chunk in chunks] == [
            0,
            0,
            1,
            2,
        ]
        assert [chunk.metadata["parent_text"] for chunk in chunks] == [
            "One. Two.",
            "One. Two.",
            "Three.",
            "Four.",
        ]

    def test_child_overlap_stays_inside_one_parent(self) -> None:
        document = make_document("Aa. Bb. Cc. Dd.")

        chunks = ParentChildChunker(
            ChunkConfig(chunk_size=7, overlap=3), parent_chunk_size=100
        ).chunk(document)

        assert [chunk.text for chunk in chunks] == [
            "Aa. Bb.",
            "Bb. Cc.",
            "Cc. Dd.",
            "Dd.",
        ]
        assert {chunk.metadata["parent_id"] for chunk in chunks} == {
            chunks[0].metadata["parent_id"]
        }
        assert all(
            chunk.metadata["parent_text"] == "Aa. Bb. Cc. Dd."
            for chunk in chunks
        )

    def test_long_sentence_is_not_split(self) -> None:
        text = "A" * 30 + "."
        document = make_document(text)

        chunks = ParentChildChunker(
            ChunkConfig(chunk_size=10), parent_chunk_size=20
        ).chunk(document)

        assert len(chunks) == 1
        assert chunks[0].text == text
        assert chunks[0].metadata["parent_text"] == text
        assert (chunks[0].start_char, chunks[0].end_char) == (0, 31)

    def test_empty_and_whitespace_documents(self) -> None:
        chunker = ParentChildChunker(
            ChunkConfig(chunk_size=10), parent_chunk_size=20
        )
        assert chunker.chunk(make_document("")) == []
        assert chunker.chunk(make_document("   ")) == []

    def test_falls_back_to_full_text_when_pages_empty(self) -> None:
        document = make_document("One. Two.", pages=[])

        chunks = ParentChildChunker(
            ChunkConfig(chunk_size=5), parent_chunk_size=20
        ).chunk(document)

        assert [chunk.text for chunk in chunks] == ["One.", "Two."]
        assert all(chunk.metadata["page"] == 1 for chunk in chunks)


class TestPages:
    def test_parents_do_not_cross_page_boundaries(self) -> None:
        pages = ["One. Two.", "Three. Four."]
        document = make_document(" ".join(pages), pages=pages)

        chunks = ParentChildChunker(
            ChunkConfig(chunk_size=20), parent_chunk_size=100
        ).chunk(document)

        assert [chunk.text for chunk in chunks] == ["One. Two.", "Three. Four."]
        assert [chunk.metadata["page"] for chunk in chunks] == [1, 2]
        assert len({chunk.metadata["parent_id"] for chunk in chunks}) == 2
        assert [
            chunk.metadata["parent_start_char"] for chunk in chunks
        ] == [0, 10]
        for chunk in chunks:
            assert document.text[chunk.start_char : chunk.end_char] == chunk.text
            assert (
                document.text[
                    chunk.metadata["parent_start_char"] :
                    chunk.metadata["parent_end_char"]
                ]
                == chunk.metadata["parent_text"]
            )


class TestInjectedSplitter:
    def test_injected_splitter_preserves_offsets(self) -> None:
        document = make_document("Hello world. Bye.")
        chunker = ParentChildChunker(
            ChunkConfig(chunk_size=12),
            parent_chunk_size=100,
            sentence_splitter=lambda text: ["Hello world.", "Bye."],
        )

        chunks = chunker.chunk(document)

        assert [chunk.text for chunk in chunks] == ["Hello world.", "Bye."]
        for chunk in chunks:
            assert document.text[chunk.start_char : chunk.end_char] == chunk.text

    def test_splitter_failure_raises_chunk_error(self) -> None:
        def boom(text: str) -> list[str]:
            raise RuntimeError("splitter failed")

        chunker = ParentChildChunker(
            ChunkConfig(chunk_size=10),
            parent_chunk_size=20,
            sentence_splitter=boom,
        )
        with pytest.raises(ChunkError, match="(?i)sentence splitting failed"):
            chunker.chunk(make_document("Hello. World."))


class TestTokenMode:
    def test_injected_tokenizer_for_parent_and_child(self) -> None:
        document = make_document("Aa. Bb. Cc. Dd.")
        chunker = ParentChildChunker(
            ChunkConfig(chunk_size=5, length_unit="token"),
            parent_chunk_size=20,
            tokenizer=FakeTokenizer(),
        )

        chunks = chunker.chunk(document)

        assert [chunk.text for chunk in chunks] == [
            "Aa.",
            "Bb.",
            "Cc.",
            "Dd.",
        ]
        assert all(
            chunk.metadata["parent_text"] == "Aa. Bb. Cc. Dd."
            for chunk in chunks
        )

    def test_default_tiktoken_length(self) -> None:
        import tiktoken

        document = make_document("Alpha beta. Gamma delta.")
        chunks = ParentChildChunker(
            ChunkConfig(chunk_size=3, length_unit="token"),
            parent_chunk_size=10,
        ).chunk(document)

        encoding = tiktoken.get_encoding("cl100k_base")
        assert len(chunks) >= 2
        assert all(len(encoding.encode(chunk.text)) <= 3 for chunk in chunks)

    def test_tokenizer_failure_is_wrapped(self) -> None:
        class BrokenTokenizer:
            def encode(self, text: str) -> list[int]:
                raise RuntimeError("encode failed")

        chunker = ParentChildChunker(
            ChunkConfig(chunk_size=5, length_unit="token"),
            parent_chunk_size=20,
            tokenizer=BrokenTokenizer(),
        )
        with pytest.raises(ChunkError, match="(?i)tokenization failed"):
            chunker.chunk(make_document("Hello. World."))


class TestValidation:
    @pytest.mark.parametrize("value", [0, -1, True, 1.5, "2000", None])
    def test_parent_size_must_be_a_positive_integer(self, value: object) -> None:
        with pytest.raises(ChunkError, match="parent_chunk_size must be a positive"):
            ParentChildChunker(
                ChunkConfig(chunk_size=10),
                parent_chunk_size=value,  # type: ignore[arg-type]
            )

    def test_parent_size_must_exceed_child_size(self) -> None:
        with pytest.raises(ChunkError, match="greater than child chunk_size"):
            ParentChildChunker(
                ChunkConfig(chunk_size=20), parent_chunk_size=20
            )

    def test_default_parent_size(self) -> None:
        chunker = ParentChildChunker(ChunkConfig(chunk_size=100))
        assert chunker.parent_chunk_size == 2000


class TestConformance:
    def test_protocol_conformance(self) -> None:
        assert isinstance(
            ParentChildChunker(ChunkConfig(chunk_size=10)), Chunker
        )

    def test_package_reexport(self) -> None:
        from src.airag.ingestion import chunking

        assert chunking.ParentChildChunker is ParentChildChunker
