"""
Parent-child chunking strategy (step 10.4).

The document is split twice:

- Larger **parent** chunks preserve coherent context for the LLM.
- Smaller **child** chunks are embedded and retrieved.

Only child chunks are emitted, so the existing ``Chunker`` protocol and
ingestion/vector-store pipeline are unchanged. Every child carries its parent's
text and span in metadata, which lets ``ParentExpandingRetriever`` replace a
retrieved child with the surrounding parent before prompt assembly.

Both levels use sentence-aware boundaries, reusing ``SentenceAwareChunker``.
Parent chunks are non-overlapping; ``ChunkConfig.overlap`` applies to children
within each parent. A single sentence longer than either limit is kept intact,
matching ``SentenceAwareChunker``. Parent metadata keys are exported as
constants so retrieval code does not duplicate string literals.
"""

from __future__ import annotations

from dataclasses import replace

from src.airag.ingestion.chunking.base import (
    Chunk,
    ChunkConfig,
    build_chunk,
    page_segments,
)
from src.airag.ingestion.chunking.sentence import (
    SentenceAwareChunker,
    SentenceSplitter,
)
from src.airag.ingestion.exceptions import ChunkError
from src.airag.ingestion.models import ExtractedDocument

DEFAULT_PARENT_CHUNK_SIZE = 2000

PARENT_ID_KEY = "parent_id"
PARENT_INDEX_KEY = "parent_index"
PARENT_TEXT_KEY = "parent_text"
PARENT_START_KEY = "parent_start_char"
PARENT_END_KEY = "parent_end_char"
CHILD_INDEX_KEY = "child_index"
CHUNK_LEVEL_KEY = "chunk_level"
CHILD_LEVEL = "child"


class ParentChildChunker:
    """Emit sentence-aware child chunks linked to larger parent chunks."""

    def __init__(
        self,
        config: ChunkConfig,
        *,
        parent_chunk_size: int = DEFAULT_PARENT_CHUNK_SIZE,
        sentence_splitter: SentenceSplitter | None = None,
        tokenizer: object | None = None,
    ) -> None:
        """Initialize the chunker.

        Args:
            config: Child chunk size, overlap and length unit. The same length
                unit is used to measure parent chunks.
            parent_chunk_size: Maximum parent length in ``config.length_unit``;
                must be greater than the child ``config.chunk_size``.
            sentence_splitter: Optional sentence splitter shared by both
                levels, e.g. ``nltk.tokenize.sent_tokenize``.
            tokenizer: Optional tiktoken-compatible tokenizer for token mode.

        Raises:
            ChunkError: If ``parent_chunk_size`` is invalid or not larger than
                the child chunk size.
        """
        if (
            isinstance(parent_chunk_size, bool)
            or not isinstance(parent_chunk_size, int)
            or parent_chunk_size <= 0
        ):
            raise ChunkError("parent_chunk_size must be a positive integer")
        if parent_chunk_size <= config.chunk_size:
            raise ChunkError(
                "parent_chunk_size must be greater than child chunk_size"
            )

        self.config = config
        self.parent_chunk_size = parent_chunk_size
        self._parent_chunker = SentenceAwareChunker(
            ChunkConfig(
                chunk_size=parent_chunk_size,
                overlap=0,
                length_unit=config.length_unit,
            ),
            sentence_splitter=sentence_splitter,
            tokenizer=tokenizer,
        )
        self._child_chunker = SentenceAwareChunker(
            config,
            sentence_splitter=sentence_splitter,
            tokenizer=tokenizer,
        )

    def chunk(self, document: ExtractedDocument) -> list[Chunk]:
        """Split ``document`` into ordered child chunks carrying parent context.

        Parent boundaries never cross page boundaries. ``chunk_index`` remains
        the document-wide child index used by the vector store, while
        ``child_index`` records the child's position inside its parent.
        """
        chunks: list[Chunk] = []
        parent_index = 0
        for page_number, page_start, page_text in page_segments(document):
            page_document = self._scoped_document(document, page_text)
            for parent in self._parent_chunker.chunk(page_document):
                parent_text = parent.text
                parent_local_start = parent.start_char
                parent_local_end = parent.end_char
                parent_id = f"{document.content_hash}:parent:{parent_index}"
                parent_document = self._scoped_document(document, parent_text)

                for child_index, child in enumerate(
                    self._child_chunker.chunk(parent_document)
                ):
                    start_char = page_start + parent_local_start + child.start_char
                    end_char = page_start + parent_local_start + child.end_char
                    chunk = build_chunk(
                        document,
                        child.text,
                        page_number,
                        len(chunks),
                        start_char,
                        end_char,
                    )
                    metadata = dict(chunk.metadata)
                    metadata.update(
                        {
                            CHUNK_LEVEL_KEY: CHILD_LEVEL,
                            CHILD_INDEX_KEY: child_index,
                            PARENT_ID_KEY: parent_id,
                            PARENT_INDEX_KEY: parent_index,
                            PARENT_TEXT_KEY: parent_text,
                            PARENT_START_KEY: page_start + parent_local_start,
                            PARENT_END_KEY: page_start + parent_local_end,
                        }
                    )
                    chunks.append(replace(chunk, metadata=metadata))
                parent_index += 1
        return chunks

    @staticmethod
    def _scoped_document(
        document: ExtractedDocument, text: str
    ) -> ExtractedDocument:
        """Build a temporary document for one page or parent span."""
        return ExtractedDocument(
            text=text,
            metadata={},
            pages=[text],
            content_hash=document.content_hash,
            ingested_at=document.ingested_at,
        )


__all__ = [
    "CHILD_INDEX_KEY",
    "CHILD_LEVEL",
    "CHUNK_LEVEL_KEY",
    "DEFAULT_PARENT_CHUNK_SIZE",
    "PARENT_END_KEY",
    "PARENT_ID_KEY",
    "PARENT_INDEX_KEY",
    "PARENT_START_KEY",
    "PARENT_TEXT_KEY",
    "ParentChildChunker",
]
