"""
Chunking package for Phase 2 step 2.3 and Phase 10 step 10.4.

The public contract (``Chunker``, ``ChunkConfig``, ``Chunk``) is defined in
``base.py``; ``fixed.py`` (2.3.2), ``sentence.py`` (2.3.3), ``semantic.py``
(2.3.4) and ``parent_child.py`` (10.4) implement concrete strategies.
"""

from src.airag.ingestion.chunking.base import Chunk, ChunkConfig, Chunker
from src.airag.ingestion.chunking.fixed import FixedSizeChunker
from src.airag.ingestion.chunking.parent_child import ParentChildChunker
from src.airag.ingestion.chunking.semantic import SemanticChunker
from src.airag.ingestion.chunking.sentence import SentenceAwareChunker

__all__ = [
    "Chunk",
    "ChunkConfig",
    "Chunker",
    "FixedSizeChunker",
    "ParentChildChunker",
    "SentenceAwareChunker",
    "SemanticChunker",
]
