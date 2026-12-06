"""Generation package: grounded answers from retrieved context (Phase 7)."""

from __future__ import annotations

from src.airag.generation.client import (
    GenerationResult,
    OllamaClient,
    StreamChunk,
    default_chat_fn,
)
from src.airag.generation.config import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    DEFAULT_TIMEOUT,
    OllamaConfig,
    load_generation_config,
)
from src.airag.generation.context import (
    DEFAULT_MAX_CONTEXT_TOKENS,
    DEFAULT_SEPARATOR,
    AssembledContext,
    ContextAssembler,
    ContextEntry,
    assemble_context,
)
from src.airag.generation.factory import create_ollama_client
from src.airag.generation.grounding import (
    DEFAULT_GROUNDING_THRESHOLD,
    GroundingDecision,
    GroundingGate,
    GroundingReason,
    evaluate_grounding,
)
from src.airag.generation.prompts import (
    CITATION_FORMAT,
    DEFAULT_REFUSAL_MESSAGE,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_USER_TEMPLATE,
    Citation,
    PromptTemplates,
    format_citation,
    parse_citations,
)
from src.airag.generation.service import GenerationAnswer, GenerationService

__all__ = [
    "CITATION_FORMAT",
    "DEFAULT_BASE_URL",
    "DEFAULT_GROUNDING_THRESHOLD",
    "DEFAULT_MAX_CONTEXT_TOKENS",
    "DEFAULT_MODEL",
    "DEFAULT_REFUSAL_MESSAGE",
    "DEFAULT_SEPARATOR",
    "DEFAULT_SYSTEM_PROMPT",
    "DEFAULT_TIMEOUT",
    "DEFAULT_USER_TEMPLATE",
    "AssembledContext",
    "Citation",
    "ContextAssembler",
    "ContextEntry",
    "GenerationAnswer",
    "GenerationResult",
    "GenerationService",
    "GroundingDecision",
    "GroundingGate",
    "GroundingReason",
    "OllamaClient",
    "OllamaConfig",
    "PromptTemplates",
    "StreamChunk",
    "assemble_context",
    "create_ollama_client",
    "default_chat_fn",
    "evaluate_grounding",
    "format_citation",
    "load_generation_config",
    "parse_citations",
]
