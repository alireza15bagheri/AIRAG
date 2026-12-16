"""Query endpoint (Stage D / step 8.4).

``POST /query`` runs the 7.5 ``GenerationService`` (retrieve -> assemble ->
grounding gate -> prompt -> LLM) and returns the grounded answer, parsed
citations and the retrieval scores behind it. Refusals are a normal ``200``
response with ``refused=true`` and the gate's reason; typed domain errors are
mapped to HTTP by the shared handlers.

The service is resolved through ``deps.get_generation_service``, so tests
inject a fake and never load an embedding model, open ChromaDB or call Ollama.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from src.airag.api.deps import get_generation_service, get_metrics_registry
from src.airag.api.schemas import (
    CitationResponse,
    QueryRequest,
    QueryResponse,
    RetrievalScoreResponse,
)
from src.airag.generation.service import GenerationAnswer
from src.airag.ingestion.metrics import QUERY_SECONDS

router = APIRouter(tags=["query"])


def _to_response(answer: GenerationAnswer) -> QueryResponse:
    """Map a ``GenerationAnswer`` onto the API response contract."""
    return QueryResponse(
        question=answer.question,
        answer=answer.text,
        citations=[
            CitationResponse(source=citation.source, page=citation.page)
            for citation in answer.citations
        ],
        refused=answer.refused,
        reason=answer.decision.reason.value,
        best_score=answer.decision.best_score,
        results=[
            RetrievalScoreResponse(
                chunk_id=result.chunk_id,
                source=result.source,
                page=result.page,
                score=result.score,
                text=result.text,
            )
            for result in answer.results
        ],
        model=answer.model,
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a grounded question over ingested documents",
)
async def query_documents(request: Request, payload: QueryRequest) -> QueryResponse:
    """Answer ``question`` from retrieved context, or refuse when ungrounded."""
    service = get_generation_service(request)
    metrics = get_metrics_registry(request)
    with metrics.timer(QUERY_SECONDS):
        answer = await service.answer(
            payload.question,
            top_k=payload.top_k,
            score_threshold=payload.score_threshold,
            where=payload.where,
            options=payload.options,
        )
    return _to_response(answer)


__all__ = ["query_documents", "router"]
