"""Job status endpoint (Stage D / step 8.3)."""

from __future__ import annotations

from fastapi import APIRouter, Request

from src.airag.api.deps import get_job_store
from src.airag.api.exceptions import ResourceNotFoundError
from src.airag.api.schemas import JobResponse

router = APIRouter(tags=["jobs"])


@router.get(
    "/jobs/{job_id}",
    response_model=JobResponse,
    summary="Get the status of one ingestion job",
)
async def get_job(request: Request, job_id: str) -> JobResponse:
    """Return one job record or 404 when the ID is unknown."""
    job = get_job_store(request).get(job_id)
    if job is None:
        raise ResourceNotFoundError(f"Job not found: {job_id}", resource_id=job_id)
    return JobResponse.model_validate(job.to_dict())


__all__ = ["get_job", "router"]
