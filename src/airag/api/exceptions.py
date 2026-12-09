"""API-boundary domain errors (Stage D / steps 8.3, 8.5).

They extend the ingestion exception root so the existing 8.1 handler catches
them; ``api/errors.py`` owns the single HTTP status mapping.
"""

from __future__ import annotations

from src.airag.ingestion.exceptions import IngestionError


class APIError(IngestionError):
    """Base class for API-specific domain errors."""


class ResourceNotFoundError(APIError):
    """Requested job/document does not exist (HTTP 404).

    Attributes:
        resource_id: Identifier that was not found.
    """

    def __init__(self, message: str, *, resource_id: str | None = None) -> None:
        super().__init__(message)
        self.resource_id = resource_id


class ConflictError(APIError):
    """Operation conflicts with the resource's current state (HTTP 409)."""


__all__ = ["APIError", "ConflictError", "ResourceNotFoundError"]
