"""API routers (Stage D / Phase 8)."""

from src.airag.api.routers.documents import router as documents_router
from src.airag.api.routers.health import router as health_router
from src.airag.api.routers.jobs import router as jobs_router
from src.airag.api.routers.query import router as query_router

__all__ = ["documents_router", "health_router", "jobs_router", "query_router"]
