"""API routers."""

from src.airag.api.routers.documents import router as documents_router
from src.airag.api.routers.health import router as health_router

__all__ = ["documents_router", "health_router"]
