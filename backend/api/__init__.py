"""Backend REST API router definitions."""

from backend.api.health import router as health_router
from backend.api.session import router as session_router
from backend.api.stream import router as stream_router
from backend.api.telemetry import router as telemetry_router

__all__ = ["health_router", "session_router", "stream_router", "telemetry_router"]
