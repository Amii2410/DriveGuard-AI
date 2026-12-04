"""DriveGuard AI — Core FastAPI Application Entry Point.

Provides the central REST and WebSocket API gateway for the DriveGuard AI driver
vigilance monitoring system. Connects the existing Python computer vision pipeline
with modern web frontends (e.g. React / Vite) under a ₹0 local architecture.
"""

from contextlib import asynccontextmanager
import logging
from typing import AsyncGenerator, List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.health import router as health_router
from backend.api.history import router as history_router
from backend.api.session import router as session_router
from backend.api.stream import router as stream_router
from backend.api.telemetry import router as telemetry_router
from backend.services.history_service import get_history_service
from backend.services.session_manager import default_session_manager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("driveguard.backend.server")

# Standard local development origins for React / Vite / Next.js
DEFAULT_CORS_ORIGINS: List[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:8080",
    "http://127.0.0.1:8080",
]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manages application startup initialization and graceful shutdown teardown."""
    logger.info("Initializing DriveGuard AI Backend service...")
    # Startup: register shared service container in app state
    app.state.active_sessions = {}
    reconciled = get_history_service().reconcile_interrupted_sessions()
    if reconciled > 0:
        logger.info(f"Reconciled {reconciled} interrupted monitoring sessions on startup.")
    logger.info("DriveGuard AI Backend initialized successfully. Ready for client connections.")

    yield

    logger.info("Shutting down DriveGuard AI Backend service...")
    # Shutdown: cleanly terminate all active background sessions
    default_session_manager.stop_all(timeout_sec=2.0)
    logger.info("All active sessions cleanly stopped. Shutdown complete.")


def create_app(
    cors_origins: Optional[List[str]] = None,
    debug: bool = False,
) -> FastAPI:
    """Factory creating and configuring the FastAPI application instance.

    Args:
        cors_origins: Allowed CORS origins list. If None, uses DEFAULT_CORS_ORIGINS.
        debug: Whether to enable FastAPI debug mode.

    Returns:
        Configured FastAPI application instance.
    """
    app = FastAPI(
        title="DriveGuard AI — Autonomous Driver Safety System",
        description=(
            "Edge-AI driver drowsiness, distraction, and microsleep detection API "
            "integrating MediaPipe FaceMesh geometry with DriveEyeNet CNN appearance modeling."
        ),
        version="1.0.0",
        lifespan=lifespan,
        debug=debug,
    )

    # 1. CORS Middleware for Local Frontend Development
    allowed_origins = cors_origins if cors_origins is not None else DEFAULT_CORS_ORIGINS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 2. Register API Routers
    app.include_router(health_router, prefix="/api")
    app.include_router(session_router, prefix="/api")
    app.include_router(stream_router, prefix="/api")
    app.include_router(history_router, prefix="/api")
    app.include_router(telemetry_router)
    app.include_router(telemetry_router, prefix="/api")

    return app


# Default application instance for ASGI servers (uvicorn backend.server:app)
app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.server:app", host="127.0.0.1", port=8000, reload=True)

