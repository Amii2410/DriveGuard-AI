"""Health check and service status REST endpoint for DriveGuard AI backend."""

import platform
import sys
import time
from typing import Any, Dict

from fastapi import APIRouter

from backend.services.session_manager import get_session_manager

router = APIRouter(tags=["Health"])


@router.get("/health", summary="Service Health and Status")
async def health_check() -> Dict[str, Any]:
    """Returns the operational status of the DriveGuard AI backend service."""
    active_id = get_session_manager().active_session_id
    return {
        "status": "healthy",
        "service": "DriveGuard AI Backend",
        "version": "1.0.0",
        "engine": "TemporalRiskEngine + DriveEyeNet (Shadow)",
        "active_sessions": 1 if active_id is not None else 0,
        "timestamp": time.time(),
        "system": {
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
        },
    }

