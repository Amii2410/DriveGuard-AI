"""Session lifecycle REST endpoints for DriveGuard AI.

Provides start, stop, and status polling for live driver monitoring sessions.
"""

import logging
from typing import Any, Dict, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from backend.services.session_manager import (
    SessionConflictError,
    SessionManager,
    SessionNotFoundError,
    get_session_manager,
)
from backend.services.session_runner import SessionConfig

logger = logging.getLogger("driveguard.backend.api.session")

router = APIRouter(prefix="/session", tags=["Session"])


# ==============================================================================
# Pydantic Schemas
# ==============================================================================


class SessionStartRequest(BaseModel):
    """Parameters for launching a camera monitoring session."""
    source: Union[int, str] = Field(
        default=0,
        description="Webcam index (0) or path to recorded test video.",
    )
    enable_cnn_shadow: bool = Field(
        default=True,
        description="Run DriveEyeNet in passive shadow-mode alongside geometric EAR.",
    )
    enable_calibration: bool = Field(
        default=True,
        description="Perform 3-second neutral head-pose baseline calibration upon startup.",
    )
    calibration_duration_sec: float = Field(
        default=3.0,
        ge=1.0,
        le=10.0,
        description="Calibration duration in seconds.",
    )
    max_frames: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional maximum frames to process (useful for benchmarks/testing).",
    )


class SessionStopRequest(BaseModel):
    """Payload to stop an active monitoring session."""
    session_id: Optional[str] = Field(
        default=None,
        description="UUID of session to stop. If omitted, stops the currently active session.",
    )


# ==============================================================================
# REST Endpoints
# ==============================================================================


@router.post(
    "/start",
    summary="Start Driver Monitoring Session",
    status_code=status.HTTP_201_CREATED,
    responses={
        201: {"description": "Session launched successfully."},
        409: {"description": "A monitoring session is already active."},
        500: {"description": "Internal failure launching camera pipeline."},
    },
)
async def start_session(
    request: SessionStartRequest,
    manager: SessionManager = Depends(get_session_manager),
) -> Dict[str, Any]:
    """Initializes and launches a new monitoring session in a dedicated background worker."""
    config = SessionConfig(
        source=request.source,
        enable_cnn_shadow=request.enable_cnn_shadow,
        enable_calibration=request.enable_calibration,
        calibration_duration_sec=request.calibration_duration_sec,
        enable_display=True,   # Render lightweight facial landmarks & edge glow for web UI toggle
        landmarks_only=True,
        enable_audio_chime=False,  # Client-side audio via Web Audio API
        enable_simulated_esp32=True,
        max_frames=request.max_frames,
    )

    try:
        session_status = manager.start_session(config=config)
        return {
            "success": True,
            "message": "Monitoring session started successfully.",
            "session": session_status,
        }
    except SessionConflictError as exc:
        logger.warning(f"Session conflict on start: {exc}")
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error(f"Failed to start monitoring session: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to initialize camera session: {exc}",
        ) from exc


@router.post(
    "/stop",
    summary="Stop Monitoring Session",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Session terminated and resources released."},
        404: {"description": "Target session not found."},
    },
)
async def stop_session(
    request: SessionStopRequest = SessionStopRequest(),
    manager: SessionManager = Depends(get_session_manager),
) -> Dict[str, Any]:
    """Gracefully cancels a running monitoring session and releases hardware resources."""
    try:
        final_status = manager.stop_session(session_id=request.session_id)
        return {
            "success": True,
            "message": "Monitoring session stopped cleanly.",
            "session": final_status,
        }
    except SessionNotFoundError as exc:
        logger.warning(f"Session not found on stop: {exc}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error(f"Error stopping session: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error stopping monitoring session: {exc}",
        ) from exc


@router.get(
    "/status",
    summary="Get Monitoring Session Status",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"description": "Current status snapshot returned."},
        404: {"description": "Specified session ID not found."},
    },
)
async def get_status(
    session_id: Optional[str] = Query(
        default=None,
        description="Optional session UUID. If omitted, returns active session status or IDLE.",
    ),
    manager: SessionManager = Depends(get_session_manager),
) -> Dict[str, Any]:
    """Polls the current execution state, frame metrics, and telemetry of a session."""
    try:
        session_status = manager.get_session_status(session_id=session_id)
        return {
            "success": True,
            "session": session_status,
        }
    except SessionNotFoundError as exc:
        logger.warning(f"Session not found on status check: {exc}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

