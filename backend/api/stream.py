"""Live Video Streaming REST API Endpoint for DriveGuard AI."""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse

from backend.services.session_manager import SessionManager, get_session_manager
from backend.services.streaming_service import StreamingService, get_streaming_service

logger = logging.getLogger("driveguard.backend.api.stream")

router = APIRouter(prefix="/stream", tags=["Streaming"])


@router.get(
    "/live",
    summary="Live Video MJPEG Feed",
    response_class=StreamingResponse,
    responses={
        200: {
            "content": {"multipart/x-mixed-replace; boundary=frame": {}},
            "description": "Continuous MJPEG multipart video stream.",
        },
        400: {"description": "Session is not running or no active session exists."},
        404: {"description": "Specified session ID not found."},
    },
)
async def live_stream(
    session_id: Optional[str] = Query(
        default=None,
        description="UUID of session to stream. If omitted, uses the currently active session.",
    ),
    quality: int = Query(
        default=70,
        ge=10,
        le=100,
        description="JPEG compression quality (10 to 100). Default is 70.",
    ),
    overlay: bool = Query(
        default=True,
        description="Render facial landmarks and peripheral risk glow onto streamed frames.",
    ),
    manager: SessionManager = Depends(get_session_manager),
    streaming_service: StreamingService = Depends(get_streaming_service),
) -> StreamingResponse:
    """Streams live annotated video frames from the driver monitoring pipeline via MJPEG.

    Can be rendered directly by any web browser or React component using:
        <img src="/api/stream/live?session_id=..." alt="Driver Feed" />
    """
    target_id = session_id or manager.active_session_id
    if target_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No active monitoring session found to stream. Start a session first.",
        )

    with manager._lock:
        runner = manager._sessions.get(target_id)

    if runner is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{target_id}' not found.",
        )

    if not runner.is_active:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Session '{target_id}' is not active (status: {runner.status.value}).",
        )

    show_overlay = overlay if isinstance(overlay, bool) else True

    return StreamingResponse(
        streaming_service.generate_mjpeg_stream(
            session_runner=runner,
            quality=quality,
            show_overlay=show_overlay,
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "Connection": "close",
        },
    )
