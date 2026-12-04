"""Live Telemetry and Risk Alerts WebSocket Endpoint for DriveGuard AI (Milestone 12E)."""

import logging

from fastapi import APIRouter, Depends, WebSocket, status

from backend.services.session_manager import SessionManager, get_session_manager
from backend.services.telemetry_service import TelemetryService, get_telemetry_service

logger = logging.getLogger("driveguard.backend.api.telemetry")

router = APIRouter(prefix="/ws", tags=["Telemetry WebSocket"])


@router.websocket("/telemetry/{session_id}")
async def telemetry_websocket(
    websocket: WebSocket,
    session_id: str,
    manager: SessionManager = Depends(get_session_manager),
    telemetry_service: TelemetryService = Depends(get_telemetry_service),
) -> None:
    """Streams real-time vigilance telemetry and risk state alerts over WebSocket.

    Connect using:
        ws://127.0.0.1:8000/ws/telemetry/{session_id}
    """
    mgr = manager if isinstance(manager, SessionManager) else get_session_manager()
    service = (
        telemetry_service
        if isinstance(telemetry_service, TelemetryService)
        else get_telemetry_service()
    )

    target_id = session_id if session_id not in ("active", "current") else mgr.active_session_id
    if target_id is None:
        target_id = session_id

    runner = mgr.get_runner(target_id)

    if runner is None:
        await websocket.accept()
        await websocket.send_json({
            "type": "error",
            "detail": f"Session '{target_id}' not found.",
        })
        await websocket.close(
            code=status.WS_1008_POLICY_VIOLATION,
            reason=f"Session '{target_id}' not found.",
        )
        return

    if not runner.is_active:
        await websocket.accept()
        await websocket.send_json({
            "type": "error",
            "detail": f"Session '{target_id}' is not active (status: {runner.status.value}).",
        })
        await websocket.close(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Session is not active.",
        )
        return

    await websocket.accept()
    await service.broadcast_session_telemetry(
        websocket=websocket,
        runner=runner,
        session_id=target_id,
    )
