"""Frontend-Backend Integration Tests for DriveGuard AI (Milestone 13B).

Validates end-to-end integration between React frontend REST/WebSocket contracts
and FastAPI backend services using mocked pipeline data (no physical webcam required).
"""

import os
from pathlib import Path
import time
from typing import Any, Dict, Generator, List, Optional

# Ensure matplotlib uses a writable scratch cache
os.environ["MPLCONFIGDIR"] = str(Path("scratch/matplotlib_cache").resolve())
Path("scratch/matplotlib_cache").mkdir(parents=True, exist_ok=True)

from fastapi import WebSocketDisconnect
import numpy as np
import pytest
from starlette.datastructures import Headers
from starlette.routing import Match

from backend.api.session import (
    SessionStartRequest,
    SessionStopRequest,
    get_status,
    start_session,
    stop_session,
)
from backend.api.stream import live_stream
from backend.api.telemetry import telemetry_websocket
from backend.server import create_app
from backend.services.session_manager import SessionManager
from backend.services.session_runner import SessionConfig, SessionRunner, SessionStatus
from backend.services.streaming_service import StreamingService
from backend.services.telemetry_service import TelemetryService
from src.classification.hybrid_eye_estimator import EyeAgreementState, ShadowModeEyeResult
from src.classification.temporal_engine import (
    PERCLOSResult,
    RiskLevel,
    StateTransition,
    TemporalFrameResult,
    TriggerReason,
)
from src.detection.face_mesh import FaceLandmarkResult
from src.detection.metrics import HeadPoseResult
from src.pipeline.camera_stream import PipelineFrameResult


# ==============================================================================
# Synchronous Async Runner & Mock WebSocket (Zero-Socket Architecture)
# ==============================================================================


def run_async_handler(coro) -> Any:
    """Executes a coroutine to completion synchronously without network sockets."""
    try:
        coro.send(None)
    except StopIteration as exc:
        return exc.value
    raise RuntimeError("Coroutine did not complete synchronously.")


class MockWebSocket:
    """Simulates an ASGI WebSocket client without network sockets."""

    def __init__(self, max_messages: Optional[int] = None) -> None:
        self.accepted = False
        self.sent_messages: List[Dict[str, Any]] = []
        self.closed = False
        self.close_code: Optional[int] = None
        self.close_reason: Optional[str] = None
        self.max_messages = max_messages
        self.headers = Headers()

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, data: Dict[str, Any]) -> None:
        if self.closed:
            raise RuntimeError("WebSocket is closed.")
        self.sent_messages.append(data)
        if self.max_messages is not None and len(self.sent_messages) >= self.max_messages:
            self.closed = True
            raise WebSocketDisconnect(code=1000)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True
        self.close_code = code
        self.close_reason = reason


class SyntheticPipeline:
    """Generates synthetic annotated frames with EAR, MAR, head pose, and transitions."""

    def __init__(self, frame_count: int = 30, transition_at: Optional[int] = 3) -> None:
        self.frame_count = frame_count
        self.transition_at = transition_at
        self.is_closed = False

    def stream_frames(self, max_frames: Optional[int] = None) -> Generator[PipelineFrameResult, None, None]:
        limit = min(self.frame_count, max_frames) if max_frames is not None else self.frame_count

        head_pose = HeadPoseResult(
            pitch=-12.5,
            yaw=4.2,
            roll=-0.5,
            rvec=np.zeros((3, 1)),
            tvec=np.zeros((3, 1)),
            success=True,
        )

        mesh_res = FaceLandmarkResult(
            face_detected=True,
            landmarks=[(100.0, 100.0)] * 468,
            landmarks_norm=[(0.5, 0.5, 0.0)] * 468,
            ear_left=0.28,
            ear_right=0.26,
            ear_mean=0.27,
            mar=0.12,
            head_pose=head_pose,
        )

        for i in range(1, limit + 1):
            if self.is_closed:
                break
            time.sleep(0.005)

            raw_frame = np.full((120, 160, 3), fill_value=50, dtype=np.uint8)

            risk_level = RiskLevel.NORMAL
            active_reasons: List[TriggerReason] = []
            transition: Optional[StateTransition] = None

            if self.transition_at is not None and i >= self.transition_at:
                risk_level = RiskLevel.WARNING
                active_reasons = [TriggerReason.SUSTAINED_EYE_CLOSURE]
                if i == self.transition_at:
                    transition = StateTransition(
                        timestamp=time.time(),
                        frame_idx=i,
                        previous_state=RiskLevel.NORMAL,
                        current_state=RiskLevel.WARNING,
                        reasons=active_reasons,
                        details={"ear": 0.18},
                    )

            risk_res = TemporalFrameResult(
                frame_idx=i,
                timestamp=time.time(),
                risk_level=risk_level,
                active_reasons=active_reasons,
                perclos=PERCLOSResult(
                    perclos=0.08,
                    window_duration_sec=60.0,
                    total_samples=300,
                    valid_samples=300,
                    closed_samples=24,
                    closure_criterion="ear < 0.25",
                    is_valid=True,
                ),
                eye_closed_duration_sec=0.0 if risk_level == RiskLevel.NORMAL else 0.55,
                is_blinking=False,
                blink_count=2,
                yawn_duration_sec=0.0,
                is_yawning=False,
                head_deviation_duration_sec=0.0,
                is_head_deviated=False,
                face_lost_duration_sec=0.0,
                state_transition=transition,
            )

            shadow_res = ShadowModeEyeResult(
                frame_idx=i,
                timestamp=time.time(),
                face_detected=True,
                ear_left=0.28,
                ear_right=0.26,
                ear_mean=0.27,
                cnn_raw_left=0.20,
                cnn_raw_right=0.22,
                cnn_raw_mean=0.21,
                cnn_smooth_left=0.20,
                cnn_smooth_right=0.22,
                cnn_smooth_mean=0.21,
                confidence_left=0.94,
                confidence_right=0.94,
                confidence_mean=0.94,
                agreement_left=EyeAgreementState.AGREE_OPEN,
                agreement_right=EyeAgreementState.AGREE_OPEN,
                agreement_mean=EyeAgreementState.AGREE_OPEN,
                is_disagreement=False,
                cnn_latency_ms=1.45,
            )

            yield PipelineFrameResult(
                frame_idx=i,
                timestamp=time.time(),
                frame=raw_frame,
                face_mesh_result=mesh_res,
                risk_result=risk_res,
                is_calibrating=False,
                is_webcam=True,
                annotated_frame=raw_frame,
                shadow_eye_result=shadow_res,
            )

    def close(self) -> None:
        self.is_closed = True


# ==============================================================================
# Integration Tests
# ==============================================================================


def test_session_lifecycle_rest_contract():
    """Verifies that session start, status check, and stop return the expected contracts."""
    manager = SessionManager()
    manager.set_pipeline_factory(lambda: SyntheticPipeline(frame_count=20))

    # 1. Start Session
    start_req = SessionStartRequest(source=0, enable_cnn_shadow=True)
    start_resp = run_async_handler(start_session(start_req, manager=manager))

    assert start_resp["success"] is True
    assert "session" in start_resp
    session_data = start_resp["session"]
    session_id = session_data["session_id"]
    assert session_id is not None
    assert session_data["is_active"] is True

    # 2. Get Status
    status_resp = run_async_handler(get_status(session_id=session_id, manager=manager))
    assert status_resp["success"] is True
    assert status_resp["session"]["session_id"] == session_id

    # 3. Stop Session
    stop_req = SessionStopRequest(session_id=session_id)
    stop_resp = run_async_handler(stop_session(stop_req, manager=manager))
    assert stop_resp["success"] is True
    assert stop_resp["session"]["is_active"] is False


def test_mjpeg_stream_generation_active_session():
    """Verifies that the live MJPEG streaming response outputs valid multipart data."""
    manager = SessionManager()
    manager.set_pipeline_factory(lambda: SyntheticPipeline(frame_count=30))

    start_req = SessionStartRequest(source=0)
    start_resp = run_async_handler(start_session(start_req, manager=manager))
    session_id = start_resp["session"]["session_id"]

    runner = manager.get_runner(session_id)
    assert runner is not None
    # Wait for the first frame
    frame = runner.get_latest_frame(timeout_sec=2.0)
    assert frame is not None

    streaming_service = StreamingService()
    stream_resp = run_async_handler(
        live_stream(session_id=session_id, quality=70, manager=manager, streaming_service=streaming_service)
    )

    assert stream_resp.status_code == 200
    assert "multipart/x-mixed-replace; boundary=frame" in stream_resp.headers["content-type"]

    # Consume first frame chunk from generator
    if hasattr(stream_resp.body_iterator, "ag_frame") and stream_resp.body_iterator.ag_frame:
        raw_iter = (
            stream_resp.body_iterator.ag_frame.f_locals.get("iterator")
            or stream_resp.body_iterator.ag_frame.f_locals.get("as_iterator")
        )
        chunk_iter = iter(raw_iter) if raw_iter is not None else iter(stream_resp.body_iterator)
    else:
        chunk_iter = iter(stream_resp.body_iterator)

    first_chunk = next(chunk_iter)
    assert first_chunk.startswith(b"--frame\r\n")
    assert b"Content-Type: image/jpeg\r\n" in first_chunk
    assert b"Content-Length: " in first_chunk
    assert b"\xff\xd8" in first_chunk  # Valid JPEG SOI marker

    chunk_iter.close() if hasattr(chunk_iter, "close") else None
    manager.stop_all(timeout_sec=1.0)


def test_websocket_telemetry_live_broadcast():
    """Verifies that WebSocket telemetry broadcasts EAR, MAR, head pose, PERCLOS, and transitions."""
    manager = SessionManager()
    manager.set_pipeline_factory(lambda: SyntheticPipeline(frame_count=30, transition_at=2))

    start_req = SessionStartRequest(source=0)
    start_resp = run_async_handler(start_session(start_req, manager=manager))
    session_id = start_resp["session"]["session_id"]

    runner = manager.get_runner(session_id)
    assert runner is not None
    # Wait for first frame to arrive
    frame = runner.get_latest_frame(timeout_sec=2.0)
    assert frame is not None

    mock_ws = MockWebSocket(max_messages=6)
    telemetry_service = TelemetryService()

    try:
        run_async_handler(
            telemetry_websocket(
                websocket=mock_ws,  # type: ignore[arg-type]
                session_id=session_id,
                manager=manager,
                telemetry_service=telemetry_service,
            )
        )
    except (StopIteration, WebSocketDisconnect):
        pass

    assert mock_ws.accepted is True
    assert len(mock_ws.sent_messages) > 0

    # Verify at least one telemetry payload
    telemetry_messages = [m for m in mock_ws.sent_messages if m.get("type") == "telemetry"]
    assert len(telemetry_messages) > 0

    first_telem = telemetry_messages[0]
    assert first_telem["session_id"] == session_id
    assert "ear" in first_telem and first_telem["ear"]["mean"] == 0.27
    assert "mar" in first_telem and first_telem["mar"] == 0.12
    assert "head_pose" in first_telem and first_telem["head_pose"]["pitch"] == -12.5
    assert "perclos" in first_telem and first_telem["perclos"]["value"] == 0.08
    assert "cnn_shadow" in first_telem and first_telem["cnn_shadow"]["agreement"] == "AGREE_OPEN"

    # Verify transition alert received
    transition_messages = [m for m in mock_ws.sent_messages if m.get("type") == "alert_transition"]
    assert len(transition_messages) > 0
    first_trans = transition_messages[0]
    assert first_trans["previous_state"] == "NORMAL"
    assert first_trans["current_state"] == "WARNING"

    manager.stop_all(timeout_sec=1.0)


def test_fastapi_routes_match_frontend_endpoints():
    """Verifies all endpoints expected by frontend services exist on FastAPI app."""
    app = create_app()

    expected_routes = [
        ("GET", "/api/health"),
        ("POST", "/api/session/start"),
        ("POST", "/api/session/stop"),
        ("GET", "/api/session/status"),
        ("GET", "/api/stream/live"),
        ("WEBSOCKET", "/ws/telemetry/test-id"),
        ("WEBSOCKET", "/api/ws/telemetry/test-id"),
    ]

    for method, path in expected_routes:
        scope_type = "websocket" if method == "WEBSOCKET" else "http"
        scope = {
            "type": scope_type,
            "method": method if scope_type == "http" else "GET",
            "path": path,
        }
        matched = False
        for route in app.router.routes:
            match_status, _ = route.matches(scope)
            if match_status == Match.FULL:
                matched = True
                break
        assert matched is True, f"Route {method} {path} not registered in FastAPI!"
