"""End-to-End Workflow Integration Test for DriveGuard AI (Milestone 14).

Validates the complete workflow using real recorded YawDD video:
Start session -> MJPEG stream -> WebSocket telemetry -> Stop session -> SQLite persistence -> Analytics dashboard.
"""

import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

# Ensure matplotlib scratch cache
os.environ["MPLCONFIGDIR"] = str(Path("scratch/matplotlib_cache").resolve())
Path("scratch/matplotlib_cache").mkdir(parents=True, exist_ok=True)

from fastapi import WebSocketDisconnect
import pytest
from starlette.datastructures import Headers
from starlette.routing import Match

from backend.api.history import (
    get_analytics_summary,
    get_session_details,
    list_historic_sessions,
)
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
from backend.services.history_service import HistoryService, set_default_history_service
from backend.services.session_manager import SessionManager
from backend.services.streaming_service import StreamingService
from backend.services.telemetry_service import TelemetryService


def run_async_handler(coro) -> Any:
    """Executes an async route coroutine synchronously without loopback sockets."""
    try:
        coro.send(None)
    except StopIteration as exc:
        return exc.value
    raise RuntimeError("Coroutine did not complete synchronously.")


class E2EMockWebSocket:
    """Simulates an ASGI WebSocket connection collecting incoming JSON frames."""

    def __init__(self, max_messages: int = 4) -> None:
        self.accepted = False
        self.sent_messages: List[Dict[str, Any]] = []
        self.closed = False
        self.max_messages = max_messages
        self.headers = Headers()

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, data: Dict[str, Any]) -> None:
        if self.closed:
            raise RuntimeError("Socket closed.")
        self.sent_messages.append(data)
        if len(self.sent_messages) >= self.max_messages:
            self.closed = True
            raise WebSocketDisconnect(code=1000)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = True


@pytest.fixture
def e2e_history_service(tmp_path: Path) -> Any:
    """Provides an isolated temporary SQLite database for the E2E workflow."""
    db_file = tmp_path / "e2e_driveguard.db"
    service = HistoryService(db_path=db_file)
    set_default_history_service(service)
    yield service
    set_default_history_service(None)


def test_complete_e2e_workflow_with_recorded_video(e2e_history_service: HistoryService) -> None:
    """Executes the complete driver vigilance monitoring workflow on recorded YawDD video."""
    video_path = "data/raw/yawdd/1-FemaleNoGlasses-Normal.avi"
    assert Path(video_path).is_file(), f"Test video file not found at {video_path}"

    manager = SessionManager()
    manager.set_history_service(e2e_history_service)

    # 1. Start Session with recorded video (capped at 15 frames for quick deterministic test)
    start_req = SessionStartRequest(
        source=video_path,
        enable_cnn_shadow=True,
        enable_calibration=False,
        max_frames=15,
    )
    start_resp = run_async_handler(start_session(start_req, manager=manager))

    assert start_resp["success"] is True
    session_data = start_resp["session"]
    session_id = session_data["session_id"]
    assert session_id is not None
    assert session_data["is_active"] is True
    assert session_data["source"] == video_path
    assert session_data["is_webcam"] is False

    runner = manager.get_runner(session_id)
    assert runner is not None

    # Wait for first real video frame to be processed by MediaPipe
    initial_frame = runner.get_latest_frame(timeout_sec=5.0)
    assert initial_frame is not None, "Pipeline failed to produce initial frame from recorded video."
    assert initial_frame.face_mesh_result is not None
    assert initial_frame.face_mesh_result.face_detected is True

    # 2. Check Live MJPEG stream generation
    streaming_service = StreamingService()
    stream_resp = run_async_handler(
        live_stream(
            session_id=session_id,
            quality=70,
            manager=manager,
            streaming_service=streaming_service,
        )
    )
    assert stream_resp.status_code == 200
    assert "multipart/x-mixed-replace; boundary=frame" in stream_resp.headers["content-type"]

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
    assert b"\xff\xd8" in first_chunk  # Valid JPEG SOI marker
    chunk_iter.close() if hasattr(chunk_iter, "close") else None

    # 3. Connect WebSocket and receive real telemetry packets
    mock_ws = E2EMockWebSocket(max_messages=4)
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

    first_telem = mock_ws.sent_messages[0]
    assert first_telem["type"] == "telemetry"
    assert first_telem["session_id"] == session_id
    assert first_telem["face_detected"] is True
    assert first_telem["ear"] is not None
    assert first_telem["ear"]["mean"] is not None
    assert first_telem["mar"] is not None
    assert first_telem["head_pose"] is not None
    assert first_telem["cnn_shadow"] is not None

    # 4. Stop Session cleanly
    stop_req = SessionStopRequest(session_id=session_id)
    stop_resp = run_async_handler(stop_session(stop_req, manager=manager))
    assert stop_resp["success"] is True
    assert stop_resp["session"]["is_active"] is False

    # 5. Query SQLite session history & verify persistence
    details_resp = run_async_handler(get_session_details(session_id=session_id, service=e2e_history_service))
    assert details_resp["success"] is True
    db_session = details_resp["session"]
    assert db_session["session_id"] == session_id
    assert db_session["status"] == "COMPLETED"
    assert db_session["source"] == video_path
    assert db_session["frames_processed"] >= 1
    assert db_session["duration_seconds"] > 0
    assert db_session["avg_ear"] is not None
    assert db_session["avg_ear"] > 0

    # 6. Query Analytics Summary
    summary_resp = run_async_handler(get_analytics_summary(service=e2e_history_service))
    assert summary_resp["success"] is True
    summary = summary_resp["summary"]
    assert summary["total_sessions"] >= 1
    assert summary["total_frames_processed"] >= 1
    assert summary["overall_avg_ear"] is not None


def test_e2e_recorded_video_labeling_and_no_silent_fallback(e2e_history_service: HistoryService) -> None:
    """Verifies that recorded video sessions are explicitly labeled and do not silently fall back to webcam."""
    video_path = "data/raw/yawdd/1-FemaleNoGlasses-Normal.avi"
    manager = SessionManager()
    manager.set_history_service(e2e_history_service)

    # 1. Start recorded video session
    start_req = SessionStartRequest(
        source=video_path,
        enable_cnn_shadow=False,
        enable_calibration=False,
        max_frames=5,
    )
    start_resp = run_async_handler(start_session(start_req, manager=manager))
    assert start_resp["success"] is True
    assert start_resp["session"]["is_webcam"] is False
    assert start_resp["session"]["source"] == video_path

    # 2. Check status endpoint preserves labeling
    status_resp = run_async_handler(get_status(session_id=None, manager=manager))
    assert status_resp["success"] is True
    session_info = status_resp["session"]
    assert session_info["is_active"] is True
    assert session_info["is_webcam"] is False
    assert session_info["source"] == video_path

    # 3. Clean stop
    stop_resp = run_async_handler(stop_session(SessionStopRequest(session_id=session_info["session_id"]), manager=manager))
    assert stop_resp["success"] is True
