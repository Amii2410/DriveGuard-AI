"""Unit and Integration Tests for DriveGuard AI Camera Session API (Milestone 12C).

Covers:
- SessionManager lifecycle, state tracking, and mutual exclusion
- POST /api/session/start (normal start, duplicate conflict prevention, startup failure)
- POST /api/session/stop (graceful teardown, resource cleanup, invalid session ID handling)
- GET /api/session/status (active polling, specific session lookup, invalid ID handling)
- Camera mocking ensuring zero physical webcam dependencies in tests
"""

import time
from typing import Any, Dict, Generator, Optional
from unittest.mock import MagicMock

from fastapi import HTTPException
import numpy as np
import pytest

from backend.api.session import (
    SessionStartRequest,
    SessionStopRequest,
    get_status,
    start_session,
    stop_session,
)
from backend.server import create_app
from backend.services.session_manager import (
    SessionConflictError,
    SessionManager,
    SessionNotFoundError,
)
from backend.services.session_runner import SessionConfig, SessionStatus
from src.classification.temporal_engine import (
    PERCLOSResult,
    RiskLevel,
    TemporalFrameResult,
)
from src.detection.face_mesh import FaceLandmarkResult
from src.pipeline.camera_stream import PipelineFrameResult


# ==============================================================================
# Helper for executing async route handlers without network socket binding
# ==============================================================================


def run_async_handler(coro) -> Any:
    """Executes a coroutine to completion synchronously without loopback sockets."""
    try:
        coro.send(None)
    except StopIteration as exc:
        return exc.value
    raise RuntimeError("Coroutine did not complete synchronously.")


# ==============================================================================
# Mock Pipeline
# ==============================================================================


class MockCameraPipeline:
    """Mock CameraStreamPipeline for testing session APIs without webcam hardware."""

    def __init__(self, frame_count: int = 20, sleep_per_frame: float = 0.005) -> None:
        self.frame_count = frame_count
        self.sleep_per_frame = sleep_per_frame
        self.is_closed = False

    def stream_frames(self, max_frames: Optional[int] = None) -> Generator[PipelineFrameResult, None, None]:
        limit = min(self.frame_count, max_frames) if max_frames is not None else self.frame_count
        mesh_res = FaceLandmarkResult(
            face_detected=True,
            landmarks=[(100.0, 100.0)] * 468,
            landmarks_norm=[(0.5, 0.5, 0.0)] * 468,
            ear_left=0.32,
            ear_right=0.31,
            ear_mean=0.315,
            mar=0.06,
            head_pose=None,
        )

        for i in range(1, limit + 1):
            if self.is_closed:
                break
            time.sleep(self.sleep_per_frame)
            risk_res = TemporalFrameResult(
                timestamp=i * 0.033,
                frame_idx=i,
                risk_level=RiskLevel.NORMAL,
                active_reasons=[],
                perclos=None,
                eye_closed_duration_sec=0.0,
                is_blinking=False,
                blink_count=0,
                yawn_duration_sec=0.0,
                is_yawning=False,
                head_deviation_duration_sec=0.0,
                is_head_deviated=False,
                face_lost_duration_sec=0.0,
                state_transition=None,
            )
            yield PipelineFrameResult(
                frame_idx=i,
                timestamp=i * 0.033,
                frame=np.zeros((60, 60, 3), dtype=np.uint8),
                face_mesh_result=mesh_res,
                risk_result=risk_res,
                is_calibrating=False,
                is_webcam=True,
            )

    def close(self) -> None:
        self.is_closed = True


# ==============================================================================
# 1. SessionManager Unit Tests
# ==============================================================================


def test_session_manager_start_and_stop() -> None:
    """Tests normal complete start, status inspection, and clean stop via SessionManager."""
    manager = SessionManager()
    mock_pipeline = MockCameraPipeline(frame_count=20, sleep_per_frame=0.005)
    manager.set_pipeline_factory(lambda: mock_pipeline)

    # 1. Initial State
    assert manager.active_session_id is None
    idle_status = manager.get_session_status()
    assert idle_status["status"] == SessionStatus.IDLE.value
    assert idle_status["is_active"] is False

    # 2. Start Session
    start_res = manager.start_session(config=SessionConfig(max_frames=20))
    session_id = start_res["session_id"]
    assert session_id is not None
    assert manager.active_session_id == session_id

    # 3. Status during execution
    time.sleep(0.05)
    status_res = manager.get_session_status(session_id)
    assert status_res["session_id"] == session_id
    assert status_res["is_active"] is True

    # 4. Stop Session
    stop_res = manager.stop_session(session_id=session_id)
    assert stop_res["session_id"] == session_id
    assert stop_res["status"] == SessionStatus.STOPPED.value
    assert manager.active_session_id is None
    assert mock_pipeline.is_closed


def test_session_manager_prevent_concurrent_sessions() -> None:
    """Tests that starting a session while another is active raises SessionConflictError."""
    manager = SessionManager()
    mock_pipeline = MockCameraPipeline(frame_count=500, sleep_per_frame=0.01)
    manager.set_pipeline_factory(lambda: mock_pipeline)

    first_res = manager.start_session()
    first_id = first_res["session_id"]

    try:
        # Attempting second session must raise conflict
        with pytest.raises(SessionConflictError) as exc_info:
            manager.start_session()
        assert "already running" in str(exc_info.value)
    finally:
        manager.stop_session(first_id)


def test_session_manager_invalid_session_ids() -> None:
    """Tests that unknown session IDs raise SessionNotFoundError."""
    manager = SessionManager()

    with pytest.raises(SessionNotFoundError):
        manager.get_session_status(session_id="non-existent-uuid-123")

    with pytest.raises(SessionNotFoundError):
        manager.stop_session(session_id="non-existent-uuid-123")

    with pytest.raises(SessionNotFoundError):
        manager.stop_session()  # No active session


def test_session_manager_startup_failure_cleanup() -> None:
    """Tests that pipeline startup errors clean up active session references."""
    manager = SessionManager()

    def failing_factory():
        raise IOError("Camera hardware busy or disconnected.")

    manager.set_pipeline_factory(failing_factory)

    start_res = manager.start_session()
    session_id = start_res["session_id"]

    # Allow worker thread to catch error
    time.sleep(0.05)

    status_res = manager.get_session_status(session_id)
    assert status_res["status"] == SessionStatus.ERROR.value
    assert status_res["error_message"] is not None
    assert "Camera hardware busy" in status_res["error_message"]

    # Active session reference is cleared
    assert manager.active_session_id is None


# ==============================================================================
# 2. REST API Route Tests
# ==============================================================================


def test_api_session_start_success() -> None:
    """Tests POST /api/session/start endpoint creates and returns new session."""
    manager = SessionManager()
    mock_pipeline = MockCameraPipeline(frame_count=10, sleep_per_frame=0.005)
    manager.set_pipeline_factory(lambda: mock_pipeline)

    req = SessionStartRequest(source=0, enable_cnn_shadow=True, max_frames=10)
    response = run_async_handler(start_session(request=req, manager=manager))

    assert response["success"] is True
    assert "session" in response
    session_data = response["session"]
    assert session_data["session_id"] is not None
    assert session_data["is_active"] is True

    # Clean up
    manager.stop_session(session_data["session_id"])


def test_api_session_start_conflict_duplicate() -> None:
    """Tests POST /api/session/start returns 409 Conflict when session already active."""
    manager = SessionManager()
    mock_pipeline = MockCameraPipeline(frame_count=500, sleep_per_frame=0.01)
    manager.set_pipeline_factory(lambda: mock_pipeline)

    req = SessionStartRequest()
    first_res = run_async_handler(start_session(request=req, manager=manager))
    first_id = first_res["session_data"] = first_res["session"]["session_id"]

    try:
        with pytest.raises(HTTPException) as exc_info:
            run_async_handler(start_session(request=req, manager=manager))
        assert exc_info.value.status_code == 409
        assert "already running" in exc_info.value.detail
    finally:
        manager.stop_session(first_id)


def test_api_session_status_query() -> None:
    """Tests GET /api/session/status returns correct telemetry and status."""
    manager = SessionManager()
    mock_pipeline = MockCameraPipeline(frame_count=20, sleep_per_frame=0.005)
    manager.set_pipeline_factory(lambda: mock_pipeline)

    # Status before any session
    idle_res = run_async_handler(get_status(session_id=None, manager=manager))
    assert idle_res["success"] is True
    assert idle_res["session"]["status"] == SessionStatus.IDLE.value

    # Start session
    start_res = manager.start_session(config=SessionConfig(max_frames=20))
    session_id = start_res["session_id"]

    time.sleep(0.05)

    # Query active session
    active_res = run_async_handler(get_status(session_id=session_id, manager=manager))
    assert active_res["success"] is True
    assert active_res["session"]["session_id"] == session_id
    assert active_res["session"]["is_active"] is True

    # Clean up
    manager.stop_session(session_id)


def test_api_session_status_not_found() -> None:
    """Tests GET /api/session/status returns 404 for non-existent session UUID."""
    manager = SessionManager()

    with pytest.raises(HTTPException) as exc_info:
        run_async_handler(get_status(session_id="bad-uuid-404", manager=manager))
    assert exc_info.value.status_code == 404


def test_api_session_stop_success() -> None:
    """Tests POST /api/session/stop cleanly terminates session and returns final status."""
    manager = SessionManager()
    mock_pipeline = MockCameraPipeline(frame_count=50, sleep_per_frame=0.005)
    manager.set_pipeline_factory(lambda: mock_pipeline)

    start_res = manager.start_session()
    session_id = start_res["session_id"]

    time.sleep(0.03)

    req = SessionStopRequest(session_id=session_id)
    stop_res = run_async_handler(stop_session(request=req, manager=manager))

    assert stop_res["success"] is True
    assert stop_res["session"]["status"] == SessionStatus.STOPPED.value
    assert mock_pipeline.is_closed


def test_api_session_stop_not_found() -> None:
    """Tests POST /api/session/stop returns 404 for unknown session ID."""
    manager = SessionManager()

    req = SessionStopRequest(session_id="unknown-id-404")
    with pytest.raises(HTTPException) as exc_info:
        run_async_handler(stop_session(request=req, manager=manager))
    assert exc_info.value.status_code == 404


def test_openapi_schema_contains_session_endpoints() -> None:
    """Verifies all session routes are registered in the FastAPI application schema."""
    app = create_app()
    paths = list(app.openapi()["paths"].keys())

    assert "/api/health" in paths
    assert "/api/session/start" in paths
    assert "/api/session/stop" in paths
    assert "/api/session/status" in paths

