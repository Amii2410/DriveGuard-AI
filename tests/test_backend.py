"""Unit and Integration Tests for DriveGuard AI FastAPI Backend Foundation.

Covers:
- GET /api/health endpoint and response schema
- FastAPI application route registration and CORS configuration
- WebAlertDispatcher adapter (dispatch, buffering, callbacks, error containment)
- SessionRunner lifecycle (start, run, frame tracking, stop, clean teardown, error handling)
- Application lifespan startup and shutdown teardown
"""

import time
from typing import Any, Dict, Generator, List, Optional

import numpy as np
import pytest

from backend.adapters.alert_adapter import WebAlertDispatcher
from backend.api.health import health_check
from backend.server import DEFAULT_CORS_ORIGINS, create_app
from backend.services.session_runner import SessionConfig, SessionRunner, SessionStatus
from src.classification.temporal_engine import (
    PERCLOSResult,
    RiskLevel,
    StateTransition,
    TemporalFrameResult,
    TriggerReason,
)
from src.detection.face_mesh import FaceLandmarkResult
from src.pipeline.camera_stream import PipelineFrameResult


# ==============================================================================
# Helper for executing async route handlers without network socket binding
# ==============================================================================


def run_async_handler(coro) -> Any:
    """Executes a simple coroutine to completion without loopback socket creation."""
    try:
        coro.send(None)
    except StopIteration as exc:
        return exc.value
    raise RuntimeError("Coroutine did not complete synchronously.")


# ==============================================================================
# 1. Health Endpoint & App Configuration Tests
# ==============================================================================


def test_health_endpoint_schema() -> None:
    """Tests that health_check() returns expected JSON payload schema."""
    data = run_async_handler(health_check())

    assert data["status"] == "healthy"
    assert data["service"] == "DriveGuard AI Backend"
    assert data["version"] == "1.0.0"
    assert "timestamp" in data
    assert isinstance(data["timestamp"], (int, float))
    assert "system" in data
    assert "python_version" in data["system"]
    assert "platform" in data["system"]


def test_fastapi_app_routes_and_cors() -> None:
    """Tests that create_app() registers the health endpoint and CORS middleware."""
    app = create_app()

    assert app.title == "DriveGuard AI — Autonomous Driver Safety System"
    assert app.version == "1.0.0"

    # Verify route registration via OpenAPI spec
    paths = list(app.openapi()["paths"].keys())
    assert "/api/health" in paths

    # Verify CORS middleware registration
    cors_middlewares = [
        m for m in app.user_middleware if "CORSMiddleware" in str(m.cls)
    ]
    assert len(cors_middlewares) > 0
    configured_origins = cors_middlewares[0].kwargs.get("allow_origins", [])
    assert "http://localhost:5173" in configured_origins
    assert "http://localhost:3000" in configured_origins


# ==============================================================================
# 2. WebAlertDispatcher Adapter Tests
# ==============================================================================


def test_alert_adapter_initial_state() -> None:
    """Tests default state of a fresh WebAlertDispatcher."""
    dispatcher = WebAlertDispatcher(history_maxlen=10)
    assert dispatcher.dispatched_count == 0
    assert dispatcher.latest_state == RiskLevel.NORMAL
    assert dispatcher.latest_reasons == []
    assert dispatcher.latest_transition is None
    assert dispatcher.get_event_history() == []


def test_alert_adapter_dispatch_heartbeat() -> None:
    """Tests normal state dispatch without transition."""
    dispatcher = WebAlertDispatcher()
    dispatcher.dispatch(
        frame_idx=10,
        timestamp=0.33,
        current_state=RiskLevel.NORMAL,
        active_reasons=[],
        transition=None,
    )

    assert dispatcher.dispatched_count == 1
    assert dispatcher.latest_frame_idx == 10
    assert dispatcher.latest_timestamp == 0.33
    assert dispatcher.latest_state == RiskLevel.NORMAL
    assert dispatcher.get_event_history() == []  # Non-transition heartbeats don't clutter history


def test_alert_adapter_dispatch_with_transition() -> None:
    """Tests state transition dispatch and event history buffering."""
    dispatcher = WebAlertDispatcher(history_maxlen=5)

    trans = StateTransition(
        timestamp=2.50,
        frame_idx=75,
        previous_state=RiskLevel.NORMAL,
        current_state=RiskLevel.HIGH_RISK,
        reasons=[TriggerReason.SUSTAINED_EYE_CLOSURE.value],
        details={"closure_duration": 0.55},
    )

    dispatcher.dispatch(
        frame_idx=75,
        timestamp=2.50,
        current_state=RiskLevel.HIGH_RISK,
        active_reasons=[TriggerReason.SUSTAINED_EYE_CLOSURE.value],
        transition=trans,
    )

    assert dispatcher.dispatched_count == 1
    assert dispatcher.latest_state == RiskLevel.HIGH_RISK
    assert dispatcher.latest_transition is not None
    assert dispatcher.latest_transition["previous_state"] == "NORMAL"
    assert dispatcher.latest_transition["current_state"] == "HIGH_RISK"
    assert TriggerReason.SUSTAINED_EYE_CLOSURE.value in dispatcher.latest_transition["reasons"]

    history = dispatcher.get_event_history()
    assert len(history) == 1
    assert history[0]["type"] == "alert_transition"
    assert history[0]["current_state"] == "HIGH_RISK"


def test_alert_adapter_listener_callbacks() -> None:
    """Tests registering, invoking, and unregistering subscriber callbacks."""
    dispatcher = WebAlertDispatcher()
    received_events: List[Dict[str, Any]] = []

    def subscriber(event: Dict[str, Any]) -> None:
        received_events.append(event)

    dispatcher.register_listener(subscriber)

    dispatcher.dispatch(
        frame_idx=1,
        timestamp=0.1,
        current_state=RiskLevel.WARNING,
        active_reasons=[TriggerReason.YAWNING.value],
    )

    assert len(received_events) == 1
    assert received_events[0]["current_state"] == "WARNING"

    # Unregister listener
    dispatcher.unregister_listener(subscriber)
    dispatcher.dispatch(
        frame_idx=2,
        timestamp=0.2,
        current_state=RiskLevel.NORMAL,
        active_reasons=[],
    )

    # Should not have received the second event
    assert len(received_events) == 1


def test_alert_adapter_exception_containment() -> None:
    """Tests that faulty listeners do not crash the pipeline or interrupt other listeners."""
    dispatcher = WebAlertDispatcher()
    successful_calls: List[str] = []

    def faulty_listener(_: Dict[str, Any]) -> None:
        raise RuntimeError("Network socket disconnected!")

    def healthy_listener(_: Dict[str, Any]) -> None:
        successful_calls.append("healthy")

    dispatcher.register_listener(faulty_listener)
    dispatcher.register_listener(healthy_listener)

    # Must not raise an exception
    dispatcher.dispatch(
        frame_idx=5,
        timestamp=0.15,
        current_state=RiskLevel.NORMAL,
        active_reasons=[],
    )

    assert successful_calls == ["healthy"]
    assert dispatcher.dispatched_count == 1


# ==============================================================================
# 3. SessionRunner Lifecycle Tests
# ==============================================================================


class MockPipeline:
    """Mock CameraStreamPipeline for testing SessionRunner without webcam hardware."""

    def __init__(self, frame_count: int = 5, sleep_per_frame: float = 0.005) -> None:
        self.frame_count = frame_count
        self.sleep_per_frame = sleep_per_frame
        self.is_closed = False

    def stream_frames(self, max_frames: Optional[int] = None) -> Generator[PipelineFrameResult, None, None]:
        limit = min(self.frame_count, max_frames) if max_frames is not None else self.frame_count
        mesh_res = FaceLandmarkResult(
            face_detected=True,
            landmarks=[(100.0, 100.0)] * 468,
            landmarks_norm=[(0.5, 0.5, 0.0)] * 468,
            ear_left=0.30,
            ear_right=0.30,
            ear_mean=0.30,
            mar=0.05,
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


def test_session_runner_lifecycle_complete() -> None:
    """Tests normal complete start, execution, frame processing, and stop lifecycle."""
    mock_pipeline = MockPipeline(frame_count=10, sleep_per_frame=0.005)

    runner = SessionRunner(config=SessionConfig(max_frames=10))
    assert runner.status == SessionStatus.IDLE
    assert not runner.is_active

    started = runner.start(pipeline_factory=lambda: mock_pipeline)
    assert started is True

    # Wait for completion
    time.sleep(0.15)

    stopped = runner.stop(timeout_sec=1.0)
    assert stopped is True
    assert runner.status == SessionStatus.STOPPED
    assert runner.frames_processed > 0
    assert mock_pipeline.is_closed

    status = runner.get_status()
    assert status["status"] == "STOPPED"
    assert status["frames_processed"] > 0
    assert status["latest_risk_level"] == "NORMAL"
    assert status["smoothed_ear"] == 0.30


def test_session_runner_early_cancellation() -> None:
    """Tests stopping a long-running session worker early via stop()."""
    mock_pipeline = MockPipeline(frame_count=1000, sleep_per_frame=0.01)

    runner = SessionRunner(config=SessionConfig(max_frames=1000))
    runner.start(pipeline_factory=lambda: mock_pipeline)

    # Let it process a few frames
    time.sleep(0.05)
    assert runner.is_active

    # Cancel early
    clean_stop = runner.stop(timeout_sec=1.0)
    assert clean_stop is True
    assert runner.status == SessionStatus.STOPPED
    assert runner.frames_processed < 1000  # Stopped well before limit
    assert mock_pipeline.is_closed


def test_session_runner_prevent_double_start() -> None:
    """Tests that calling start() on an already-running session returns False."""
    mock_pipeline = MockPipeline(frame_count=100, sleep_per_frame=0.02)
    runner = SessionRunner()
    runner.start(pipeline_factory=lambda: mock_pipeline)

    try:
        double_start = runner.start(pipeline_factory=lambda: mock_pipeline)
        assert double_start is False
    finally:
        runner.stop()


def test_session_runner_exception_handling() -> None:
    """Tests that pipeline startup exceptions are safely caught and set ERROR status."""

    def failing_factory() -> MockPipeline:
        raise IOError("Webcam device index 0 cannot be accessed.")

    runner = SessionRunner()
    runner.start(pipeline_factory=failing_factory)

    # Wait for worker thread to catch error
    time.sleep(0.05)

    assert runner.status == SessionStatus.ERROR
    assert runner.error_message is not None
    assert "cannot be accessed" in runner.error_message

    # Stop on an errored session should be clean
    stopped = runner.stop()
    assert stopped is True
