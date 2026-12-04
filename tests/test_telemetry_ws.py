"""Unit and Integration Tests for Real-Time Telemetry and Risk Alerts WebSocket API (Milestone 12E).

Covers:
- TelemetryService payload formatting (live EAR, MAR, head pose, PERCLOS, FPS, CNN shadow, risk status)
- Safe handling of missing facial landmarks / degraded frames
- Immediate state transition formatting (NORMAL -> WARNING -> HIGH_RISK)
- Bounded queue & latest-value delivery (slow client frame skipping without memory growth)
- Endpoint handling of non-existent sessions and stopped sessions (close code 1008)
- Clean session termination broadcasting (close code 1000)
- Clean client disconnection without pipeline thread interruption or memory leaks
- FastAPI application route registration for /ws/telemetry/{session_id}
"""

import os
from pathlib import Path
import time
from typing import Any, Dict, Generator, List, Optional

# Ensure matplotlib uses a writable cache directory
os.environ["MPLCONFIGDIR"] = str(Path("scratch/matplotlib_cache").resolve())
Path("scratch/matplotlib_cache").mkdir(parents=True, exist_ok=True)

from fastapi import WebSocketDisconnect
import numpy as np
import pytest
from starlette.routing import Match

from backend.api.telemetry import telemetry_websocket
from backend.server import create_app
from backend.services.session_manager import SessionManager
from backend.services.session_runner import SessionConfig, SessionRunner, SessionStatus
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
# Helper for executing async route handlers without loopback socket creation
# ==============================================================================


def run_async_handler(coro) -> Any:
    """Executes a coroutine to completion synchronously without loopback sockets."""
    try:
        coro.send(None)
    except StopIteration as exc:
        return exc.value
    raise RuntimeError("Coroutine did not complete synchronously.")


# ==============================================================================
# In-Memory Mock WebSocket for Deterministic, Zero-Socket Testing
# ==============================================================================


class MockWebSocket:
    """Simulates an ASGI WebSocket client without network sockets."""

    def __init__(self, max_messages: Optional[int] = None) -> None:
        self.accepted = False
        self.sent_messages: List[Dict[str, Any]] = []
        self.closed = False
        self.close_code: Optional[int] = None
        self.close_reason: Optional[str] = None
        self.max_messages = max_messages

    async def accept(self) -> None:
        self.accepted = True

    async def send_json(self, data: Dict[str, Any]) -> None:
        if self.closed:
            raise RuntimeError("WebSocket is closed.")
        self.sent_messages.append(data)
        if self.max_messages is not None and len(self.sent_messages) >= self.max_messages:
            self.closed = True
            raise WebSocketDisconnect(code=1000)

    async def close(self, code: int = 1000, reason: Optional[str] = None) -> None:
        self.closed = True
        self.close_code = code
        self.close_reason = reason


# ==============================================================================
# Mock Streaming Pipeline with Configurable Transitions and Shadow Telemetry
# ==============================================================================


class MockTelemetryPipeline:
    """Simulates a pipeline producing synthetic frames with landmark and shadow telemetry."""

    def __init__(
        self,
        frame_count: int = 20,
        sleep_per_frame: float = 0.005,
        transition_at_frame: Optional[int] = None,
    ) -> None:
        self.frame_count = frame_count
        self.sleep_per_frame = sleep_per_frame
        self.transition_at_frame = transition_at_frame
        self.is_closed = False

    def stream_frames(self, max_frames: Optional[int] = None) -> Generator[PipelineFrameResult, None, None]:
        limit = min(self.frame_count, max_frames) if max_frames is not None else self.frame_count

        head_pose = HeadPoseResult(
            pitch=2.50,
            yaw=-1.20,
            roll=0.80,
            rvec=np.zeros((3, 1)),
            tvec=np.zeros((3, 1)),
            success=True,
        )

        mesh_res = FaceLandmarkResult(
            face_detected=True,
            landmarks=[(100.0, 100.0)] * 468,
            landmarks_norm=[(0.5, 0.5, 0.0)] * 468,
            ear_left=0.31,
            ear_right=0.29,
            ear_mean=0.30,
            mar=0.08,
            head_pose=head_pose,
        )

        for i in range(1, limit + 1):
            if self.is_closed:
                break
            time.sleep(self.sleep_per_frame)

            raw_frame = np.full((120, 160, 3), fill_value=i * 10, dtype=np.uint8)

            risk_level = RiskLevel.NORMAL
            active_reasons: List[TriggerReason] = []
            transition: Optional[StateTransition] = None

            if self.transition_at_frame is not None and i >= self.transition_at_frame:
                risk_level = RiskLevel.WARNING
                active_reasons = [TriggerReason.SUSTAINED_EYE_CLOSURE]
                if i == self.transition_at_frame:
                    transition = StateTransition(
                        timestamp=i * 0.033,
                        frame_idx=i,
                        previous_state=RiskLevel.NORMAL,
                        current_state=RiskLevel.WARNING,
                        reasons=["SUSTAINED_EYE_CLOSURE"],
                        details={"duration_sec": 0.55},
                    )

            perclos_res = PERCLOSResult(
                perclos=0.08,
                window_duration_sec=10.0,
                total_samples=300,
                valid_samples=300,
                closed_samples=24,
                closure_criterion="ear < 0.25",
                is_valid=True,
            )

            risk_res = TemporalFrameResult(
                timestamp=i * 0.033,
                frame_idx=i,
                risk_level=risk_level,
                active_reasons=active_reasons,
                perclos=perclos_res,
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
                timestamp=i * 0.033,
                face_detected=True,
                ear_left=0.31,
                ear_right=0.29,
                ear_mean=0.30,
                cnn_raw_left=0.12,
                cnn_raw_right=0.14,
                cnn_raw_mean=0.13,
                cnn_smooth_left=0.12,
                cnn_smooth_right=0.13,
                cnn_smooth_mean=0.125,
                confidence_left=0.76,
                confidence_right=0.74,
                confidence_mean=0.75,
                agreement_left=EyeAgreementState.AGREE_OPEN,
                agreement_right=EyeAgreementState.AGREE_OPEN,
                agreement_mean=EyeAgreementState.AGREE_OPEN,
                is_disagreement=False,
                cnn_latency_ms=1.80,
            )

            yield PipelineFrameResult(
                frame_idx=i,
                timestamp=i * 0.033,
                frame=raw_frame,
                face_mesh_result=mesh_res,
                risk_result=risk_res,
                is_calibrating=False,
                is_webcam=True,
                annotated_frame=None,
                shadow_eye_result=shadow_res,
            )

    def close(self) -> None:
        self.is_closed = True


# ==============================================================================
# 1. TelemetryService Formatting Unit Tests
# ==============================================================================


def test_format_telemetry_payload_complete() -> None:
    """Tests that all required live telemetry fields are serialized cleanly to JSON."""
    service = TelemetryService()
    pipeline = MockTelemetryPipeline(frame_count=1)
    frame_res = next(pipeline.stream_frames())

    runner = SessionRunner(config=SessionConfig(max_frames=1))
    runner.start_wall_time = time.time() - 1.0
    runner.frames_processed = 30

    payload = service.format_telemetry(session_id="test-session-uuid", runner=runner, frame_res=frame_res)

    assert payload["type"] == "telemetry"
    assert payload["session_id"] == "test-session-uuid"
    assert payload["frame_idx"] == 1
    assert payload["timestamp"] == 0.033
    assert payload["face_detected"] is True
    assert payload["is_calibrating"] is False
    assert payload["risk_level"] == "NORMAL"
    assert isinstance(payload["active_reasons"], list)
    assert payload["fps"] >= 0.0

    # EAR
    assert payload["ear"] is not None
    assert payload["ear"]["left"] == 0.31
    assert payload["ear"]["right"] == 0.29
    assert payload["ear"]["mean"] == 0.30

    # MAR
    assert payload["mar"] == 0.08

    # Head Pose
    assert payload["head_pose"] is not None
    assert payload["head_pose"]["pitch"] == 2.50
    assert payload["head_pose"]["yaw"] == -1.20
    assert payload["head_pose"]["roll"] == 0.80

    # PERCLOS
    assert payload["perclos"] is not None
    assert payload["perclos"]["value"] == 0.08
    assert payload["perclos"]["is_valid"] is True
    assert payload["perclos"]["window_duration_sec"] == 10.0

    # CNN Shadow Telemetry
    assert payload["cnn_shadow"] is not None
    assert payload["cnn_shadow"]["prediction"] == 0.13
    assert payload["cnn_shadow"]["smooth_mean"] == 0.125
    assert payload["cnn_shadow"]["confidence"] == 0.75
    assert payload["cnn_shadow"]["agreement"] == "AGREE_OPEN"
    assert payload["cnn_shadow"]["is_disagreement"] is False
    assert payload["cnn_shadow"]["latency_ms"] == 1.80


def test_format_telemetry_missing_face_handling() -> None:
    """Tests that missing face landmarks serialize gracefully with null geometry."""
    service = TelemetryService()
    runner = SessionRunner()

    raw_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    mesh_res = FaceLandmarkResult(
        face_detected=False,
        landmarks=None,
        landmarks_norm=None,
        ear_left=None,
        ear_right=None,
        ear_mean=None,
        mar=None,
        head_pose=None,
    )
    risk_res = TemporalFrameResult(
        timestamp=1.0,
        frame_idx=30,
        risk_level=RiskLevel.WARNING,
        active_reasons=[TriggerReason.FACE_LOST_WARNING],
        perclos=None,
        eye_closed_duration_sec=0.0,
        is_blinking=False,
        blink_count=0,
        yawn_duration_sec=0.0,
        is_yawning=False,
        head_deviation_duration_sec=0.0,
        is_head_deviated=False,
        face_lost_duration_sec=1.5,
        state_transition=None,
    )
    frame_res = PipelineFrameResult(
        frame_idx=30,
        timestamp=1.0,
        frame=raw_frame,
        face_mesh_result=mesh_res,
        risk_result=risk_res,
        is_calibrating=False,
        is_webcam=True,
        shadow_eye_result=None,
    )

    payload = service.format_telemetry("session-123", runner, frame_res)

    assert payload["face_detected"] is False
    assert payload["risk_level"] == "WARNING"
    assert payload["active_reasons"] == ["face_lost_warning"]
    assert payload["ear"] is None
    assert payload["mar"] is None
    assert payload["head_pose"] is None
    assert payload["perclos"] is None
    assert payload["cnn_shadow"] is None


def test_format_transition_payload() -> None:
    """Tests formatting an immediate safety state transition event."""
    service = TelemetryService()
    transition = StateTransition(
        timestamp=4.567,
        frame_idx=137,
        previous_state=RiskLevel.NORMAL,
        current_state=RiskLevel.HIGH_RISK,
        reasons=["SUSTAINED_EYE_CLOSURE", "PERCLOS_HIGH_RISK"],
        details={"perclos": 0.35, "closure_sec": 1.5},
    )

    payload = service.format_transition("session-abc", transition)

    assert payload["type"] == "alert_transition"
    assert payload["session_id"] == "session-abc"
    assert payload["frame_idx"] == 137
    assert payload["timestamp"] == 4.567
    assert payload["previous_state"] == "NORMAL"
    assert payload["current_state"] == "HIGH_RISK"
    assert payload["reasons"] == ["SUSTAINED_EYE_CLOSURE", "PERCLOS_HIGH_RISK"]
    assert payload["details"]["perclos"] == 0.35
    assert "received_at" in payload


# ==============================================================================
# 2. WebSocket Endpoint Error & Lifecycle Integration Tests
# ==============================================================================


def test_ws_telemetry_unknown_session_closes_with_policy_violation() -> None:
    """Tests connecting with an unknown session ID returns error and closes with code 1008."""
    manager = SessionManager()
    ws = MockWebSocket()

    run_async_handler(
        telemetry_websocket(
            websocket=ws,
            session_id="non-existent-session-id",
            manager=manager,
        )
    )

    assert ws.accepted is True
    assert ws.closed is True
    assert ws.close_code == 1008
    assert len(ws.sent_messages) == 1
    assert ws.sent_messages[0]["type"] == "error"
    assert "not found" in ws.sent_messages[0]["detail"]


def test_ws_telemetry_stopped_session_closes_with_policy_violation() -> None:
    """Tests connecting to an inactive/stopped session returns error and closes with code 1008."""
    manager = SessionManager()
    mock_pipe = MockTelemetryPipeline(frame_count=5)
    manager.set_pipeline_factory(lambda: mock_pipe)

    start_res = manager.start_session(config=SessionConfig(max_frames=5))
    session_id = start_res["session_id"]
    manager.stop_session(session_id)

    ws = MockWebSocket()
    run_async_handler(
        telemetry_websocket(
            websocket=ws,
            session_id=session_id,
            manager=manager,
        )
    )

    assert ws.accepted is True
    assert ws.closed is True
    assert ws.close_code == 1008
    assert len(ws.sent_messages) == 1
    assert ws.sent_messages[0]["type"] == "error"
    assert "not active" in ws.sent_messages[0]["detail"]


def test_ws_telemetry_active_session_streams_telemetry() -> None:
    """Tests that active session broadcasts live telemetry and client disconnects cleanly."""
    manager = SessionManager()
    mock_pipe = MockTelemetryPipeline(frame_count=100, sleep_per_frame=0.005)
    manager.set_pipeline_factory(lambda: mock_pipe)

    start_res = manager.start_session(config=SessionConfig(max_frames=100))
    session_id = start_res["session_id"]

    # Bounded wait for initial frame production
    runner = manager._sessions[session_id]
    assert runner.get_latest_frame(timeout_sec=2.0) is not None

    # Connect client configured to receive 4 messages then cleanly disconnect
    ws = MockWebSocket(max_messages=4)
    run_async_handler(
        telemetry_websocket(
            websocket=ws,
            session_id=session_id,
            manager=manager,
        )
    )

    manager.stop_session(session_id)

    assert ws.accepted is True
    assert len(ws.sent_messages) == 4
    for msg in ws.sent_messages:
        assert msg["type"] == "telemetry"
        assert msg["session_id"] == session_id
        assert msg["frame_idx"] >= 1
        assert "ear" in msg
        assert "mar" in msg
        assert "head_pose" in msg
        assert "perclos" in msg
        assert "cnn_shadow" in msg
        assert "risk_level" in msg


def test_ws_telemetry_broadcasts_immediate_risk_transition() -> None:
    """Tests that risk state transitions are delivered as priority alert_transition events."""
    manager = SessionManager()
    # Transition occurs at frame 3
    mock_pipe = MockTelemetryPipeline(frame_count=50, sleep_per_frame=0.005, transition_at_frame=3)
    manager.set_pipeline_factory(lambda: mock_pipe)

    start_res = manager.start_session(config=SessionConfig(max_frames=50))
    session_id = start_res["session_id"]

    runner = manager._sessions[session_id]
    assert runner.get_latest_frame(timeout_sec=2.0) is not None

    ws = MockWebSocket(max_messages=6)
    run_async_handler(
        telemetry_websocket(
            websocket=ws,
            session_id=session_id,
            manager=manager,
        )
    )

    manager.stop_session(session_id)

    assert ws.accepted is True
    transition_events = [m for m in ws.sent_messages if m["type"] == "alert_transition"]
    assert len(transition_events) >= 1
    t = transition_events[0]
    assert t["previous_state"] == "NORMAL"
    assert t["current_state"] == "WARNING"
    assert "SUSTAINED_EYE_CLOSURE" in t["reasons"]


def test_ws_telemetry_session_termination_notice() -> None:
    """Tests that when an active session terminates, the client receives session_terminated and closes with 1000."""
    manager = SessionManager()
    mock_pipe = MockTelemetryPipeline(frame_count=6, sleep_per_frame=0.003)
    manager.set_pipeline_factory(lambda: mock_pipe)

    start_res = manager.start_session(config=SessionConfig(max_frames=6))
    session_id = start_res["session_id"]

    runner = manager._sessions[session_id]
    assert runner.get_latest_frame(timeout_sec=2.0) is not None

    # Client stays connected until session exhausts all 6 frames and terminates
    ws = MockWebSocket(max_messages=None)
    run_async_handler(
        telemetry_websocket(
            websocket=ws,
            session_id=session_id,
            manager=manager,
        )
    )

    assert ws.accepted is True
    assert ws.closed is True
    assert ws.close_code == 1000

    # Final message must be session_terminated
    final_msg = ws.sent_messages[-1]
    assert final_msg["type"] == "session_terminated"
    assert final_msg["session_id"] == session_id


def test_ws_telemetry_slow_client_latest_value_delivery() -> None:
    """Tests that slow consumers drop intermediate frames without memory backlog."""
    manager = SessionManager()
    mock_pipe = MockTelemetryPipeline(frame_count=100, sleep_per_frame=0.002)
    manager.set_pipeline_factory(lambda: mock_pipe)

    start_res = manager.start_session(config=SessionConfig(max_frames=100))
    session_id = start_res["session_id"]

    runner = manager._sessions[session_id]
    assert runner.get_latest_frame(timeout_sec=2.0) is not None

    # Consumer disconnects after 3 messages
    ws = MockWebSocket(max_messages=3)
    run_async_handler(
        telemetry_websocket(
            websocket=ws,
            session_id=session_id,
            manager=manager,
        )
    )

    manager.stop_session(session_id)

    assert len(ws.sent_messages) == 3
    # Verify sequential monotonic frame progression
    indices = [m["frame_idx"] for m in ws.sent_messages if m["type"] == "telemetry"]
    assert indices == sorted(indices)
    assert len(set(indices)) == len(indices)


def test_fastapi_route_registered() -> None:
    """Verifies that /ws/telemetry/{session_id} is registered in the FastAPI app."""
    app = create_app()
    scope = {"type": "websocket", "path": "/ws/telemetry/sample-session-uuid", "headers": []}
    has_match = any(r.matches(scope)[0] == Match.FULL for r in app.router.routes)
    assert has_match is True
