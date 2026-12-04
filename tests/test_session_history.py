"""Unit and Integration Tests for Session History and Analytics (Milestone 13C).

Verifies:
- SQLite schema initialization, table creation, and WAL mode
- Session start, transition logging, and end persistence
- Reconciling interrupted sessions across application restarts
- Paginated session history listing and detail inspection
- Aggregate vigilance summary metric calculations
- FastAPI REST endpoint contracts (/api/history/*)
- Integration with SessionRunner frame streaming lifecycle
"""

import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, Generator, List, Optional

# Ensure matplotlib scratch cache
os.environ["MPLCONFIGDIR"] = str(Path("scratch/matplotlib_cache").resolve())
Path("scratch/matplotlib_cache").mkdir(parents=True, exist_ok=True)

from fastapi import HTTPException
import numpy as np
import pytest
from starlette.routing import Match

from backend.api.history import (
    get_analytics_summary,
    get_session_details,
    list_historic_sessions,
)
from backend.server import create_app
from backend.services.history_service import HistoryService, set_default_history_service
from backend.services.session_manager import SessionManager
from backend.services.session_runner import SessionConfig, SessionRunner, SessionStatus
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
# Helper Mock Pipeline
# ==============================================================================


class HistoryMockPipeline:
    """Generates synthetic frames with metric variation and a risk transition."""

    def __init__(self, frame_count: int = 15, transition_at: Optional[int] = 5) -> None:
        self.frame_count = frame_count
        self.transition_at = transition_at
        self.is_closed = False

    def stream_frames(self, max_frames: Optional[int] = None) -> Generator[PipelineFrameResult, None, None]:
        limit = min(self.frame_count, max_frames) if max_frames is not None else self.frame_count

        head_pose = HeadPoseResult(
            pitch=-10.0,
            yaw=2.0,
            roll=0.0,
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
            mar=0.15,
            head_pose=head_pose,
        )

        for i in range(1, limit + 1):
            if self.is_closed:
                break
            time.sleep(0.005)

            raw_frame = np.full((120, 160, 3), fill_value=80, dtype=np.uint8)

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
                        details={"ear": 0.19},
                    )

            risk_res = TemporalFrameResult(
                frame_idx=i,
                timestamp=time.time(),
                risk_level=risk_level,
                active_reasons=active_reasons,
                state_transition=transition,
                perclos=PERCLOSResult(
                    perclos=0.12,
                    window_duration_sec=60.0,
                    total_samples=300,
                    valid_samples=300,
                    closed_samples=36,
                    closure_criterion="ear < 0.25",
                    is_valid=True,
                ),
                eye_closed_duration_sec=0.0 if risk_level == RiskLevel.NORMAL else 0.6,
                is_blinking=False,
                blink_count=1,
                yawn_duration_sec=0.0,
                is_yawning=False,
                head_deviation_duration_sec=0.0,
                is_head_deviated=False,
                face_lost_duration_sec=0.0,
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
            )

    def close(self) -> None:
        self.is_closed = True


# ==============================================================================
# Fixtures
# ==============================================================================


@pytest.fixture
def temp_history_service(tmp_path: Path) -> Generator[HistoryService, None, None]:
    """Provides a fresh isolated HistoryService backed by a temporary SQLite file."""
    db_file = tmp_path / "test_driveguard.db"
    service = HistoryService(db_path=db_file)
    set_default_history_service(service)
    yield service
    set_default_history_service(None)


# ==============================================================================
# Service Unit Tests
# ==============================================================================


def test_history_db_initialization(temp_history_service: HistoryService) -> None:
    """Tests schema creation, indexes, and initial clean state."""
    data = temp_history_service.list_sessions()
    assert data["total"] == 0
    assert len(data["sessions"]) == 0

    summary = temp_history_service.get_analytics_summary()
    assert summary["total_sessions"] == 0
    assert summary["total_duration_seconds"] == 0.0
    assert summary["overall_avg_ear"] is None
    assert summary["state_duration_summary"]["sessions_with_data"] == 0
    assert summary["state_duration_summary"]["normal_seconds"] is None


def test_record_session_lifecycle(temp_history_service: HistoryService) -> None:
    """Tests full recording lifecycle: start, transitions, and end."""
    sess_id = "test-session-001"
    start_t = time.time() - 10.0

    # 1. Start
    temp_history_service.record_session_start(sess_id, source="0", start_time=start_t)
    details = temp_history_service.get_session_details(sess_id)
    assert details is not None
    assert details["session_id"] == sess_id
    assert details["status"] == "RUNNING"
    assert details["warning_count"] == 0
    assert details["high_risk_count"] == 0

    # 2. Record transitions
    temp_history_service.record_transition(
        session_id=sess_id,
        frame_idx=15,
        timestamp=start_t + 2.0,
        previous_state="NORMAL",
        current_state="WARNING",
        reasons=["SUSTAINED_EYE_CLOSURE"],
        details={"ear": 0.21},
    )
    temp_history_service.record_transition(
        session_id=sess_id,
        frame_idx=30,
        timestamp=start_t + 4.0,
        previous_state="WARNING",
        current_state="HIGH_RISK",
        reasons=["MICRO_SLEEP"],
        details={"ear": 0.17, "closure_sec": 1.5},
    )

    details_mid = temp_history_service.get_session_details(sess_id)
    assert details_mid is not None
    assert details_mid["warning_count"] == 1
    assert details_mid["high_risk_count"] == 1
    assert len(details_mid["transitions"]) == 2

    # 3. End
    end_t = start_t + 10.0
    temp_history_service.record_session_end(
        session_id=sess_id,
        end_time=end_t,
        frames_processed=300,
        effective_fps=30.0,
        status="COMPLETED",
        warning_count=1,
        high_risk_count=1,
        avg_ear=0.295,
        avg_mar=0.110,
        max_perclos=0.18,
    )

    details_final = temp_history_service.get_session_details(sess_id)
    assert details_final is not None
    assert details_final["status"] == "COMPLETED"
    assert details_final["duration_seconds"] == 10.0
    assert details_final["frames_processed"] == 300
    assert details_final["effective_fps"] == 30.0
    assert details_final["avg_ear"] == 0.295
    assert details_final["max_perclos"] == 0.18


def test_reconcile_interrupted_sessions(temp_history_service: HistoryService) -> None:
    """Tests that unfinished sessions in RUNNING status are safely reconciled to INTERRUPTED."""
    temp_history_service.record_session_start("running-sess-1", source="0")
    temp_history_service.record_session_start("running-sess-2", source="video.mp4")

    # Reconcile
    count = temp_history_service.reconcile_interrupted_sessions()
    assert count == 2

    d1 = temp_history_service.get_session_details("running-sess-1")
    assert d1 is not None
    assert d1["status"] == "INTERRUPTED"

    d2 = temp_history_service.get_session_details("running-sess-2")
    assert d2 is not None
    assert d2["status"] == "INTERRUPTED"

    # Subsequent run should update 0
    assert temp_history_service.reconcile_interrupted_sessions() == 0


def test_list_sessions_pagination(temp_history_service: HistoryService) -> None:
    """Tests session listing ordering and pagination."""
    for i in range(1, 11):
        temp_history_service.record_session_start(f"sess-{i:02d}", source="0", start_time=100.0 + i)
        temp_history_service.record_session_end(f"sess-{i:02d}", end_time=110.0 + i, frames_processed=i * 10)

    page1 = temp_history_service.list_sessions(limit=4, offset=0)
    assert page1["total"] == 10
    assert len(page1["sessions"]) == 4
    assert page1["sessions"][0]["session_id"] == "sess-10"

    page2 = temp_history_service.list_sessions(limit=4, offset=4)
    assert len(page2["sessions"]) == 4
    assert page2["sessions"][0]["session_id"] == "sess-06"


def test_analytics_summary_calculation(temp_history_service: HistoryService) -> None:
    """Tests calculation of aggregate vigilance metrics and trends."""
    temp_history_service.record_session_start("sess-a", start_time=1000.0)
    temp_history_service.record_session_end(
        "sess-a", end_time=1060.0, frames_processed=1800, warning_count=2, high_risk_count=0, avg_ear=0.31, avg_mar=0.08
    )

    temp_history_service.record_session_start("sess-b", start_time=2000.0)
    temp_history_service.record_session_end(
        "sess-b", end_time=2120.0, frames_processed=3600, warning_count=1, high_risk_count=1, avg_ear=0.25, avg_mar=0.14
    )

    summary = temp_history_service.get_analytics_summary()
    assert summary["total_sessions"] == 2
    assert summary["total_duration_seconds"] == 180.0
    assert summary["total_frames_processed"] == 5400
    assert summary["total_warnings"] == 3
    assert summary["total_high_risks"] == 1
    assert summary["overall_avg_ear"] == 0.28
    assert len(summary["recent_sessions"]) == 2


# ==============================================================================
# REST API Tests
# ==============================================================================


def test_rest_api_history_endpoints(temp_history_service: HistoryService) -> None:
    """Tests FastAPI /api/history/sessions, details, and summary routes."""
    # Seed 1 session
    temp_history_service.record_session_start("api-sess-1", source="0", start_time=500.0)
    temp_history_service.record_transition(
        "api-sess-1", frame_idx=10, timestamp=501.0, previous_state="NORMAL", current_state="WARNING", reasons=["YAWN"]
    )
    temp_history_service.record_session_end("api-sess-1", end_time=510.0, frames_processed=300)

    # 1. GET /api/history/sessions
    resp_list = run_async_handler(list_historic_sessions(limit=10, offset=0, service=temp_history_service))
    assert resp_list["success"] is True
    assert resp_list["total"] >= 1
    assert any(s["session_id"] == "api-sess-1" for s in resp_list["sessions"])

    # 2. GET /api/history/sessions/{session_id}
    resp_det = run_async_handler(get_session_details(session_id="api-sess-1", service=temp_history_service))
    assert resp_det["success"] is True
    assert resp_det["session"]["session_id"] == "api-sess-1"
    assert len(resp_det["transitions"]) == 1
    assert resp_det["transitions"][0]["reasons"] == ["YAWN"]

    # 3. GET unknown session -> 404
    with pytest.raises(HTTPException) as exc_info:
        run_async_handler(get_session_details(session_id="non-existent-uuid", service=temp_history_service))
    assert exc_info.value.status_code == 404

    # 4. GET /api/history/summary
    resp_sum = run_async_handler(get_analytics_summary(service=temp_history_service))
    assert resp_sum["success"] is True
    assert resp_sum["summary"]["total_sessions"] >= 1

    # 5. Route registration
    app = create_app()
    expected_routes = [
        ("GET", "/api/history/sessions"),
        ("GET", "/api/history/sessions/test-id"),
        ("GET", "/api/history/summary"),
    ]
    for method, path in expected_routes:
        scope = {"type": "http", "method": method, "path": path}
        matched = any(r.matches(scope)[0] == Match.FULL for r in app.router.routes)
        assert matched is True, f"Route {method} {path} not registered in FastAPI!"


# ==============================================================================
# Pipeline & SessionRunner Integration Test
# ==============================================================================


def test_session_runner_persists_to_history(temp_history_service: HistoryService) -> None:
    """Verifies that SessionRunner automatically records session lifecycle and transitions into HistoryService."""
    sess_id = "runner-history-test"
    runner = SessionRunner(
        config=SessionConfig(source=0),
        session_id=sess_id,
        history_service=temp_history_service,
    )

    pipeline = HistoryMockPipeline(frame_count=10, transition_at=3)
    started = runner.start(pipeline_factory=lambda: pipeline)
    assert started is True

    # Wait for first frame to arrive deterministically
    frame = runner.get_latest_frame(timeout_sec=2.0)
    assert frame is not None

    runner.stop(timeout_sec=2.0)

    details = temp_history_service.get_session_details(sess_id)
    assert details is not None
    assert details["session_id"] == sess_id
    assert details["status"] == "COMPLETED"
    assert details["frames_processed"] >= 1
    assert details["normal_seconds"] is not None
    assert details["warning_seconds"] is not None


def test_history_filtering_integrity_and_webcam_preservation(temp_history_service: HistoryService) -> None:
    """Verifies non-destructive filtering preserves substantive webcam sessions while isolating sub-second probes."""
    now = time.time()
    # 1. Sub-second automated probe run (<=30 frames, <1s)
    temp_history_service.record_session_start("probe-1", source="0", start_time=now - 100)
    temp_history_service.record_session_end(
        "probe-1", end_time=now - 99.95, frames_processed=5, warning_count=0, high_risk_count=0
    )

    # 2. Substantive webcam session (must NOT be misclassified as a test!)
    temp_history_service.record_session_start("real-webcam-1", source="0", start_time=now - 50)
    temp_history_service.record_transition(
        "real-webcam-1",
        frame_idx=40,
        timestamp=now - 45,
        previous_state="NORMAL",
        current_state="WARNING",
        reasons=["yawning"],
    )
    temp_history_service.record_session_end(
        "real-webcam-1",
        end_time=now - 35,
        frames_processed=420,
        warning_count=1,
        high_risk_count=0,
        avg_ear=0.29,
        avg_mar=0.24,
        avg_perclos=0.06,
        max_perclos=0.14,
        normal_seconds=13.5,
        warning_seconds=1.5,
        high_risk_seconds=0.0,
    )

    # 3. Recorded video session
    temp_history_service.record_session_start(
        "video-1", source="data/raw/yawdd/1-FemaleNoGlasses-Yawning.avi", start_time=now - 20
    )
    temp_history_service.record_session_end(
        "video-1",
        end_time=now - 10,
        frames_processed=280,
        warning_count=0,
        high_risk_count=1,
        avg_perclos=0.12,
        max_perclos=0.31,
    )

    # All sessions still intact (non-destructive)
    all_list = temp_history_service.list_sessions(exclude_short_runs=False)
    assert all_list["total"] == 3

    # Excluding short runs keeps BOTH real webcam and recorded video, hiding only probe-1
    substantive_list = temp_history_service.list_sessions(exclude_short_runs=True)
    assert substantive_list["total"] == 2
    ids = {s["session_id"] for s in substantive_list["sessions"]}
    assert ids == {"real-webcam-1", "video-1"}

    # Source filter webcam vs video
    wc_only = temp_history_service.list_sessions(source_type="webcam", exclude_short_runs=True)
    assert wc_only["total"] == 1
    assert wc_only["sessions"][0]["session_id"] == "real-webcam-1"

    summary = temp_history_service.get_analytics_summary(exclude_short_runs=True)
    assert summary["unfiltered_total_sessions"] == 3
    assert summary["short_probe_sessions"] == 1
    assert summary["substantive_sessions"] == 2
    assert summary["source_breakdown"]["webcam_sessions"] == 1
    assert summary["source_breakdown"]["video_sessions"] == 1
    assert summary["state_duration_summary"]["sessions_with_data"] == 1
    assert summary["state_duration_summary"]["legacy_sessions_without_data"] == 1
    assert summary["state_duration_summary"]["normal_seconds"] == 13.5
    assert summary["reason_breakdown"] == [{"reason": "yawning", "count": 1}]
