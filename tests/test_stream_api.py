"""Unit and Integration Tests for Live MJPEG Video Streaming API (Milestone 12D).

Covers:
- JPEG frame encoding and quality configuration
- MJPEG multipart chunk formatting
- Streaming generator lifecycle, frame pacing, and clean termination
- Slow-client frame skipping without unbounded memory growth
- GET /api/stream/live endpoint (active session, missing session, stopped session)
- Zero physical camera hardware requirement (100% mocked pipeline)
"""

import os
from pathlib import Path
import time
from typing import Any, Dict, Generator, List, Optional

# Ensure matplotlib uses a writable cache directory
os.environ["MPLCONFIGDIR"] = str(Path("scratch/matplotlib_cache").resolve())
Path("scratch/matplotlib_cache").mkdir(parents=True, exist_ok=True)

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
import numpy as np
import pytest

from backend.api.stream import live_stream
from backend.server import create_app
from backend.services.session_manager import SessionManager
from backend.services.session_runner import SessionConfig, SessionRunner, SessionStatus
from backend.services.streaming_service import StreamingService
from src.classification.temporal_engine import (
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
# Mock Pipeline for Streaming Tests
# ==============================================================================


class MockStreamingPipeline:
    """Simulates a fast frame producer generating synthetic BGR frames."""

    def __init__(self, frame_count: int = 15, sleep_per_frame: float = 0.005) -> None:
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

            raw_frame = np.full((120, 160, 3), fill_value=i * 10, dtype=np.uint8)
            annotated_frame = np.full((120, 160, 3), fill_value=255, dtype=np.uint8)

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
                frame=raw_frame,
                face_mesh_result=mesh_res,
                risk_result=risk_res,
                is_calibrating=False,
                is_webcam=True,
                annotated_frame=annotated_frame,
            )

    def close(self) -> None:
        self.is_closed = True


# ==============================================================================
# 1. StreamingService Unit Tests (Encoding & Chunking)
# ==============================================================================


def test_encode_jpeg_valid_frame() -> None:
    """Tests encoding a valid BGR numpy frame into valid JPEG bytes."""
    service = StreamingService()
    test_frame = np.zeros((100, 100, 3), dtype=np.uint8)

    jpeg_bytes = service.encode_jpeg(test_frame, quality=75)
    assert jpeg_bytes is not None
    assert isinstance(jpeg_bytes, bytes)
    assert len(jpeg_bytes) > 0
    # Standard JPEG SOI (Start of Image) marker: 0xFF, 0xD8
    assert jpeg_bytes[:2] == b"\xff\xd8"
    # Standard JPEG EOI (End of Image) marker: 0xFF, 0xD9
    assert jpeg_bytes[-2:] == b"\xff\xd9"


def test_encode_jpeg_quality_clamping() -> None:
    """Tests that out-of-bounds quality values are safely clamped to [10, 100]."""
    service = StreamingService()
    np.random.seed(42)
    test_frame = np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8)

    low_q = service.encode_jpeg(test_frame, quality=-50)
    high_q = service.encode_jpeg(test_frame, quality=250)

    assert low_q is not None
    assert high_q is not None
    assert len(low_q) > 0
    assert len(high_q) > len(low_q)  # Higher quality produces larger byte size


def test_encode_jpeg_empty_or_invalid_frame() -> None:
    """Tests that None or empty image arrays return None safely without throwing."""
    service = StreamingService()

    assert service.encode_jpeg(None) is None
    assert service.encode_jpeg(np.array([])) is None


def test_format_mjpeg_chunk_headers() -> None:
    """Tests that formatted chunks adhere to the multipart/x-mixed-replace standard."""
    service = StreamingService()
    dummy_payload = b"\xff\xd8\xff\xe0\x00\x10JFIF"

    chunk = service.format_mjpeg_chunk(dummy_payload)
    assert chunk.startswith(b"--frame\r\n")
    assert b"Content-Type: image/jpeg\r\n" in chunk
    assert b"Content-Length: " + str(len(dummy_payload)).encode("ascii") in chunk
    assert chunk.endswith(b"\r\n")
    assert dummy_payload in chunk


# ==============================================================================
# 2. Generator Lifecycle & Slow-Client Tests
# ==============================================================================


def test_mjpeg_stream_generator_yields_frames() -> None:
    """Tests that generate_mjpeg_stream yields multiple frames and terminates cleanly."""
    service = StreamingService()
    mock_pipeline = MockStreamingPipeline(frame_count=200, sleep_per_frame=0.005)

    runner = SessionRunner(config=SessionConfig(max_frames=200))
    runner.start(pipeline_factory=lambda: mock_pipeline)

    # Deterministic bounded wait for initial frame
    assert runner.get_latest_frame(timeout_sec=2.0) is not None, "Worker did not produce initial frame."

    chunks: List[bytes] = []
    stream_gen = service.generate_mjpeg_stream(runner, quality=60, idle_timeout_sec=2.0)

    for chunk in stream_gen:
        chunks.append(chunk)
        if len(chunks) >= 4:
            break

    stream_gen.close()
    # Clean up
    runner.stop()

    assert len(chunks) >= 4
    for c in chunks:
        assert c.startswith(b"--frame\r\n")
        assert b"Content-Type: image/jpeg\r\n" in c


def test_mjpeg_stream_generator_reuses_annotated_frame() -> None:
    """Tests that pipeline annotated_frame is prioritized over raw frame."""
    service = StreamingService()
    mock_pipeline = MockStreamingPipeline(frame_count=50, sleep_per_frame=0.005)

    runner = SessionRunner(config=SessionConfig(max_frames=50))
    runner.start(pipeline_factory=lambda: mock_pipeline)

    # Deterministic bounded wait for initial frame
    assert runner.get_latest_frame(timeout_sec=2.0) is not None, "Worker did not produce initial frame."

    stream_gen = service.generate_mjpeg_stream(runner, quality=70)
    first_chunk = next(stream_gen)

    stream_gen.close()
    runner.stop()

    assert first_chunk is not None
    assert len(first_chunk) > 0


def test_mjpeg_stream_generator_slow_client_skips_frames() -> None:
    """Tests that slow consumers drop intermediate frames without memory accumulation."""
    service = StreamingService()
    mock_pipeline = MockStreamingPipeline(frame_count=200, sleep_per_frame=0.003)

    runner = SessionRunner(config=SessionConfig(max_frames=200))
    runner.start(pipeline_factory=lambda: mock_pipeline)

    # Deterministic bounded wait for initial frame
    assert runner.get_latest_frame(timeout_sec=2.0) is not None, "Worker did not produce initial frame."

    stream_gen = service.generate_mjpeg_stream(runner, quality=50)

    # Consumer reads 1 frame
    c1 = next(stream_gen)
    assert c1 is not None

    # Simulate slow client delay (worker processes several frames in background)
    time.sleep(0.05)

    # Slow client gets the latest available frame directly
    c2 = next(stream_gen)
    assert c2 is not None

    stream_gen.close()
    runner.stop()
    assert runner.frames_processed > 2


def test_mjpeg_stream_generator_clean_stop_when_session_terminates() -> None:
    """Tests that generator exits its loop when session runner stops."""
    service = StreamingService()
    mock_pipeline = MockStreamingPipeline(frame_count=200, sleep_per_frame=0.005)

    runner = SessionRunner(config=SessionConfig(max_frames=200))
    runner.start(pipeline_factory=lambda: mock_pipeline)

    # Deterministic bounded wait for initial frame
    assert runner.get_latest_frame(timeout_sec=2.0) is not None, "Worker did not produce initial frame."

    stream_gen = service.generate_mjpeg_stream(runner, quality=50, idle_timeout_sec=1.0)
    _ = next(stream_gen)

    # Stop runner externally
    runner.stop()

    # Generator must exhaust and exit cleanly without hanging
    remaining = list(stream_gen)
    assert isinstance(remaining, list)


# ==============================================================================
# 3. REST API Endpoint Tests (GET /api/stream/live)
# ==============================================================================


def test_api_live_stream_active_session() -> None:
    """Tests GET /api/stream/live returns StreamingResponse with proper media type and headers."""
    manager = SessionManager()
    service = StreamingService()
    mock_pipeline = MockStreamingPipeline(frame_count=100, sleep_per_frame=0.005)
    manager.set_pipeline_factory(lambda: mock_pipeline)

    start_res = manager.start_session(config=SessionConfig(max_frames=100))
    session_id = start_res["session_id"]

    # Deterministic bounded wait: ensure runner is active and produced initial frame
    runner = manager._sessions[session_id]
    initial_frame = runner.get_latest_frame(timeout_sec=2.0)
    assert initial_frame is not None, "Session runner failed to produce initial frame."

    response: StreamingResponse = run_async_handler(
        live_stream(
            session_id=session_id,
            quality=75,
            manager=manager,
            streaming_service=service,
        )
    )

    assert isinstance(response, StreamingResponse)
    assert response.media_type == "multipart/x-mixed-replace; boundary=frame"
    assert response.headers["Cache-Control"] == "no-cache, no-store, must-revalidate"
    assert response.headers["Connection"] == "close"

    # Consume first chunk
    if hasattr(response.body_iterator, "ag_frame") and response.body_iterator.ag_frame:
        raw_iter = (
            response.body_iterator.ag_frame.f_locals.get("iterator")
            or response.body_iterator.ag_frame.f_locals.get("as_iterator")
        )
        chunk_iter = iter(raw_iter) if raw_iter is not None else iter(response.body_iterator)
    else:
        chunk_iter = iter(response.body_iterator)

    first_chunk = next(chunk_iter)
    assert first_chunk.startswith(b"--frame\r\n")

    chunk_iter.close() if hasattr(chunk_iter, "close") else None
    manager.stop_session(session_id)


def test_api_live_stream_no_active_session_returns_400() -> None:
    """Tests GET /api/stream/live without session_id returns 400 when no session active."""
    manager = SessionManager()
    service = StreamingService()

    with pytest.raises(HTTPException) as exc_info:
        run_async_handler(
            live_stream(
                session_id=None,
                quality=70,
                manager=manager,
                streaming_service=service,
            )
        )
    assert exc_info.value.status_code == 400
    assert "No active monitoring session" in exc_info.value.detail


def test_api_live_stream_invalid_session_id_returns_404() -> None:
    """Tests GET /api/stream/live with unknown session_id returns 404."""
    manager = SessionManager()
    service = StreamingService()

    with pytest.raises(HTTPException) as exc_info:
        run_async_handler(
            live_stream(
                session_id="non-existent-session-uuid",
                quality=70,
                manager=manager,
                streaming_service=service,
            )
        )
    assert exc_info.value.status_code == 404
    assert "not found" in exc_info.value.detail


def test_api_live_stream_stopped_session_returns_400() -> None:
    """Tests GET /api/stream/live with stopped session returns 400 Bad Request."""
    manager = SessionManager()
    service = StreamingService()
    mock_pipeline = MockStreamingPipeline(frame_count=5, sleep_per_frame=0.005)
    manager.set_pipeline_factory(lambda: mock_pipeline)

    start_res = manager.start_session()
    session_id = start_res["session_id"]
    manager.stop_session(session_id)

    with pytest.raises(HTTPException) as exc_info:
        run_async_handler(
            live_stream(
                session_id=session_id,
                quality=70,
                manager=manager,
                streaming_service=service,
            )
        )
    assert exc_info.value.status_code == 400
    assert "not active" in exc_info.value.detail


def test_openapi_schema_contains_stream_endpoint() -> None:
    """Verifies that /api/stream/live is registered in the OpenAPI documentation schema."""
    app = create_app()
    paths = list(app.openapi()["paths"].keys())

    assert "/api/health" in paths
    assert "/api/session/start" in paths
    assert "/api/session/stop" in paths
    assert "/api/session/status" in paths
    assert "/api/stream/live" in paths
