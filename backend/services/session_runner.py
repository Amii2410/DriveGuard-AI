"""Session Runner Service for DriveGuard AI.

Orchestrates the lifecycle of a CameraStreamPipeline within a dedicated background
worker thread, managing start, stop, cancellation, and clean resource destruction
without blocking the FastAPI event loop or leaking system resources.
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Optional, Union
import uuid

from backend.adapters.alert_adapter import WebAlertDispatcher
from backend.services.history_service import HistoryService, get_history_service
from src.pipeline.alerts import (
    CompositeAlertDispatcher,
    ConsoleAlertDispatcher,
    SimulatedESP32AlertDispatcher,
)
from src.pipeline.camera_stream import CameraStreamPipeline, PipelineFrameResult
from src.pipeline.visualization import DashboardOverlay

logger = logging.getLogger("driveguard.backend.session_runner")


class SessionStatus(str, Enum):
    """Lifecycle states of an active or terminated monitoring session."""
    IDLE = "IDLE"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"
    ERROR = "ERROR"


@dataclass
class SessionConfig:
    """Configurable parameters for an inference monitoring session."""
    source: Union[int, str, Path] = 0
    """Camera index (0) or path to recorded video file."""

    is_webcam: Optional[bool] = None
    """Explicit webcam flag. If None, auto-detected from source format."""

    enable_cnn_shadow: bool = True
    """Whether to run DriveEyeNet in passive shadow mode for verification."""

    enable_calibration: bool = True
    """Whether to perform the initial 3-second neutral head-pose baseline calibration."""

    calibration_duration_sec: float = 3.0
    """Duration in seconds of neutral head pose calibration."""

    enable_display: bool = True
    """Whether to render DashboardOverlay HUD onto pipeline frame results (without GUI viewer window)."""

    landmarks_only: bool = True
    """When enable_display=True in web mode, render lightweight facial landmarks and edge glow only."""

    enable_audio_chime: bool = False
    """Host laptop audio chime. In web mode, audio alerts are bridged to the client."""

    enable_simulated_esp32: bool = True
    """Zero-cost virtual ESP32 buzzer hardware alert emulation."""

    max_frames: Optional[int] = None
    """Optional frame limit for testing or bounded replay sessions."""

    config_path: Optional[Union[str, Path]] = None
    """Optional path to custom YAML engine configuration."""


class SessionRunner:
    """Thread-safe manager executing a CameraStreamPipeline in a background worker thread."""

    def __init__(
        self,
        config: Optional[SessionConfig] = None,
        alert_dispatcher: Optional[WebAlertDispatcher] = None,
        session_id: Optional[str] = None,
        history_service: Optional[HistoryService] = None,
    ) -> None:
        """Initializes the session runner.

        Args:
            config: Optional SessionConfig instance.
            alert_dispatcher: Optional pre-configured WebAlertDispatcher.
            session_id: Optional explicit session UUID.
            history_service: Optional HistoryService instance.
        """
        self.session_id: str = session_id or str(uuid.uuid4())
        self.config: SessionConfig = config or SessionConfig()
        self.alert_dispatcher: WebAlertDispatcher = alert_dispatcher or WebAlertDispatcher()
        self.history_service: HistoryService = history_service or get_history_service()

        self._status: SessionStatus = SessionStatus.IDLE
        self._lock = threading.RLock()
        self._frame_condition = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self.pipeline: Optional[CameraStreamPipeline] = None
        self.latest_frame_result: Optional[PipelineFrameResult] = None
        self.error_message: Optional[str] = None

        self.start_wall_time: float = 0.0
        self.end_wall_time: float = 0.0
        self.frames_processed: int = 0
        self._frame_times: deque[float] = deque(maxlen=30)

    @property
    def status(self) -> SessionStatus:
        """Current session lifecycle state."""
        with self._lock:
            return self._status

    @property
    def is_active(self) -> bool:
        """Returns True if the session is currently starting or running."""
        with self._lock:
            return not self._stop_event.is_set() and self._status in (SessionStatus.STARTING, SessionStatus.RUNNING)

    def start(
        self,
        pipeline_factory: Optional[Callable[..., CameraStreamPipeline]] = None,
    ) -> bool:
        """Launches the streaming worker thread.

        Args:
            pipeline_factory: Optional factory callable returning a CameraStreamPipeline
                              (enables dependency injection for tests).

        Returns:
            True if session worker started successfully, False if already running.
        """
        with self._lock:
            if self._status in (SessionStatus.STARTING, SessionStatus.RUNNING):
                logger.warning(f"Session {self.session_id} is already active ({self._status}).")
                return False

            self._status = SessionStatus.STARTING
            self._stop_event.clear()
            self.error_message = None
            self.frames_processed = 0
            self._frame_times.clear()
            self.start_wall_time = time.time()
            self.end_wall_time = 0.0

            try:
                self.history_service.record_session_start(
                    session_id=self.session_id,
                    source=str(self.config.source),
                    start_time=self.start_wall_time,
                )
            except Exception as exc:
                logger.warning(f"Error persisting session start to history: {exc}")

            self._worker_thread = threading.Thread(
                target=self._run_loop,
                args=(pipeline_factory,),
                name=f"DriveGuard-Worker-{self.session_id[:8]}",
                daemon=True,
            )
            self._worker_thread.start()
            return True

    def stop(self, timeout_sec: float = 3.0) -> bool:
        """Signals worker cancellation and waits for graceful pipeline teardown.

        Args:
            timeout_sec: Maximum seconds to join worker thread before returning.

        Returns:
            True if stopped cleanly within timeout, False otherwise.
        """
        with self._lock:
            if self._status not in (SessionStatus.STARTING, SessionStatus.RUNNING):
                logger.info(f"Session {self.session_id} is not running (status: {self._status}).")
                return True
            self._stop_event.set()
            self._frame_condition.notify_all()

        # Signal pipeline loop gracefully without closing C++ handles concurrently
        if self.pipeline is not None:
            self.pipeline.is_running = False

        # Wait for worker thread to exit (worker thread will cleanly close pipeline in its finally block)
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout_sec)
            is_clean = not self._worker_thread.is_alive()
        else:
            is_clean = True

        # Fallback teardown only if worker thread hung and failed to exit
        if not is_clean and self.pipeline is not None:
            try:
                self.pipeline.close()
            except Exception as exc:
                logger.error(f"Error closing pipeline during session stop fallback: {exc}")

        with self._lock:
            self.end_wall_time = time.time()
            if self._status != SessionStatus.ERROR:
                self._status = SessionStatus.STOPPED

        logger.info(
            f"Session {self.session_id} stopped (clean={is_clean}, frames={self.frames_processed})."
        )
        return is_clean

    def _run_loop(
        self,
        pipeline_factory: Optional[Callable[..., CameraStreamPipeline]] = None,
    ) -> None:
        """Internal worker thread loop executing frame processing."""
        logger.info(f"Starting worker loop for session {self.session_id}...")

        ear_sum = 0.0
        ear_count = 0
        mar_sum = 0.0
        mar_count = 0
        perclos_sum = 0.0
        perclos_count = 0
        max_perclos: Optional[float] = None
        warning_count = 0
        high_risk_count = 0
        normal_seconds = 0.0
        warning_seconds = 0.0
        high_risk_seconds = 0.0
        last_frame_mono: Optional[float] = None

        try:
            # 1. Instantiate CameraStreamPipeline
            if pipeline_factory is not None:
                self.pipeline = pipeline_factory()
            else:
                # Build composite dispatcher incorporating the web adapter
                composite = CompositeAlertDispatcher()
                composite.add_dispatcher(ConsoleAlertDispatcher())
                composite.add_dispatcher(self.alert_dispatcher)
                if self.config.enable_simulated_esp32:
                    composite.add_dispatcher(SimulatedESP32AlertDispatcher(enabled=True))

                self.pipeline = CameraStreamPipeline(
                    source=self.config.source,
                    config=self.config.config_path,
                    dispatcher=composite,
                    enable_calibration=self.config.enable_calibration,
                    calibration_duration_sec=self.config.calibration_duration_sec,
                    enable_audio_chime=self.config.enable_audio_chime,
                    enable_simulated_esp32=self.config.enable_simulated_esp32,
                    is_webcam=self.config.is_webcam,
                    enable_display=self.config.enable_display,
                    overlay=(
                        DashboardOverlay(landmarks_only=self.config.landmarks_only)
                        if self.config.enable_display
                        else None
                    ),
                    viewer=None,
                    enable_cnn_shadow=self.config.enable_cnn_shadow,
                )

            with self._lock:
                self._status = SessionStatus.RUNNING

            # 2. Sequential frame iteration
            for frame_res in self.pipeline.stream_frames(max_frames=self.config.max_frames):
                if self._stop_event.is_set():
                    logger.info(f"Stop signal received in session {self.session_id}. Exiting stream.")
                    break

                now_mono = time.monotonic()
                dt_sec = max(0.0, min(1.0, now_mono - last_frame_mono)) if last_frame_mono is not None else 0.0
                last_frame_mono = now_mono

                with self._lock:
                    self.latest_frame_result = frame_res
                    self.frames_processed += 1
                    self._frame_times.append(now_mono)
                    self._frame_condition.notify_all()

                # Accumulate non-PII metrics for session analytics
                if frame_res.face_mesh_result is not None:
                    if frame_res.face_mesh_result.ear_mean is not None:
                        ear_sum += float(frame_res.face_mesh_result.ear_mean)
                        ear_count += 1
                    if frame_res.face_mesh_result.mar is not None:
                        mar_sum += float(frame_res.face_mesh_result.mar)
                        mar_count += 1
                if frame_res.risk_result is not None:
                    r_val = (
                        frame_res.risk_result.risk_level.value
                        if hasattr(frame_res.risk_result.risk_level, "value")
                        else str(frame_res.risk_result.risk_level)
                    )
                    if r_val == "HIGH_RISK":
                        high_risk_seconds += dt_sec
                    elif r_val == "WARNING":
                        warning_seconds += dt_sec
                    else:
                        normal_seconds += dt_sec

                    if frame_res.risk_result.perclos is not None:
                        p_obj = frame_res.risk_result.perclos
                        p_val = p_obj.perclos
                        if p_val is not None:
                            max_perclos = float(p_val) if max_perclos is None else max(max_perclos, float(p_val))
                            if getattr(p_obj, "is_valid", True):
                                perclos_sum += float(p_val)
                                perclos_count += 1

                # Track and persist discrete risk transitions
                if frame_res.risk_result is not None and frame_res.risk_result.state_transition is not None:
                    tr = frame_res.risk_result.state_transition
                    prev_str = tr.previous_state.value if hasattr(tr.previous_state, 'value') else str(tr.previous_state)
                    curr_str = tr.current_state.value if hasattr(tr.current_state, 'value') else str(tr.current_state)
                    if curr_str == "HIGH_RISK":
                        high_risk_count += 1
                    elif curr_str == "WARNING":
                        warning_count += 1

                    try:
                        reasons_list = [r.value if hasattr(r, 'value') else str(r) for r in tr.reasons]
                        self.history_service.record_transition(
                            session_id=self.session_id,
                            frame_idx=tr.frame_idx,
                            timestamp=tr.timestamp,
                            previous_state=prev_str,
                            current_state=curr_str,
                            reasons=reasons_list,
                            details=tr.details if hasattr(tr, 'details') else None,
                        )
                    except Exception as exc:
                        logger.warning(f"Error persisting transition to HistoryService: {exc}")

        except Exception as exc:
            logger.error(f"Fatal error in session {self.session_id} worker loop: {exc}", exc_info=True)
            with self._lock:
                self.error_message = str(exc)
                self._status = SessionStatus.ERROR
        finally:
            # 3. Guaranteed resource cleanup
            if self.pipeline is not None:
                try:
                    self.pipeline.close()
                except Exception as exc:
                    logger.error(f"Error during final pipeline teardown: {exc}")

            with self._lock:
                self.end_wall_time = time.time()
                if self._status != SessionStatus.ERROR:
                    self._status = SessionStatus.STOPPED
                self._frame_condition.notify_all()

            # 4. Persist session final statistics
            avg_ear = ear_sum / ear_count if ear_count > 0 else None
            avg_mar = mar_sum / mar_count if mar_count > 0 else None
            avg_perclos = perclos_sum / perclos_count if perclos_count > 0 else None
            final_status = "ERROR" if self.status == SessionStatus.ERROR else "COMPLETED"
            duration = (self.end_wall_time or time.time()) - (self.start_wall_time or time.time())
            fps = self.frames_processed / duration if duration > 0 else 0.0
            has_state_dur = self.frames_processed > 0

            try:
                self.history_service.record_session_end(
                    session_id=self.session_id,
                    end_time=self.end_wall_time,
                    frames_processed=self.frames_processed,
                    effective_fps=fps,
                    status=final_status,
                    warning_count=warning_count,
                    high_risk_count=high_risk_count,
                    avg_ear=avg_ear,
                    avg_mar=avg_mar,
                    max_perclos=max_perclos,
                    avg_perclos=avg_perclos,
                    normal_seconds=normal_seconds if has_state_dur else None,
                    warning_seconds=warning_seconds if has_state_dur else None,
                    high_risk_seconds=high_risk_seconds if has_state_dur else None,
                )
            except Exception as exc:
                logger.warning(f"Error persisting session end to HistoryService: {exc}")

            logger.info(
                f"Worker loop terminated for session {self.session_id}. Final status: {self.status.value}."
            )

    def get_latest_frame(
        self,
        last_frame_idx: Optional[int] = None,
        timeout_sec: float = 0.5,
    ) -> Optional[PipelineFrameResult]:
        """Returns the latest available frame different from last_frame_idx, or waits up to timeout_sec."""
        deadline = time.time() + timeout_sec
        with self._lock:
            while time.time() < deadline:
                if self.latest_frame_result is not None:
                    if last_frame_idx is None or self.latest_frame_result.frame_idx != last_frame_idx:
                        return self.latest_frame_result
                if self._stop_event.is_set() or self._status not in (SessionStatus.STARTING, SessionStatus.RUNNING):
                    return None
                remaining = max(0.001, deadline - time.time())
                self._frame_condition.wait(timeout=min(0.05, remaining))

            if self.latest_frame_result is not None:
                if last_frame_idx is None or self.latest_frame_result.frame_idx != last_frame_idx:
                    return self.latest_frame_result
            return None

    def get_status(self) -> Dict[str, Any]:
        """Returns a snapshot of current session metrics and risk state."""
        with self._lock:
            now = time.time()
            duration = (self.end_wall_time or now) - (self.start_wall_time or now)
            if len(self._frame_times) >= 2 and self._status in (SessionStatus.STARTING, SessionStatus.RUNNING):
                window_dt = self._frame_times[-1] - self._frame_times[0]
                fps = (len(self._frame_times) - 1) / window_dt if window_dt > 0 else 0.0
            else:
                fps = self.frames_processed / duration if duration > 0 else 0.0

            latest_risk = None
            smoothed_ear = None
            smoothed_mar = None
            perclos = None

            if self.latest_frame_result is not None:
                latest_risk = self.latest_frame_result.risk_result.risk_level.value
                smoothed_ear = (
                    self.latest_frame_result.face_mesh_result.ear_mean
                    if self.latest_frame_result.face_mesh_result
                    else None
                )
                smoothed_mar = (
                    self.latest_frame_result.face_mesh_result.mar
                    if self.latest_frame_result.face_mesh_result
                    else None
                )
                perclos = (
                    self.latest_frame_result.risk_result.perclos.perclos
                    if self.latest_frame_result.risk_result.perclos
                    else None
                )

            is_wc = getattr(self.pipeline, "is_webcam", None)
            if is_wc is None:
                is_wc = isinstance(self.config.source, int) or str(self.config.source).isdigit()

            return {
                "session_id": self.session_id,
                "status": self._status.value,
                "is_active": self._status in (SessionStatus.STARTING, SessionStatus.RUNNING),
                "frames_processed": self.frames_processed,
                "elapsed_seconds": round(duration, 2),
                "effective_fps": round(fps, 2),
                "latest_risk_level": latest_risk,
                "smoothed_ear": round(smoothed_ear, 4) if smoothed_ear is not None else None,
                "smoothed_mar": round(smoothed_mar, 4) if smoothed_mar is not None else None,
                "perclos": round(perclos, 4) if perclos is not None else None,
                "source": str(self.config.source),
                "is_webcam": bool(is_wc),
                "error_message": self.error_message,
            }
