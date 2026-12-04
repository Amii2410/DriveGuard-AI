"""Real-Time Camera Stream and Video Playback Inference Pipeline for DriveGuard AI.

Integrates:
- Configurable VideoCapture (live webcam or video file) with safe error handling
- MediaPipe FaceMesh detection and EAR / MAR extraction
- 3-second neutral head-pose baseline calibration
- Deterministic TemporalRiskEngine driver state classification
- Pluggable alert dispatching (Console logging, optional audio chime)
- Zero-memory frame streaming (single-frame buffer)
"""

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, Generator, List, Optional, Union

import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.classification.temporal_engine import (
    RiskLevel,
    TemporalEngineConfig,
    TemporalFrameResult,
    TemporalRiskEngine,
)
from src.classification.hybrid_eye_estimator import HybridEyeEstimator, ShadowModeEyeResult
from src.detection.eye_cropper import EyeCropExtractor
from src.detection.face_mesh import FaceLandmarkResult, FaceMeshDetector
from src.models.eye_classifier_inference import EyeStateClassifierInference
from src.pipeline.alerts import (
    AudioChimeDispatcher,
    BaseAlertDispatcher,
    CompositeAlertDispatcher,
    ConsoleAlertDispatcher,
    SimulatedESP32AlertDispatcher,
)
from src.pipeline.calibration import CalibrationResult, HeadPoseCalibrator
from src.pipeline.visualization import DashboardOverlay, DashboardViewer

logger = logging.getLogger("driveguard.pipeline")


@dataclass(frozen=True)
class PipelineFrameResult:
    """Comprehensive snapshot emitted for each processed frame."""
    frame_idx: int
    """0-indexed sequential frame number."""

    timestamp: float
    """Elapsed streaming time in seconds (wall-clock for webcam, container time for video)."""

    frame: np.ndarray
    """Current image array in BGR format."""

    face_mesh_result: FaceLandmarkResult
    """Facial landmarks, EAR, MAR, and solvePnP head-pose result."""

    risk_result: TemporalFrameResult
    """Current risk level, active alert reasons, PERCLOS, and state transitions."""

    is_calibrating: bool
    """Whether initial head-pose calibration is currently active."""

    is_webcam: bool
    """True if processing live webcam hardware, False if replaying video file."""

    annotated_frame: Optional[np.ndarray] = None
    """Rendered visualization overlay frame if display/visualization was enabled."""

    simulated_device_status: Optional[str] = None
    """Status description of simulated ESP32 buzzer hardware (e.g. '[SIMULATED ESP32: BUZZER OFF]')."""

    shadow_eye_result: Optional[ShadowModeEyeResult] = None
    """Shadow-mode CNN and EAR agreement telemetry (Milestone 8, Stage 1)."""


class CameraStreamPipeline:
    """End-to-end streaming inference pipeline."""

    def __init__(
        self,
        source: Union[int, str, Path] = 0,
        config: Optional[Union[Dict[str, Any], str, Path, TemporalEngineConfig]] = None,
        detector: Optional[FaceMeshDetector] = None,
        engine: Optional[TemporalRiskEngine] = None,
        dispatcher: Optional[BaseAlertDispatcher] = None,
        calibrator: Optional[HeadPoseCalibrator] = None,
        enable_calibration: bool = True,
        calibration_duration_sec: float = 3.0,
        enable_audio_chime: bool = True,
        enable_simulated_esp32: bool = True,
        is_webcam: Optional[bool] = None,
        enable_display: bool = False,
        overlay: Optional[DashboardOverlay] = None,
        viewer: Optional[DashboardViewer] = None,
        enable_cnn_shadow: bool = False,
        cnn_checkpoint_path: Optional[Union[str, Path]] = "checkpoints/eye_state/best_model.pt",
        eye_cropper: Optional[EyeCropExtractor] = None,
        eye_classifier: Optional[EyeStateClassifierInference] = None,
        hybrid_estimator: Optional[HybridEyeEstimator] = None,
    ) -> None:
        """Initializes the camera stream pipeline.

        Args:
            source: Integer device index (e.g. 0 for primary webcam) or video file path.
            config: Configuration dictionary, path to YAML file, or TemporalEngineConfig.
            detector: Optional pre-configured FaceMeshDetector instance.
            engine: Optional pre-configured TemporalRiskEngine instance.
            dispatcher: Optional custom BaseAlertDispatcher instance.
            calibrator: Optional custom HeadPoseCalibrator instance.
            enable_calibration: Whether to perform initial 3-second head pose calibration.
            calibration_duration_sec: Duration of initial neutral calibration in seconds.
            enable_audio_chime: Whether to enable auditory chime alerts.
            enable_simulated_esp32: Whether to enable zero-cost simulated ESP32 buzzer hardware alerts (default: True).
            is_webcam: Explicitly declare whether source is webcam. If None, auto-detected.
            enable_display: Whether to render and display real-time OpenCV HUD overlay window.
            overlay: Optional custom DashboardOverlay instance.
            viewer: Optional custom DashboardViewer instance.
            enable_cnn_shadow: Whether to run DriveEyeNet in passive shadow-mode (Milestone 8, Stage 1).
            cnn_checkpoint_path: Path to best_model.pt for shadow-mode inference.
            eye_cropper: Optional custom EyeCropExtractor instance.
            eye_classifier: Optional custom EyeStateClassifierInference instance.
            hybrid_estimator: Optional custom HybridEyeEstimator instance.
        """
        self.source = source

        # Determine webcam vs video file mode
        if is_webcam is not None:
            self.is_webcam = is_webcam
        else:
            if isinstance(source, int):
                self.is_webcam = True
            elif isinstance(source, str) and source.isdigit():
                self.source = int(source)
                self.is_webcam = True
            else:
                self.is_webcam = False

        # Load or assign configuration
        if isinstance(config, TemporalEngineConfig):
            self.config = config
        elif isinstance(config, (str, Path)):
            self.config = TemporalEngineConfig.from_yaml(config)
        elif isinstance(config, dict):
            # Extract from dictionary
            self.config = TemporalEngineConfig()
        else:
            default_yaml = Path("configs/default_config.yaml")
            if default_yaml.is_file():
                self.config = TemporalEngineConfig.from_yaml(default_yaml)
            else:
                self.config = TemporalEngineConfig()

        # Initialize detector
        self.detector = detector or FaceMeshDetector(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
        )

        # Initialize temporal engine
        self.engine = engine or TemporalRiskEngine(self.config)

        # Initialize alert dispatcher
        if dispatcher is not None:
            self.dispatcher = dispatcher
        else:
            composite = CompositeAlertDispatcher()
            composite.add_dispatcher(ConsoleAlertDispatcher())
            if enable_audio_chime:
                composite.add_dispatcher(AudioChimeDispatcher(enabled=True))
            if enable_simulated_esp32:
                composite.add_dispatcher(SimulatedESP32AlertDispatcher(enabled=True))
            self.dispatcher = composite

        # Initialize head pose calibrator
        if calibrator is not None:
            self.calibrator = calibrator
        else:
            self.calibrator = HeadPoseCalibrator(
                duration_sec=calibration_duration_sec,
                enabled=enable_calibration,
                default_baseline_yaw=self.config.baseline_yaw_deg,
                default_baseline_pitch=self.config.baseline_pitch_deg,
            )

        # Initialize visualization overlay and viewer
        self.enable_display = enable_display
        if self.enable_display:
            self.overlay = overlay or DashboardOverlay()
            self.viewer = viewer or DashboardViewer()
        else:
            self.overlay = overlay
            self.viewer = viewer

        # Initialize Shadow-Mode CNN (Milestone 8, Stage 1)
        self.enable_cnn_shadow = enable_cnn_shadow
        self.cnn_checkpoint_path = Path(cnn_checkpoint_path) if cnn_checkpoint_path else None
        self.eye_cropper = eye_cropper
        self.eye_classifier = eye_classifier
        self.hybrid_estimator = hybrid_estimator

        if self.enable_cnn_shadow:
            if self.eye_cropper is None:
                self.eye_cropper = EyeCropExtractor()
            if self.eye_classifier is None:
                if self.cnn_checkpoint_path and self.cnn_checkpoint_path.is_file():
                    try:
                        self.eye_classifier = EyeStateClassifierInference(
                            checkpoint_path=self.cnn_checkpoint_path,
                            num_threads=2,
                        )
                    except Exception as exc:
                        logger.warning(
                            f"Could not load DriveEyeNet checkpoint '{self.cnn_checkpoint_path}' ({exc}). "
                            "Running with CNN shadow mode disabled."
                        )
                        self.enable_cnn_shadow = False
                else:
                    logger.warning(
                        f"DriveEyeNet checkpoint '{self.cnn_checkpoint_path}' does not exist. "
                        "Running with CNN shadow mode disabled."
                    )
                    self.enable_cnn_shadow = False

            if self.enable_cnn_shadow and self.hybrid_estimator is None:
                self.hybrid_estimator = HybridEyeEstimator(ear_threshold=self.config.ear_threshold)

        self._cap: Optional[cv2.VideoCapture] = None
        self.nominal_fps: float = self.config.nominal_fps
        self.frame_count: int = 0
        self.is_running: bool = False

    def open(self) -> None:
        """Opens video capture device or file handle."""
        if self._cap is not None and self._cap.isOpened():
            return

        if not self.is_webcam:
            video_file = Path(str(self.source))
            if not video_file.is_file():
                raise FileNotFoundError(f"Video file not found: {video_file}")
            self._cap = cv2.VideoCapture(str(video_file))
        else:
            if sys.platform.startswith("win"):
                self._cap = cv2.VideoCapture(int(self.source), cv2.CAP_DSHOW)
                if not self._cap.isOpened():
                    self._cap.release()
                    self._cap = cv2.VideoCapture(int(self.source))
            else:
                self._cap = cv2.VideoCapture(int(self.source))

        if not self._cap.isOpened():
            target_desc = f"webcam device [{self.source}]" if self.is_webcam else f"video file [{self.source}]"
            raise IOError(f"Could not open video stream for {target_desc}.")

        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        if fps > 0:
            self.nominal_fps = fps

        logger.info(
            f"Opened stream: mode={'WEBCAM' if self.is_webcam else 'VIDEO_FILE'}, "
            f"source={self.source}, nominal_fps={self.nominal_fps:.2f}"
        )

    def close(self) -> None:
        """Releases video capture hardware and internal detector resources."""
        self.is_running = False
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as exc:
                logger.error(f"Error releasing VideoCapture: {exc}")
            self._cap = None

        if self.detector is not None:
            try:
                self.detector.close()
            except Exception as exc:
                logger.error(f"Error closing FaceMeshDetector: {exc}")

        if self.dispatcher is not None:
            try:
                self.dispatcher.close()
            except Exception as exc:
                logger.error(f"Error closing AlertDispatcher: {exc}")

        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception as exc:
                logger.error(f"Error closing DashboardViewer: {exc}")

    def __enter__(self) -> "CameraStreamPipeline":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def stream_frames(
        self,
        max_frames: Optional[int] = None,
    ) -> Generator[PipelineFrameResult, None, None]:
        """Streams, processes, and yields frames sequentially without memory accumulation.

        Args:
            max_frames: Optional maximum number of frames to process before terminating.

        Yields:
            PipelineFrameResult: Dataclass containing image, face mesh results, and risk assessment.
        """
        self.open()
        assert self._cap is not None

        self.is_running = True
        frame_idx = 0
        start_wall_time = time.monotonic()
        next_frame_deadline: Optional[float] = None

        try:
            while self.is_running:
                if max_frames is not None and frame_idx >= max_frames:
                    logger.info(f"Reached configured frame limit: {max_frames} frames.")
                    break

                frame_start_time = time.monotonic()
                ret, frame = self._cap.read()
                if not ret or frame is None:
                    # Video EOF or Camera disconnected
                    if self.is_webcam:
                        logger.warning("Camera read returned empty frame or hardware disconnected.")
                        break
                    else:
                        # For continuous live monitoring, loop video file seamlessly back to beginning
                        if max_frames is None:
                            logger.info("Reached end of video file stream. Looping video for continuous monitoring.")
                            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ret, frame = self._cap.read()
                            if not ret or frame is None:
                                break
                        else:
                            logger.info("Reached end of video file stream.")
                            break

                # Consistent timestamp calculation (monotonically increasing)
                if self.is_webcam or max_frames is None:
                    # Live camera or continuous video playback: strictly driven by real-world wall clock elapsed time
                    timestamp = time.monotonic() - start_wall_time
                else:
                    # Bounded video file test: preserve container hardware playback clock
                    pos_msec = self._cap.get(cv2.CAP_PROP_POS_MSEC)
                    if pos_msec > 0:
                        timestamp = pos_msec / 1000.0
                    elif self.nominal_fps > 0:
                        timestamp = frame_idx / self.nominal_fps
                    else:
                        timestamp = 0.0

                # 1. Facial Landmark Detection (MediaPipe FaceMesh)
                mesh_res = self.detector.process_frame(frame, is_rgb=False)

                # 2. Initial Head-Pose Calibration
                is_calibrating = self.calibrator.is_calibrating
                calib_event = self.calibrator.update(
                    timestamp=timestamp,
                    head_pose=mesh_res.head_pose,
                    face_detected=mesh_res.face_detected,
                )
                if calib_event is not None:
                    # Calibration completed on this frame: apply calibrated baseline to risk engine
                    self.engine.config.baseline_yaw_deg = calib_event.baseline_yaw_deg
                    self.engine.config.baseline_pitch_deg = calib_event.baseline_pitch_deg

                # 3. Stage 1 Shadow-Mode CNN Inference (Passive observation, zero risk-engine influence)
                shadow_res: Optional[ShadowModeEyeResult] = None
                if self.enable_cnn_shadow and self.eye_cropper and self.eye_classifier and self.hybrid_estimator:
                    try:
                        if mesh_res.face_detected:
                            dual_crops = self.eye_cropper.extract_crops(frame, mesh_res)
                            infer_res = self.eye_classifier.predict(dual_crops.batched_tensor, dual_crops.active_sides)
                            shadow_res = self.hybrid_estimator.update(timestamp, frame_idx, mesh_res, infer_res)
                        else:
                            shadow_res = self.hybrid_estimator.update_missing_face(timestamp, frame_idx)
                    except Exception as exc:
                        logger.error(f"Error during CNN shadow-mode execution: {exc}")
                        shadow_res = None

                # 4. Temporal Risk Assessment (Driven SOLELY by geometric EAR and FaceMesh)
                # Suppress head-pose deviation alerts until initial baseline calibration completes.
                risk_res = self.engine.process_face_mesh_result(
                    frame_idx=frame_idx,
                    timestamp=timestamp,
                    result=mesh_res,
                    evaluate_head_pose=not is_calibrating,
                )

                # 5. Alert Dispatching
                active_str_reasons = [r.value for r in risk_res.active_reasons]
                self.dispatcher.dispatch(
                    frame_idx=frame_idx,
                    timestamp=timestamp,
                    current_state=risk_res.risk_level,
                    active_reasons=active_str_reasons,
                    transition=risk_res.state_transition,
                )

                # Query simulated hardware device status if available
                dev_status: Optional[str] = None
                if isinstance(self.dispatcher, CompositeAlertDispatcher):
                    sim_disp = self.dispatcher.get_dispatcher(SimulatedESP32AlertDispatcher)
                    if sim_disp is not None:
                        dev_status = sim_disp.short_status_label
                elif isinstance(self.dispatcher, SimulatedESP32AlertDispatcher):
                    dev_status = self.dispatcher.short_status_label

                # Prepare single-frame pipeline result
                frame_res = PipelineFrameResult(
                    frame_idx=frame_idx,
                    timestamp=timestamp,
                    frame=frame,
                    face_mesh_result=mesh_res,
                    risk_result=risk_res,
                    is_calibrating=is_calibrating,
                    is_webcam=self.is_webcam,
                    annotated_frame=None,
                    simulated_device_status=dev_status,
                    shadow_eye_result=shadow_res,
                )

                # Render and display live dashboard overlay if enabled
                if self.enable_display and self.overlay is not None:
                    annotated = self.overlay.render(frame, frame_res)
                    frame_res = PipelineFrameResult(
                        frame_idx=frame_idx,
                        timestamp=timestamp,
                        frame=frame,
                        face_mesh_result=mesh_res,
                        risk_result=risk_res,
                        is_calibrating=is_calibrating,
                        is_webcam=self.is_webcam,
                        annotated_frame=annotated,
                        simulated_device_status=dev_status,
                        shadow_eye_result=shadow_res,
                    )
                    if self.viewer is not None:
                        should_continue = self.viewer.show(annotated)
                        if not should_continue:
                            logger.info("Visualization window closed or quit requested.")
                            yield frame_res
                            break

                # Monotonic deadline pacing for continuous video playback during live sessions
                if not self.is_webcam and max_frames is None:
                    target_fps = self.nominal_fps if self.nominal_fps > 0 else 30.0
                    target_interval = 1.0 / target_fps
                    if next_frame_deadline is None:
                        next_frame_deadline = frame_start_time + target_interval
                    else:
                        next_frame_deadline += target_interval
                    now = time.monotonic()
                    if now < next_frame_deadline:
                        time.sleep(next_frame_deadline - now)
                    elif now - next_frame_deadline > 2.0 * target_interval:
                        next_frame_deadline = now

                # Yield single-frame pipeline result (garbage collected on next loop iteration)
                yield frame_res

                frame_idx += 1
                self.frame_count = frame_idx

        finally:
            self.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DriveGuard AI — Real-Time Camera Stream and Video Inference Pipeline"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Input source: camera index (e.g. 0) or path to video file (e.g. path/to/clip.avi)",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Explicitly declare source as a live webcam device index.",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="Explicitly declare source as a recorded video file.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--calibrate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable initial 3-second neutral head pose calibration.",
    )
    parser.add_argument(
        "--audio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable auditory chime alert sounds on WARNING and HIGH_RISK states (default: True).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames to process before terminating (useful for testing/benchmarks).",
    )
    parser.add_argument(
        "--display",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable live OpenCV visualization overlay window (press 'q' or 'ESC' to quit).",
    )
    parser.add_argument(
        "--simulated-esp32",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable zero-cost simulated ESP32 buzzer hardware alerts (default: True).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Determine mode explicitly
    if args.webcam:
        is_webcam = True
        source_val: Union[int, str] = int(args.source)
    elif args.video:
        is_webcam = False
        source_val = args.source
    else:
        # Auto-detect
        if args.source.isdigit():
            is_webcam = True
            source_val = int(args.source)
        else:
            is_webcam = False
            source_val = args.source

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    print("=" * 72)
    if is_webcam:
        print(f"  DriveGuard AI -- Stream Mode: LIVE WEBCAM (Device {source_val})")
        print("  NOTICE: Live monitoring. Ensure cabin illumination and camera face alignment.")
    else:
        print(f"  DriveGuard AI -- Stream Mode: VIDEO FILE PLAYBACK ({source_val})")
        print("  NOTICE: Replaying recorded test video clip with container playback timing.")
    if args.simulated_esp32:
        print("  HARDWARE: Zero-Cost SIMULATED ESP32 Serial Protocol Active (No physical device).")
    if args.audio:
        print("  AUDIO: Laptop Beep Alerts ACTIVE (Warning: 850Hz double-beep | High Risk: 1750Hz repeated triple-beep ~2s).")
    else:
        print("  AUDIO: Laptop Beep Alerts MUTED (--no-audio specified).")
    if args.display:
        print("  DISPLAY: Interactive GUI overlay active. Press 'q' or 'ESC' in window to quit.")
    print("=" * 72)

    pipeline = CameraStreamPipeline(
        source=source_val,
        config=args.config,
        enable_calibration=args.calibrate,
        enable_audio_chime=args.audio,
        enable_simulated_esp32=args.simulated_esp32,
        is_webcam=is_webcam,
        enable_display=args.display,
    )

    total_processed = 0
    start_time = time.perf_counter()

    try:
        for result in pipeline.stream_frames(max_frames=args.max_frames):
            total_processed += 1
            if total_processed % 30 == 0:
                ear_str = f"{result.face_mesh_result.ear_mean:.3f}" if result.face_mesh_result.ear_mean else "N/A"
                mar_str = f"{result.face_mesh_result.mar:.3f}" if result.face_mesh_result.mar else "N/A"
                calib_str = " [CALIBRATING]" if result.is_calibrating else ""
                print(
                    f"Frame {result.frame_idx:04d} | t={result.timestamp:6.2f}s | "
                    f"State: {result.risk_result.risk_level.value:<9} | "
                    f"EAR: {ear_str} | MAR: {mar_str}{calib_str}"
                )
    except KeyboardInterrupt:
        print("\nStreaming interrupted by user.")
    except Exception as exc:
        print(f"\nPipeline execution error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        pipeline.close()

    elapsed = time.perf_counter() - start_time
    fps = total_processed / elapsed if elapsed > 0 else 0.0
    print("-" * 72)
    print(f"Processed {total_processed} frames in {elapsed:.2f}s ({fps:.2f} FPS).")


if __name__ == "__main__":
    main()
