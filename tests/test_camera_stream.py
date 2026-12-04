"""Unit test suite for CameraStreamPipeline using mocked camera captures.

Verifies:
- Frame sequencing and monotonic timestamp generation
- Camera initialization failures and mid-stream disconnects
- Non-existent video file error handling
- Missing face processing without pipeline failure
- Context manager and clean resource teardown
- Head-pose calibration success and fallback behavior
- Alert dispatching on risk transitions
- Audio chime error containment
"""

from pathlib import Path
from typing import List, Optional
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src.classification.temporal_engine import (
    RiskLevel,
    TemporalEngineConfig,
    TemporalFrameResult,
    TemporalRiskEngine,
    TriggerReason,
)
from src.detection.face_mesh import FaceLandmarkResult, FaceMeshDetector
from src.detection.metrics import HeadPoseResult
from src.pipeline.alerts import (
    AudioChimeDispatcher,
    BaseAlertDispatcher,
    ConsoleAlertDispatcher,
)
from src.pipeline.calibration import HeadPoseCalibrator
from src.pipeline.camera_stream import CameraStreamPipeline, PipelineFrameResult


class MockVideoCapture:
    """Mock implementation of cv2.VideoCapture for deterministic hardware-independent testing."""

    def __init__(
        self,
        frames: List[Optional[np.ndarray]],
        is_opened: bool = True,
        fps: float = 30.0,
    ) -> None:
        self.frames = list(frames)
        self._is_opened = is_opened
        self.fps = fps
        self.idx = 0
        self.released = False

    def isOpened(self) -> bool:
        return self._is_opened and not self.released

    def read(self):
        if not self.isOpened() or self.idx >= len(self.frames):
            return False, None
        frame = self.frames[self.idx]
        self.idx += 1
        if frame is None:
            return False, None
        return True, frame

    def get(self, propId: int) -> float:
        if propId == cv2.CAP_PROP_POS_MSEC:
            return (self.idx / self.fps) * 1000.0
        elif propId == cv2.CAP_PROP_FPS:
            return self.fps
        elif propId == cv2.CAP_PROP_FRAME_WIDTH:
            return 640.0
        elif propId == cv2.CAP_PROP_FRAME_HEIGHT:
            return 480.0
        elif propId == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self.frames))
        return 0.0

    def set(self, propId: int, val: float) -> bool:
        return True

    def release(self) -> None:
        self.released = True


class TestCameraStreamPipeline(unittest.TestCase):
    """Test suite verifying CameraStreamPipeline robustness and interfaces."""

    def setUp(self):
        self.dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # --------------------------------------------------------------------------
    # 1. Frame Sequencing & Monotonic Timestamps
    # --------------------------------------------------------------------------
    @patch("cv2.VideoCapture")
    def test_frame_sequencing_monotonic_timestamps(self, mock_vc_cls):
        """Pipeline must yield frames sequentially with monotonic timestamps and proper indices."""
        frames = [self.dummy_frame.copy() for _ in range(10)]
        mock_cap = MockVideoCapture(frames, fps=30.0)
        mock_vc_cls.return_value = mock_cap

        pipeline = CameraStreamPipeline(source=0, enable_calibration=False)
        results = list(pipeline.stream_frames(max_frames=10))

        self.assertEqual(len(results), 10)
        for i, res in enumerate(results):
            self.assertEqual(res.frame_idx, i)
            self.assertIsInstance(res.frame, np.ndarray)
            self.assertEqual(res.frame.shape, (480, 640, 3))
            self.assertGreaterEqual(res.timestamp, 0.0)

        # Monotonicity check
        for i in range(len(results) - 1):
            self.assertLessEqual(results[i].timestamp, results[i + 1].timestamp)

        self.assertTrue(mock_cap.released)

    # --------------------------------------------------------------------------
    # 2. Camera Failure & Error Handling
    # --------------------------------------------------------------------------
    @patch("cv2.VideoCapture")
    def test_camera_failure_unopenable_device(self, mock_vc_cls):
        """Unopenable camera device must raise IOError on stream open."""
        mock_cap = MockVideoCapture([], is_opened=False)
        mock_vc_cls.return_value = mock_cap

        pipeline = CameraStreamPipeline(source=0)
        with self.assertRaises(IOError) as ctx:
            pipeline.open()
        self.assertIn("Could not open video stream", str(ctx.exception))

    @patch("cv2.VideoCapture")
    def test_camera_failure_midstream_disconnect(self, mock_vc_cls):
        """Camera disconnecting mid-stream (read returning False) must terminate cleanly."""
        # 3 valid frames, then disconnect
        frames = [self.dummy_frame.copy() for _ in range(3)] + [None]
        mock_cap = MockVideoCapture(frames, fps=30.0)
        mock_vc_cls.return_value = mock_cap

        pipeline = CameraStreamPipeline(source=0, enable_calibration=False)
        results = list(pipeline.stream_frames())

        self.assertEqual(len(results), 3)
        self.assertTrue(mock_cap.released)

    def test_missing_video_file_raises_file_not_found(self):
        """Non-existent video file path must raise FileNotFoundError."""
        pipeline = CameraStreamPipeline(source="non_existent_clip_12345.mp4", is_webcam=False)
        with self.assertRaises(FileNotFoundError):
            pipeline.open()

    # --------------------------------------------------------------------------
    # 3. Missing Face Handling
    # --------------------------------------------------------------------------
    @patch("cv2.VideoCapture")
    def test_missing_faces_processed_safely(self, mock_vc_cls):
        """Frames with no detected face must pass through cleanly without raising exceptions."""
        frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(5)]
        mock_cap = MockVideoCapture(frames, fps=30.0)
        mock_vc_cls.return_value = mock_cap

        pipeline = CameraStreamPipeline(source=0, enable_calibration=False)
        results = list(pipeline.stream_frames(max_frames=5))

        self.assertEqual(len(results), 5)
        for res in results:
            self.assertFalse(res.face_mesh_result.face_detected)
            self.assertEqual(res.risk_result.risk_level, RiskLevel.NORMAL)

    # --------------------------------------------------------------------------
    # 4. Resource Cleanup
    # --------------------------------------------------------------------------
    @patch("cv2.VideoCapture")
    def test_resource_cleanup_on_context_exit(self, mock_vc_cls):
        """Exiting context manager must release VideoCapture, detector, and dispatcher."""
        mock_cap = MockVideoCapture([self.dummy_frame], fps=30.0)
        mock_vc_cls.return_value = mock_cap

        mock_dispatcher = MagicMock(spec=BaseAlertDispatcher)

        pipeline = CameraStreamPipeline(
            source=0,
            dispatcher=mock_dispatcher,
            enable_calibration=False,
        )

        with pipeline:
            pass

        self.assertTrue(mock_cap.released)
        mock_dispatcher.close.assert_called_once()
        self.assertIsNone(pipeline.detector._mesh)

    # --------------------------------------------------------------------------
    # 5. Head-Pose Calibration
    # --------------------------------------------------------------------------
    def test_head_pose_calibration_success(self):
        """Sufficient valid head-pose samples during calibration set baseline angles."""
        calibrator = HeadPoseCalibrator(
            duration_sec=1.0,
            min_valid_samples=5,
            default_baseline_yaw=0.0,
        )

        # Feed 10 valid head poses with yaw=20.0, pitch=10.0 from t=0.0 to t=1.2s
        hp = HeadPoseResult(
            pitch=10.0,
            yaw=20.0,
            roll=0.0,
            rvec=np.zeros((3, 1)),
            tvec=np.zeros((3, 1)),
            success=True,
        )

        for i in range(10):
            t = i * 0.10  # 0.0s to 0.9s
            res = calibrator.update(timestamp=t, head_pose=hp, face_detected=True)
            self.assertIsNone(res)
            self.assertTrue(calibrator.is_calibrating)

        # Final frame at t=1.1s (exceeding 1.0s duration)
        final_res = calibrator.update(timestamp=1.1, head_pose=hp, face_detected=True)
        self.assertIsNotNone(final_res)
        self.assertTrue(final_res.success)
        self.assertAlmostEqual(calibrator.baseline_yaw, 20.0)
        self.assertAlmostEqual(calibrator.baseline_pitch, 10.0)
        self.assertTrue(calibrator.is_calibrated)
        self.assertFalse(calibrator.is_calibrating)

    def test_head_pose_calibration_fallback_insufficient_samples(self):
        """Insufficient face samples during calibration trigger safe fallback to default baseline."""
        calibrator = HeadPoseCalibrator(
            duration_sec=1.0,
            min_valid_samples=10,
            default_baseline_yaw=5.0,
            default_baseline_pitch=-2.0,
        )

        # Only 2 valid samples collected
        hp = HeadPoseResult(pitch=0.0, yaw=0.0, roll=0.0, rvec=np.zeros((3, 1)), tvec=np.zeros((3, 1)), success=True)
        calibrator.update(0.0, hp, True)
        calibrator.update(0.1, hp, True)

        # Exceed time window with missing face
        final_res = calibrator.update(1.2, None, False)
        self.assertIsNotNone(final_res)
        self.assertFalse(final_res.success)
        self.assertAlmostEqual(calibrator.baseline_yaw, 5.0)
        self.assertAlmostEqual(calibrator.baseline_pitch, -2.0)

    # --------------------------------------------------------------------------
    # 6. Alert Dispatching & Audio Error Containment
    # --------------------------------------------------------------------------
    @patch("cv2.VideoCapture")
    def test_alert_dispatcher_invoked_on_frames(self, mock_vc_cls):
        """Dispatcher must be invoked on every frame with state and transition."""
        frames = [self.dummy_frame.copy() for _ in range(5)]
        mock_cap = MockVideoCapture(frames, fps=30.0)
        mock_vc_cls.return_value = mock_cap

        mock_dispatcher = MagicMock(spec=BaseAlertDispatcher)

        pipeline = CameraStreamPipeline(
            source=0,
            dispatcher=mock_dispatcher,
            enable_calibration=False,
        )

        list(pipeline.stream_frames())
        self.assertEqual(mock_dispatcher.dispatch.call_count, 5)

    def test_audio_chime_dispatcher_error_containment(self):
        """Audio device playback errors must be caught safely and never crash execution."""
        mock_tone_player = MagicMock(side_effect=RuntimeError("No audio hardware available"))

        dispatcher = AudioChimeDispatcher(
            enabled=True,
            tone_player=mock_tone_player,
        )

        from src.classification.temporal_engine import StateTransition

        transition = StateTransition(
            timestamp=1.0,
            frame_idx=10,
            previous_state=RiskLevel.NORMAL,
            current_state=RiskLevel.HIGH_RISK,
            reasons=["sustained_eye_closure"],
        )

        # Must not raise an exception despite mock_tone_player raising RuntimeError
        dispatcher.dispatch(
            frame_idx=10,
            timestamp=1.0,
            current_state=RiskLevel.HIGH_RISK,
            active_reasons=["sustained_eye_closure"],
            transition=transition,
        )

        mock_tone_player.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
