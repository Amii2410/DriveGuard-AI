"""Neutral Head-Pose Calibration Module for DriveGuard AI.

Calibrates driver forward-looking baseline head orientation (Yaw, Pitch)
over an initial monitoring period (default 3 seconds), compensating for
arbitrary camera mounting angles (e.g. dashboard vs. rearview mirror).

Camera-Angle Assumptions & Calibration Protocol:
------------------------------------------------
1. Mounting Geometry: The camera is assumed to be rigidly attached inside the cabin.
   Different mounting locations introduce distinct static perspective offsets:
   - Dashboard (direct frontal): nominal yaw ~0 deg.
   - Rearview mirror (upper right): nominal yaw ~ -30 deg, pitch ~ +15 deg.
   - A-pillar (left side): nominal yaw ~ +25 deg.
2. Driver Protocol: During the initial calibration window, the driver must maintain
   a natural, alert driving posture looking forward at the roadway ahead.
3. Fallback Safety: If calibration fails due to driver movement, face absence, or
   camera obstruction, the engine safely falls back to default zero/preconfigured
   offsets without crashing or halting the safety pipeline.
"""

from dataclasses import dataclass, field
import logging
from typing import List, Optional, Tuple

import numpy as np

from src.detection.metrics import HeadPoseResult

logger = logging.getLogger("driveguard.calibration")


@dataclass
class CalibrationResult:
    """Outcome report for head pose calibration."""
    success: bool
    baseline_yaw_deg: float
    baseline_pitch_deg: float
    samples_collected: int
    duration_seconds: float
    message: str


class HeadPoseCalibrator:
    """Manages empirical neutral head-pose baseline calibration."""

    def __init__(
        self,
        duration_sec: float = 3.0,
        min_valid_samples: int = 15,
        default_baseline_yaw: float = 0.0,
        default_baseline_pitch: float = 0.0,
        enabled: bool = True,
    ) -> None:
        """Initializes the head-pose calibrator.

        Args:
            duration_sec: Time window (seconds) to accumulate calibration samples.
            min_valid_samples: Minimum valid face observations required to compute baseline.
            default_baseline_yaw: Fallback yaw offset if calibration fails or is disabled.
            default_baseline_pitch: Fallback pitch offset if calibration fails or is disabled.
            enabled: If False, immediately applies default baselines without calibration.
        """
        self.duration_sec = duration_sec
        self.min_valid_samples = min_valid_samples
        self.default_baseline_yaw = default_baseline_yaw
        self.default_baseline_pitch = default_baseline_pitch
        self.enabled = enabled

        self._start_timestamp: Optional[float] = None
        self._collected_yaw: List[float] = []
        self._collected_pitch: List[float] = []

        self._is_calibrating: bool = enabled
        self._is_calibrated: bool = not enabled

        self.baseline_yaw: float = default_baseline_yaw
        self.baseline_pitch: float = default_baseline_pitch
        self.result: Optional[CalibrationResult] = None

    @property
    def is_calibrating(self) -> bool:
        """Whether the calibrator is actively accumulating initial samples."""
        return self._is_calibrating

    @property
    def is_calibrated(self) -> bool:
        """Whether a valid calibration outcome has been reached."""
        return self._is_calibrated

    def reset(self) -> None:
        """Resets the calibrator state for a new session."""
        self._start_timestamp = None
        self._collected_yaw.clear()
        self._collected_pitch.clear()
        self._is_calibrating = self.enabled
        self._is_calibrated = not self.enabled
        self.baseline_yaw = self.default_baseline_yaw
        self.baseline_pitch = self.default_baseline_pitch
        self.result = None

    def update(
        self,
        timestamp: float,
        head_pose: Optional[HeadPoseResult],
        face_detected: bool,
    ) -> Optional[CalibrationResult]:
        """Ingests a frame measurement during the calibration period.

        Args:
            timestamp: Elapsed playback/streaming time (seconds).
            head_pose: HeadPoseResult from FaceMesh detector (if detected).
            face_detected: Whether a valid face was found in the frame.

        Returns:
            Optional[CalibrationResult]: Emitted exactly on the frame calibration finishes,
                                         or None if still calibrating or already complete.
        """
        if not self.enabled or self._is_calibrated:
            return None

        if self._start_timestamp is None:
            self._start_timestamp = timestamp

        elapsed = timestamp - self._start_timestamp

        # Accumulate valid neutral head-pose estimates (reject extreme turns/glitches)
        if elapsed <= self.duration_sec:
            if face_detected and head_pose is not None and head_pose.success:
                if abs(head_pose.yaw) <= 60.0 and abs(head_pose.pitch) <= 45.0 and abs(head_pose.roll) <= 35.0:
                    self._collected_yaw.append(head_pose.yaw)
                    self._collected_pitch.append(head_pose.pitch)
            return None

        # Calibration window elapsed: finalize baseline
        self._is_calibrating = False
        n_samples = len(self._collected_yaw)

        if n_samples >= self.min_valid_samples:
            # Use median to reject momentary glances or blinks during calibration
            self.baseline_yaw = float(np.median(self._collected_yaw))
            self.baseline_pitch = float(np.median(self._collected_pitch))
            self._is_calibrated = True

            msg = (
                f"Head-pose calibration successful: baseline_yaw={self.baseline_yaw:.1f}°, "
                f"baseline_pitch={self.baseline_pitch:.1f}° from {n_samples} valid frames "
                f"over {elapsed:.2f}s."
            )
            logger.info(msg)
            self.result = CalibrationResult(
                success=True,
                baseline_yaw_deg=self.baseline_yaw,
                baseline_pitch_deg=self.baseline_pitch,
                samples_collected=n_samples,
                duration_seconds=elapsed,
                message=msg,
            )
        else:
            # Fallback handling: insufficient face samples
            self.baseline_yaw = self.default_baseline_yaw
            self.baseline_pitch = self.default_baseline_pitch
            self._is_calibrated = True  # Mark complete to stop buffering

            msg = (
                f"Head-pose calibration warning: only {n_samples} valid samples collected "
                f"(minimum {self.min_valid_samples} required). Falling back to preconfigured baseline: "
                f"yaw={self.baseline_yaw:.1f}°, pitch={self.baseline_pitch:.1f}°."
            )
            logger.warning(msg)
            self.result = CalibrationResult(
                success=False,
                baseline_yaw_deg=self.baseline_yaw,
                baseline_pitch_deg=self.baseline_pitch,
                samples_collected=n_samples,
                duration_seconds=elapsed,
                message=msg,
            )

        return self.result
