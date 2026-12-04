"""MediaPipe FaceMesh facial landmark detector and geometric feature extractor.

Integrates MediaPipe FaceMesh (468/478 landmarks) with:
- Eye Aspect Ratio (EAR) for left and right eyes
- Mouth Aspect Ratio (MAR) for inner and outer lip geometry
- Perspective-n-Point 3D head pose estimation (Pitch, Yaw, Roll)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import cv2
import mediapipe as mp
import numpy as np

from src.detection.metrics import (
    OPENCV_CANONICAL_FACE_MODEL_3D,
    HeadPoseResult,
    calculate_ear,
    calculate_mar,
    estimate_head_pose,
)

# Canonical 468/478 landmark indices for eye and mouth contours:
# Right eye landmarks (subject right / image left):
# p0: Outer corner (33), p1: Upper outer (160), p2: Upper inner (158),
# p3: Inner corner (133), p4: Lower inner (153), p5: Lower outer (144)
RIGHT_EYE_LANDMARKS_6: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)

# Left eye landmarks (subject left / image right):
# p0: Outer corner (263), p1: Upper outer (387), p2: Upper inner (385),
# p3: Inner corner (362), p4: Lower inner (380), p5: Lower outer (373)
LEFT_EYE_LANDMARKS_6: Tuple[int, ...] = (263, 387, 385, 362, 380, 373)

# Inner mouth 8 landmarks (measures mouth cavity opening for yawning):
# p0: Left corner (78), p1: Upper-left (81), p2: Upper-mid (13), p3: Upper-right (311),
# p4: Right corner (308), p5: Lower-right (402), p6: Lower-mid (14), p7: Lower-left (178)
MOUTH_INNER_LANDMARKS_8: Tuple[int, ...] = (78, 81, 13, 311, 308, 402, 14, 178)

# Outer mouth 8 landmarks:
# p0: Left corner (61), p1: Upper-left (39), p2: Upper-mid (0), p3: Upper-right (269),
# p4: Right corner (291), p5: Lower-right (405), p6: Lower-mid (17), p7: Lower-left (181)
MOUTH_OUTER_LANDMARKS_8: Tuple[int, ...] = (61, 39, 0, 269, 291, 405, 17, 181)

# Canonical 6 landmarks corresponding to DEFAULT_CANONICAL_FACE_MODEL_3D:
# 1. Nose tip (1), 2. Chin (152), 3. Left eye outer (263),
# 4. Right eye outer (33), 5. Left mouth corner (291), 6. Right mouth corner (61)
HEAD_POSE_LANDMARKS_6: Tuple[int, ...] = (1, 152, 263, 33, 291, 61)


@dataclass(frozen=True)
class FaceLandmarkResult:
    """Comprehensive container for detected face landmarks and derived geometric metrics."""

    face_detected: bool
    """Whether a face was detected in the frame."""

    landmarks: Optional[np.ndarray] = None
    """Detected 3D facial landmarks in pixel coordinates of shape (N, 3) [x, y, z]."""

    landmarks_norm: Optional[np.ndarray] = None
    """Normalized landmarks in range [0.0, 1.0] of shape (N, 3)."""

    left_eye_landmarks: Optional[np.ndarray] = None
    """6 landmark coordinates for left eye (shape (6, 3))."""

    right_eye_landmarks: Optional[np.ndarray] = None
    """6 landmark coordinates for right eye (shape (6, 3))."""

    mouth_landmarks: Optional[np.ndarray] = None
    """8 landmark coordinates for mouth (shape (8, 3))."""

    ear_left: Optional[float] = None
    """Left Eye Aspect Ratio."""

    ear_right: Optional[float] = None
    """Right Eye Aspect Ratio."""

    ear_mean: Optional[float] = None
    """Average of left and right Eye Aspect Ratios."""

    mar: Optional[float] = None
    """Primary Mouth Aspect Ratio (inner lip cavity)."""

    mar_outer: Optional[float] = None
    """Outer lip Mouth Aspect Ratio."""

    head_pose: Optional[HeadPoseResult] = None
    """Estimated head orientation (Pitch, Yaw, Roll)."""

    error_message: Optional[str] = None
    """Diagnostic details if detection or metric calculation encountered issues."""


class FaceMeshDetector:
    """Production-grade MediaPipe FaceMesh wrapper with integrated EAR, MAR, and Pose estimation."""

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_faces: int = 1,
        refine_landmarks: bool = True,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Initializes the MediaPipe FaceMesh landmark extractor.

        Args:
            static_image_mode: If False, optimizes for video streams by tracking across frames.
            max_num_faces: Maximum number of faces to detect (default 1 for single-driver cabin).
            refine_landmarks: If True, outputs 478 landmarks including iris refinement.
            min_detection_confidence: Minimum face detection confidence threshold.
            min_tracking_confidence: Minimum landmark tracking confidence threshold.
        """
        self.static_image_mode = static_image_mode
        self.max_num_faces = max_num_faces
        self.refine_landmarks = refine_landmarks
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=self.static_image_mode,
            max_num_faces=self.max_num_faces,
            refine_landmarks=self.refine_landmarks,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def __enter__(self) -> "FaceMeshDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Releases underlying MediaPipe C++ pipeline resources."""
        if hasattr(self, "_mesh") and self._mesh is not None:
            self._mesh.close()
            self._mesh = None

    def process_frame(
        self,
        frame: Optional[np.ndarray],
        is_rgb: bool = False,
    ) -> FaceLandmarkResult:
        """Processes a single video frame and calculates all facial landmarks and metrics.

        Args:
            frame: Input video image array in BGR (or RGB if is_rgb=True) uint8 format.
            is_rgb: If True, assumes frame is already RGB, otherwise converts BGR to RGB.

        Returns:
            FaceLandmarkResult: Dataclass containing detection status, landmark coordinates,
                                EAR, MAR, and HeadPoseResult.
        """
        # Validate frame input
        if frame is None:
            return FaceLandmarkResult(
                face_detected=False,
                error_message="Input frame is None.",
            )

        if not isinstance(frame, np.ndarray):
            return FaceLandmarkResult(
                face_detected=False,
                error_message=f"Frame must be a numpy ndarray, got {type(frame).__name__}.",
            )

        if frame.size == 0 or frame.ndim < 2:
            return FaceLandmarkResult(
                face_detected=False,
                error_message=f"Frame has empty size or invalid dimensions: shape={frame.shape}.",
            )

        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return FaceLandmarkResult(
                face_detected=False,
                error_message=f"Frame dimensions must be positive, got ({w}, {h}).",
            )

        # Convert to RGB uint8 for MediaPipe
        if is_rgb:
            rgb_frame = frame
        else:
            if frame.ndim == 2:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            elif frame.shape[2] == 4:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
            else:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # MediaPipe requires C-contiguous array
        if not rgb_frame.flags.c_contiguous:
            rgb_frame = np.ascontiguousarray(rgb_frame)

        if self._mesh is None:
            return FaceLandmarkResult(
                face_detected=False,
                error_message="FaceMeshDetector instance has been closed.",
            )

        results = self._mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            return FaceLandmarkResult(
                face_detected=False,
                error_message="No face detected in frame.",
            )

        # Extract primary driver face (index 0)
        face_lms = results.multi_face_landmarks[0]
        n_points = len(face_lms.landmark)

        # Build coordinate matrices: pixel and normalized
        pts_norm = np.empty((n_points, 3), dtype=np.float64)
        pts_pixel = np.empty((n_points, 3), dtype=np.float64)

        for i, lm in enumerate(face_lms.landmark):
            pts_norm[i, 0] = lm.x
            pts_norm[i, 1] = lm.y
            pts_norm[i, 2] = lm.z

            pts_pixel[i, 0] = lm.x * w
            pts_pixel[i, 1] = lm.y * h
            pts_pixel[i, 2] = lm.z * w

        # Validate finiteness
        if not np.all(np.isfinite(pts_pixel)):
            return FaceLandmarkResult(
                face_detected=False,
                error_message="Extracted landmarks contain non-finite (NaN/Inf) values.",
            )

        # Extract landmark subsets
        left_eye_pts = pts_pixel[list(LEFT_EYE_LANDMARKS_6)]
        right_eye_pts = pts_pixel[list(RIGHT_EYE_LANDMARKS_6)]
        mouth_inner_pts = pts_pixel[list(MOUTH_INNER_LANDMARKS_8)]
        mouth_outer_pts = pts_pixel[list(MOUTH_OUTER_LANDMARKS_8)]
        head_pose_pts = pts_pixel[list(HEAD_POSE_LANDMARKS_6), :2]

        ear_left: Optional[float] = None
        ear_right: Optional[float] = None
        ear_mean: Optional[float] = None
        mar_inner: Optional[float] = None
        mar_outer: Optional[float] = None
        hp_result: Optional[HeadPoseResult] = None
        calc_errors = []

        # 1. EAR Left
        try:
            ear_left = calculate_ear(left_eye_pts)
        except ValueError as exc:
            calc_errors.append(f"EAR Left: {exc}")

        # 2. EAR Right
        try:
            ear_right = calculate_ear(right_eye_pts)
        except ValueError as exc:
            calc_errors.append(f"EAR Right: {exc}")

        if ear_left is not None and ear_right is not None:
            ear_mean = (ear_left + ear_right) / 2.0

        # 3. MAR Inner (primary yawning indicator)
        try:
            mar_inner = calculate_mar(mouth_inner_pts)
        except ValueError as exc:
            calc_errors.append(f"MAR Inner: {exc}")

        # 4. MAR Outer
        try:
            mar_outer = calculate_mar(mouth_outer_pts)
        except ValueError as exc:
            calc_errors.append(f"MAR Outer: {exc}")

        # 5. Head Pose (using camera-aligned 3D model so depth remains positive and roll stays near 0 deg)
        try:
            hp_result = estimate_head_pose(
                head_pose_pts,
                image_size=(w, h),
                model_points=OPENCV_CANONICAL_FACE_MODEL_3D,
            )
        except ValueError as exc:
            calc_errors.append(f"Head Pose: {exc}")

        err_msg = "; ".join(calc_errors) if calc_errors else None

        return FaceLandmarkResult(
            face_detected=True,
            landmarks=pts_pixel,
            landmarks_norm=pts_norm,
            left_eye_landmarks=left_eye_pts,
            right_eye_landmarks=right_eye_pts,
            mouth_landmarks=mouth_inner_pts,
            ear_left=ear_left,
            ear_right=ear_right,
            ear_mean=ear_mean,
            mar=mar_inner,
            mar_outer=mar_outer,
            head_pose=hp_result,
            error_message=err_msg,
        )
