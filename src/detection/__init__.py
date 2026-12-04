"""Detection module for facial landmarks, geometric metrics, and head pose."""

from src.detection.face_mesh import (
    HEAD_POSE_LANDMARKS_6,
    LEFT_EYE_LANDMARKS_6,
    MOUTH_INNER_LANDMARKS_8,
    MOUTH_OUTER_LANDMARKS_8,
    RIGHT_EYE_LANDMARKS_6,
    FaceLandmarkResult,
    FaceMeshDetector,
)
from src.detection.metrics import (
    DEFAULT_CANONICAL_FACE_MODEL_3D,
    HeadPoseResult,
    calculate_ear,
    calculate_mar,
    estimate_head_pose,
)

__all__ = [
    "calculate_ear",
    "calculate_mar",
    "estimate_head_pose",
    "HeadPoseResult",
    "DEFAULT_CANONICAL_FACE_MODEL_3D",
    "FaceMeshDetector",
    "FaceLandmarkResult",
    "LEFT_EYE_LANDMARKS_6",
    "RIGHT_EYE_LANDMARKS_6",
    "MOUTH_INNER_LANDMARKS_8",
    "MOUTH_OUTER_LANDMARKS_8",
    "HEAD_POSE_LANDMARKS_6",
]
