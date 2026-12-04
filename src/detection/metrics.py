"""Geometric and spatial metric calculations for driver state estimation.

Provides pure mathematical implementations for:
- Eye Aspect Ratio (EAR) based on Soukupova & Cech (2016)
- Mouth Aspect Ratio (MAR) for 6-point and 8-point lip geometries
- Head pose estimation via Perspective-n-Point (solvePnP)

All functions perform strict validation of input dimensionality, finiteness,
and degenerate geometries (such as zero horizontal span).
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np

# Canonical 3D facial model points (anthropometric model in millimeters).
# Coordinates correspond to:
# 1. Nose tip (anchor origin)
# 2. Chin
# 3. Left eye outer corner
# 4. Right eye outer corner
# 5. Left mouth corner
# 6. Right mouth corner
DEFAULT_CANONICAL_FACE_MODEL_3D: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.0],          # Nose tip
        [0.0, -330.0, -65.0],     # Chin
        [-225.0, 170.0, -135.0],  # Left eye outer corner
        [225.0, 170.0, -135.0],   # Right eye outer corner
        [-150.0, -150.0, -125.0], # Left mouth corner
        [150.0, -150.0, -125.0],  # Right mouth corner
    ],
    dtype=np.float64,
)

# OpenCV camera-aligned canonical 3D face model (+X right, +Y down, +Z forward from camera).
# Matches MediaPipe pixel coordinates directly so solvePnP keeps tz > 0 and roll near 0 deg.
OPENCV_CANONICAL_FACE_MODEL_3D: np.ndarray = -DEFAULT_CANONICAL_FACE_MODEL_3D.copy()


@dataclass(frozen=True)
class HeadPoseResult:
    """Encapsulates the 3D head pose estimation result."""

    pitch: float
    """Rotation around X-axis in degrees (looking down: positive, looking up: negative)."""

    yaw: float
    """Rotation around Y-axis in degrees (looking right: positive, looking left: negative)."""

    roll: float
    """Rotation around Z-axis in degrees (tilting head right: positive, tilting left: negative)."""

    rvec: np.ndarray
    """Rodrigues rotation vector (3, 1)."""

    tvec: np.ndarray
    """Translation vector in camera space (3, 1)."""

    success: bool
    """Whether solvePnP converged successfully."""

    error_message: Optional[str] = None
    """Description of failure reason if success is False."""


def _validate_points(points: Union[np.ndarray, Sequence], expected_points: Optional[Sequence[int]] = None) -> np.ndarray:
    """Converts coordinate sequences to float64 numpy array and validates finiteness and shape."""
    try:
        arr = np.asarray(points, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Landmark coordinates must be numeric convertible: {exc}") from exc

    if arr.ndim != 2:
        raise ValueError(f"Expected 2D coordinate array of shape (N, 2) or (N, 3), got shape {arr.shape}.")

    if arr.shape[1] < 2:
        raise ValueError(f"Each landmark point must have at least 2 spatial coordinates (x, y), got {arr.shape[1]}.")

    if not np.all(np.isfinite(arr)):
        raise ValueError("Landmark coordinates must contain only finite numbers (no NaN or Inf allowed).")

    if expected_points is not None and arr.shape[0] not in expected_points:
        expected_str = " or ".join(str(p) for p in expected_points)
        raise ValueError(f"Expected {expected_str} points, but received {arr.shape[0]}.")

    return arr[:, :2]


def calculate_ear(eye_landmarks: Union[np.ndarray, Sequence], epsilon: float = 1e-7) -> float:
    """Calculates the Eye Aspect Ratio (EAR) from 6 ordered facial landmarks.

    Reference:
        Tereza Soukupova and Jan Cech. Real-Time Eye Blink Detection using Facial Landmarks.
        Computer Vision Winter Workshop (CVWW), 2016.

    Landmark Ordering (0-indexed):
        p0: Outer eye corner
        p1: Upper outer eyelid
        p2: Upper inner eyelid
        p3: Inner eye corner
        p4: Lower inner eyelid
        p5: Lower outer eyelid

    Formula:
        EAR = (||p1 - p5|| + ||p2 - p4||) / (2 * ||p0 - p3||)

    Args:
        eye_landmarks: Array-like of shape (6, 2) or (6, 3) containing landmark coordinates.
        epsilon: Minimum horizontal span threshold to prevent division by near-zero.

    Returns:
        float: Non-negative Eye Aspect Ratio.

    Raises:
        ValueError: If input shape is invalid, coordinates contain NaN/Inf, or horizontal span <= epsilon.
    """
    pts = _validate_points(eye_landmarks, expected_points=(6,))

    # Vertical Euclidean spans
    v1 = float(np.linalg.norm(pts[1] - pts[5]))
    v2 = float(np.linalg.norm(pts[2] - pts[4]))

    # Horizontal Euclidean span
    h = float(np.linalg.norm(pts[0] - pts[3]))

    if h <= epsilon:
        raise ValueError(
            f"Degenerate eye geometry: horizontal span ||p0 - p3|| is {h:.2e} <= {epsilon:.2e}. "
            "Cannot calculate EAR with zero/near-zero denominator."
        )

    return (v1 + v2) / (2.0 * h)


def calculate_mar(mouth_landmarks: Union[np.ndarray, Sequence], epsilon: float = 1e-7) -> float:
    """Calculates Mouth Aspect Ratio (MAR) from either 6 or 8 ordered lip landmarks.

    Supported Formulations:
    - 6-Point Formulation:
        p0: Left mouth corner, p1: Upper-left, p2: Upper-right,
        p3: Right mouth corner, p4: Lower-right, p5: Lower-left
        MAR = (||p1 - p5|| + ||p2 - p4||) / (2 * ||p0 - p3||)

    - 8-Point Formulation:
        p0: Left corner, p1: Upper-left, p2: Upper-mid, p3: Upper-right,
        p4: Right corner, p5: Lower-right, p6: Lower-mid, p7: Lower-left
        MAR = (||p1 - p7|| + ||p2 - p6|| + ||p3 - p5||) / (2 * ||p0 - p4||)

    Args:
        mouth_landmarks: Array-like of shape (6, 2), (8, 2), (6, 3), or (8, 3).
        epsilon: Minimum horizontal span threshold to prevent division by near-zero.

    Returns:
        float: Non-negative Mouth Aspect Ratio.

    Raises:
        ValueError: If input shape is invalid, coordinates contain NaN/Inf, or horizontal span <= epsilon.
    """
    pts = _validate_points(mouth_landmarks, expected_points=(6, 8))
    n_points = pts.shape[0]

    if n_points == 6:
        v1 = float(np.linalg.norm(pts[1] - pts[5]))
        v2 = float(np.linalg.norm(pts[2] - pts[4]))
        h = float(np.linalg.norm(pts[0] - pts[3]))
        vertical_sum = v1 + v2
    else:  # 8 points
        v1 = float(np.linalg.norm(pts[1] - pts[7]))
        v2 = float(np.linalg.norm(pts[2] - pts[6]))
        v3 = float(np.linalg.norm(pts[3] - pts[5]))
        h = float(np.linalg.norm(pts[0] - pts[4]))
        vertical_sum = v1 + v2 + v3

    if h <= epsilon:
        raise ValueError(
            f"Degenerate mouth geometry: horizontal span is {h:.2e} <= {epsilon:.2e}. "
            "Cannot calculate MAR with zero/near-zero denominator."
        )

    return vertical_sum / (2.0 * h)


def estimate_head_pose(
    image_points: Union[np.ndarray, Sequence],
    image_size: Optional[Tuple[int, int]] = None,
    model_points: Optional[np.ndarray] = None,
    camera_matrix: Optional[np.ndarray] = None,
    dist_coeffs: Optional[np.ndarray] = None,
    flags: int = cv2.SOLVEPNP_SQPNP,
) -> HeadPoseResult:
    """Estimates head orientation (pitch, yaw, roll in degrees) using Perspective-n-Point (solvePnP).

    Interface:
    - 2D image landmarks: Provided via `image_points` (minimum 4 points, default 6 corresponding to canonical model).
    - 3D reference points: Standard anthropometric coordinates or user-supplied via `model_points`.
    - Camera intrinsics: User-supplied via `camera_matrix` or approximated from `image_size` (width, height).

    Args:
        image_points: Detected 2D facial landmark coordinates in pixel space (N, 2).
        image_size: Optional (width, height) of the video frame. Used to build default pinhole camera matrix.
        model_points: Optional (N, 3) 3D world coordinates. Defaults to DEFAULT_CANONICAL_FACE_MODEL_3D.
        camera_matrix: Optional (3, 3) camera intrinsic matrix.
        dist_coeffs: Optional distortion coefficients (4, 1), (5, 1), or (8, 1). Defaults to zero distortion.
        flags: solvePnP algorithm flag. Defaults to cv2.SOLVEPNP_ITERATIVE.

    Returns:
        HeadPoseResult: Dataclass containing pitch, yaw, roll in degrees, rotation/translation vectors, and status.

    Raises:
        ValueError: If input dimensionality is invalid, points contain non-finite numbers, or neither camera_matrix nor image_size is provided.
    """
    img_pts = _validate_points(image_points)

    if model_points is None:
        ref_model = DEFAULT_CANONICAL_FACE_MODEL_3D
    else:
        ref_model = np.asarray(model_points, dtype=np.float64)
        if ref_model.ndim != 2 or ref_model.shape[1] != 3:
            raise ValueError(f"model_points must have shape (N, 3), got {ref_model.shape}.")
        if not np.all(np.isfinite(ref_model)):
            raise ValueError("model_points must contain only finite numbers.")

    if img_pts.shape[0] != ref_model.shape[0]:
        raise ValueError(
            f"Point count mismatch: image_points has {img_pts.shape[0]} points, "
            f"while model_points has {ref_model.shape[0]} points."
        )

    if img_pts.shape[0] < 4:
        raise ValueError(f"solvePnP requires at least 4 coplanar/non-coplanar points, got {img_pts.shape[0]}.")

    # Construct or validate camera matrix
    if camera_matrix is None:
        if image_size is None:
            raise ValueError("Either 'camera_matrix' or 'image_size' (width, height) must be provided.")
        width, height = image_size
        if width <= 0 or height <= 0:
            raise ValueError(f"image_size dimensions must be positive, got ({width}, {height}).")
        focal_length = float(width)
        center = (float(width) / 2.0, float(height) / 2.0)
        cam_mat = np.array(
            [
                [focal_length, 0.0, center[0]],
                [0.0, focal_length, center[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    else:
        cam_mat = np.asarray(camera_matrix, dtype=np.float64)
        if cam_mat.shape != (3, 3):
            raise ValueError(f"camera_matrix must be shape (3, 3), got {cam_mat.shape}.")
        if not np.all(np.isfinite(cam_mat)):
            raise ValueError("camera_matrix must contain only finite values.")

    # Distortion coefficients
    if dist_coeffs is None:
        dist = np.zeros((4, 1), dtype=np.float64)
    else:
        dist = np.asarray(dist_coeffs, dtype=np.float64)
        if not np.all(np.isfinite(dist)):
            raise ValueError("dist_coeffs must contain only finite values.")

    try:
        success, rvec, tvec = cv2.solvePnP(
            objectPoints=ref_model,
            imagePoints=img_pts,
            cameraMatrix=cam_mat,
            distCoeffs=dist,
            flags=flags,
        )
        # Fallback to ITERATIVE if SQPNP fails or places face behind camera
        if (not success or tvec is None or float(tvec[2, 0]) <= 0.0) and flags == cv2.SOLVEPNP_SQPNP:
            success, rvec, tvec = cv2.solvePnP(
                objectPoints=ref_model,
                imagePoints=img_pts,
                cameraMatrix=cam_mat,
                distCoeffs=dist,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
    except cv2.error as exc:
        return HeadPoseResult(
            pitch=0.0,
            yaw=0.0,
            roll=0.0,
            rvec=np.zeros((3, 1), dtype=np.float64),
            tvec=np.zeros((3, 1), dtype=np.float64),
            success=False,
            error_message=f"cv2.solvePnP failed: {exc}",
        )

    if not success or rvec is None or tvec is None:
        return HeadPoseResult(
            pitch=0.0,
            yaw=0.0,
            roll=0.0,
            rvec=np.zeros((3, 1), dtype=np.float64),
            tvec=np.zeros((3, 1), dtype=np.float64),
            success=False,
            error_message="solvePnP did not converge to a valid pose.",
        )

    # Convert rotation vector to 3x3 rotation matrix
    rmat, _ = cv2.Rodrigues(rvec)

    # Decompose rotation matrix into Euler angles in degrees using RQ decomposition
    # cv2.RQDecomp3x3 returns (angles, mtxR, mtxQ, Qx, Qy, Qz)
    # where angles is (pitch, yaw, roll) in degrees
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, roll = float(angles[0]), float(angles[1]), float(angles[2])

    return HeadPoseResult(
        pitch=pitch,
        yaw=yaw,
        roll=roll,
        rvec=rvec,
        tvec=tvec,
        success=True,
    )
