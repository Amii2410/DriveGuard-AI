"""Real-time eye crop extraction from MediaPipe FaceMesh landmarks for DriveEyeNet inference.

Extracts canonical left and right eye image crops from video frames, maintaining:
- 5:3 aspect ratio (60x36 spatial resolution)
- Sub-pixel landmark centering with anatomical context margin
- Safe reflection padding when eye regions cross frame boundaries
- Strict RGB uint8 and float32 [0.0, 1.0] tensor normalization matching RT-BENE training
- Independent left/right visibility tracking and batched tensor generation
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch

from src.detection.face_mesh import (
    LEFT_EYE_LANDMARKS_6,
    RIGHT_EYE_LANDMARKS_6,
    FaceLandmarkResult,
)


@dataclass(frozen=True)
class ExtractedEyeCrop:
    """Encapsulates a single extracted eye region, its bounding geometry, and CNN tensor."""

    eye_side: str
    """'left' or 'right' (anatomical subject side: left is image right, right is image left)."""

    is_visible: bool
    """Whether the eye was successfully detected, within valid bounds, and extracted."""

    crop_bgr: Optional[np.ndarray] = None
    """Cropped eye image in BGR uint8 format with shape (36, 60, 3)."""

    crop_rgb: Optional[np.ndarray] = None
    """Cropped eye image in RGB uint8 format with shape (36, 60, 3)."""

    tensor: Optional[torch.Tensor] = None
    """Normalized PyTorch tensor of shape (3, 36, 60) with dtype float32 and values in [0.0, 1.0]."""

    bbox: Optional[Tuple[int, int, int, int]] = None
    """Bounding box (x1, y1, x2, y2) in original frame pixel coordinates."""

    center: Optional[Tuple[float, float]] = None
    """Eye center coordinates (cx, cy) in frame pixels."""

    span_px: Optional[float] = None
    """Horizontal corner-to-corner distance in original frame pixels."""

    ear: Optional[float] = None
    """Geometric Eye Aspect Ratio computed from facial landmarks."""

    error_message: Optional[str] = None
    """Diagnostic details if crop extraction was skipped or failed."""


@dataclass(frozen=True)
class DualEyeCrops:
    """Container for paired eye extractions from a single video frame."""

    left: ExtractedEyeCrop
    """Subject left eye extraction (image right)."""

    right: ExtractedEyeCrop
    """Subject right eye extraction (image left)."""

    both_visible: bool
    """True if both eyes were extracted successfully."""

    any_visible: bool
    """True if at least one eye was extracted successfully."""

    batched_tensor: Optional[torch.Tensor] = None
    """Stacked PyTorch tensor of shape (B, 3, 36, 60) where B is 1 or 2, or None if no eyes visible."""

    active_sides: Tuple[str, ...] = ()
    """Tuple indicating which eyes are present in batched_tensor, e.g. ('left', 'right') or ('left',)."""


class EyeCropExtractor:
    """High-performance eye crop extractor tailored for real-time video streaming.

    Extracts (60, 36) RGB crops aligned with the RT-BENE dataset visual specification:
    - Target width-to-height aspect ratio: 60 / 36 = 1.6667 (5:3)
    - Default margin multiplier: 1.70x the corner-to-corner span
    - Safe symmetric padding for boundary crossing
    """

    def __init__(
        self,
        target_width: int = 60,
        target_height: int = 36,
        margin_multiplier: float = 1.70,
        min_eye_span_px: float = 6.0,
    ) -> None:
        """Initializes the eye crop extractor.

        Args:
            target_width: Target image width in pixels (default: 60).
            target_height: Target image height in pixels (default: 36).
            margin_multiplier: Context padding factor relative to horizontal eye span (default: 1.70).
            min_eye_span_px: Minimum corner-to-corner span required to consider eye trackable (default: 6.0).
        """
        self.target_width = target_width
        self.target_height = target_height
        self.margin_multiplier = margin_multiplier
        self.min_eye_span_px = min_eye_span_px
        self.aspect_ratio = float(target_width) / float(target_height)

    def extract_single_eye(
        self,
        frame: np.ndarray,
        eye_landmarks: Optional[np.ndarray],
        eye_side: str,
        ear: Optional[float] = None,
    ) -> ExtractedEyeCrop:
        """Extracts an individual eye crop from frame given 6-point landmarks.

        Args:
            frame: Video frame in BGR uint8 format (H, W, C).
            eye_landmarks: Array of 6 landmark points (N, 2) or (N, 3) in pixel coordinates.
            eye_side: 'left' or 'right'.
            ear: Optional pre-computed geometric Eye Aspect Ratio.

        Returns:
            ExtractedEyeCrop: Dataclass with crop image, PyTorch tensor, and bounding metadata.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim < 2:
            return ExtractedEyeCrop(
                eye_side=eye_side,
                is_visible=False,
                error_message="Invalid or empty video frame array.",
            )

        if eye_landmarks is None or len(eye_landmarks) < 6:
            return ExtractedEyeCrop(
                eye_side=eye_side,
                is_visible=False,
                error_message=f"Insufficient landmarks for {eye_side} eye (expected 6, got {len(eye_landmarks) if eye_landmarks is not None else 0}).",
            )

        pts = np.asarray(eye_landmarks, dtype=np.float32)
        if not np.all(np.isfinite(pts)):
            return ExtractedEyeCrop(
                eye_side=eye_side,
                is_visible=False,
                error_message=f"Landmarks for {eye_side} eye contain non-finite numbers.",
            )

        # p0: Outer corner, p3: Inner corner
        p0 = pts[0, :2]
        p3 = pts[3, :2]

        span_px = float(np.linalg.norm(p0 - p3))
        if span_px < self.min_eye_span_px:
            return ExtractedEyeCrop(
                eye_side=eye_side,
                is_visible=False,
                span_px=span_px,
                error_message=f"Eye span too small ({span_px:.1f}px < {self.min_eye_span_px:.1f}px threshold).",
            )

        # Center: midpoint of outer and inner corners
        cx = float((p0[0] + p3[0]) / 2.0)
        cy = float((p0[1] + p3[1]) / 2.0)

        # Desired crop dimensions maintaining locked 60:36 (5:3) ratio
        crop_w = max(16, int(round(span_px * self.margin_multiplier)))
        # Force crop_w to be an even integer for symmetric padding
        if crop_w % 2 != 0:
            crop_w += 1
        crop_h = int(round(crop_w / self.aspect_ratio))
        if crop_h % 2 != 0:
            crop_h += 1

        x1 = int(round(cx - crop_w / 2.0))
        y1 = int(round(cy - crop_h / 2.0))
        x2 = x1 + crop_w
        y2 = y1 + crop_h

        frame_h, frame_w = frame.shape[:2]

        # Check if entire bounding box lies outside frame
        if x2 <= 0 or y2 <= 0 or x1 >= frame_w or y1 >= frame_h:
            return ExtractedEyeCrop(
                eye_side=eye_side,
                is_visible=False,
                bbox=(x1, y1, x2, y2),
                center=(cx, cy),
                span_px=span_px,
                error_message=f"{eye_side.capitalize()} eye bounding box completely outside frame boundaries.",
            )

        # Calculate intersection with frame
        ix1 = max(0, x1)
        iy1 = max(0, y1)
        ix2 = min(frame_w, x2)
        iy2 = min(frame_h, y2)

        cropped_intersection = frame[iy1:iy2, ix1:ix2]
        if cropped_intersection.size == 0:
            return ExtractedEyeCrop(
                eye_side=eye_side,
                is_visible=False,
                bbox=(x1, y1, x2, y2),
                center=(cx, cy),
                span_px=span_px,
                error_message="Cropped intersection region is empty.",
            )

        # If bounding box crossed boundaries, pad with reflection/replication to preserve target aspect ratio
        if ix1 > x1 or iy1 > y1 or ix2 < x2 or iy2 < y2:
            pad_left = ix1 - x1
            pad_top = iy1 - y1
            pad_right = x2 - ix2
            pad_bottom = y2 - iy2

            crop_bgr = cv2.copyMakeBorder(
                cropped_intersection,
                top=pad_top,
                bottom=pad_bottom,
                left=pad_left,
                right=pad_right,
                borderType=cv2.BORDER_REFLECT_101,
            )
        else:
            crop_bgr = cropped_intersection

        # Resize to canonical (60, 36)
        if crop_bgr.shape[1] != self.target_width or crop_bgr.shape[0] != self.target_height:
            resized_bgr = cv2.resize(
                crop_bgr,
                (self.target_width, self.target_height),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            resized_bgr = crop_bgr

        # Color conversion BGR -> RGB
        resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

        # PyTorch Tensor: shape (3, 36, 60), float32 normalized to [0.0, 1.0]
        # Equivalent to: torch.from_numpy(resized_rgb).permute(2, 0, 1).float() / 255.0
        tensor = torch.from_numpy(resized_rgb).permute(2, 0, 1).float() / 255.0

        return ExtractedEyeCrop(
            eye_side=eye_side,
            is_visible=True,
            crop_bgr=resized_bgr,
            crop_rgb=resized_rgb,
            tensor=tensor,
            bbox=(x1, y1, x2, y2),
            center=(cx, cy),
            span_px=span_px,
            ear=ear,
            error_message=None,
        )

    def extract_crops(
        self,
        frame: np.ndarray,
        mesh_result: FaceLandmarkResult,
    ) -> DualEyeCrops:
        """Extracts both left and right eye crops from a detected face mesh result.

        Args:
            frame: Video frame in BGR uint8 format (H, W, C).
            mesh_result: Detected FaceLandmarkResult from FaceMeshDetector.

        Returns:
            DualEyeCrops: Paired eye extractions, batched PyTorch tensor, and visibility flags.
        """
        if not mesh_result.face_detected or mesh_result.landmarks is None:
            left_crop = ExtractedEyeCrop(eye_side="left", is_visible=False, error_message="No face detected.")
            right_crop = ExtractedEyeCrop(eye_side="right", is_visible=False, error_message="No face detected.")
            return DualEyeCrops(
                left=left_crop,
                right=right_crop,
                both_visible=False,
                any_visible=False,
                batched_tensor=None,
                active_sides=(),
            )

        left_crop = self.extract_single_eye(
            frame=frame,
            eye_landmarks=mesh_result.left_eye_landmarks,
            eye_side="left",
            ear=mesh_result.ear_left,
        )

        right_crop = self.extract_single_eye(
            frame=frame,
            eye_landmarks=mesh_result.right_eye_landmarks,
            eye_side="right",
            ear=mesh_result.ear_right,
        )

        both_vis = left_crop.is_visible and right_crop.is_visible
        any_vis = left_crop.is_visible or right_crop.is_visible

        # Build batched tensor for forward pass
        tensors_to_stack: List[torch.Tensor] = []
        active_sides_list: List[str] = []

        if left_crop.is_visible and left_crop.tensor is not None:
            tensors_to_stack.append(left_crop.tensor)
            active_sides_list.append("left")

        if right_crop.is_visible and right_crop.tensor is not None:
            tensors_to_stack.append(right_crop.tensor)
            active_sides_list.append("right")

        if tensors_to_stack:
            batched_tensor = torch.stack(tensors_to_stack, dim=0)  # Shape (B, 3, 36, 60)
        else:
            batched_tensor = None

        return DualEyeCrops(
            left=left_crop,
            right=right_crop,
            both_visible=both_vis,
            any_visible=any_vis,
            batched_tensor=batched_tensor,
            active_sides=tuple(active_sides_list),
        )

