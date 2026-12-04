"""Comprehensive unit test suite for driver monitoring geometric metrics.

Verifies:
- Eye Aspect Ratio (EAR) mathematical accuracy, degenerate cases, and input validation.
- Mouth Aspect Ratio (MAR) 6-point and 8-point formulations, yawning thresholds, and invalid inputs.
- Head pose estimation (solvePnP) under neutral, yaw-rotated, and pitch-rotated conditions.
"""

import unittest
import cv2
import numpy as np

from src.detection.metrics import (
    DEFAULT_CANONICAL_FACE_MODEL_3D,
    HeadPoseResult,
    calculate_ear,
    calculate_mar,
    estimate_head_pose,
)


class TestEyeAspectRatio(unittest.TestCase):
    """Test suite for calculate_ear."""

    def test_ear_closed_eye_zero_height(self):
        """A closed eye where upper and lower eyelids meet horizontally must yield EAR == 0.0."""
        # Collinear points on y = 0
        closed_eye = np.array(
            [
                [-5.0, 0.0],  # p0: outer corner
                [-2.0, 0.0],  # p1: top outer
                [2.0, 0.0],   # p2: top inner
                [5.0, 0.0],   # p3: inner corner
                [2.0, 0.0],   # p4: bottom inner
                [-2.0, 0.0],  # p5: bottom outer
            ],
            dtype=np.float64,
        )
        ear = calculate_ear(closed_eye)
        self.assertAlmostEqual(ear, 0.0, places=7)

    def test_ear_open_eye_analytical(self):
        """Calculates EAR for a known geometric eye shape with exact analytical solution.

        Geometry:
            p0 = (-5, 0), p3 = (5, 0) -> horizontal span = 10.0
            p1 = (-2, 2), p5 = (-2, -2) -> vertical span v1 = 4.0
            p2 = (2, 2),  p4 = (2, -2)  -> vertical span v2 = 4.0
            EAR = (4.0 + 4.0) / (2.0 * 10.0) = 8.0 / 20.0 = 0.40
        """
        open_eye = np.array(
            [
                [-5.0, 0.0],
                [-2.0, 2.0],
                [2.0, 2.0],
                [5.0, 0.0],
                [2.0, -2.0],
                [-2.0, -2.0],
            ],
            dtype=np.float64,
        )
        ear = calculate_ear(open_eye)
        self.assertAlmostEqual(ear, 0.40, places=7)

    def test_ear_accepts_3d_landmarks_and_slices_to_2d(self):
        """Verifies that 3D coordinates (x, y, z from MediaPipe) are gracefully accepted and sliced."""
        open_eye_3d = np.array(
            [
                [-5.0, 0.0, 0.15],
                [-2.0, 2.0, 0.12],
                [2.0, 2.0, 0.10],
                [5.0, 0.0, 0.11],
                [2.0, -2.0, 0.13],
                [-2.0, -2.0, 0.14],
            ],
            dtype=np.float64,
        )
        ear = calculate_ear(open_eye_3d)
        self.assertAlmostEqual(ear, 0.40, places=7)

    def test_ear_zero_horizontal_span_raises(self):
        """Points collapsed onto a vertical line (horizontal span = 0) must raise ValueError."""
        degenerate_eye = np.zeros((6, 2), dtype=np.float64)
        with self.assertRaises(ValueError) as ctx:
            calculate_ear(degenerate_eye)
        self.assertIn("Degenerate eye geometry", str(ctx.exception))

    def test_ear_invalid_point_count(self):
        """Passing fewer or more than 6 points must raise ValueError."""
        with self.assertRaises(ValueError):
            calculate_ear(np.zeros((5, 2)))
        with self.assertRaises(ValueError):
            calculate_ear(np.zeros((7, 2)))

    def test_ear_non_finite_coordinates_raise(self):
        """Points containing NaN or Inf must be rejected."""
        nan_eye = np.zeros((6, 2))
        nan_eye[0, 0] = np.nan
        with self.assertRaises(ValueError) as ctx:
            calculate_ear(nan_eye)
        self.assertIn("finite numbers", str(ctx.exception))

        inf_eye = np.zeros((6, 2))
        inf_eye[3, 1] = np.inf
        with self.assertRaises(ValueError):
            calculate_ear(inf_eye)


class TestMouthAspectRatio(unittest.TestCase):
    """Test suite for calculate_mar."""

    def test_mar_6_point_resting_vs_open(self):
        """Verifies 6-point MAR correctly distinguishes between resting and open mouth.

        Resting: horizontal = 20, vertical spans = (2, 2) -> MAR = 4 / 40 = 0.10
        Open:    horizontal = 20, vertical spans = (14, 14) -> MAR = 28 / 40 = 0.70
        """
        resting_mouth = np.array(
            [
                [-10.0, 0.0],
                [-4.0, 1.0],
                [4.0, 1.0],
                [10.0, 0.0],
                [4.0, -1.0],
                [-4.0, -1.0],
            ],
            dtype=np.float64,
        )
        self.assertAlmostEqual(calculate_mar(resting_mouth), 0.10, places=7)

        open_mouth = np.array(
            [
                [-10.0, 0.0],
                [-4.0, 7.0],
                [4.0, 7.0],
                [10.0, 0.0],
                [4.0, -7.0],
                [-4.0, -7.0],
            ],
            dtype=np.float64,
        )
        self.assertAlmostEqual(calculate_mar(open_mouth), 0.70, places=7)

    def test_mar_8_point_formulation(self):
        """Verifies 8-point MAR calculation with exact analytical geometry.

        Horizontal span = 20.0 (from -10 to 10).
        Vertical spans: v1 = 12.0, v2 = 15.0, v3 = 12.0.
        Sum = 39.0. MAR = 39.0 / (2 * 20.0) = 39.0 / 40.0 = 0.975.
        """
        yawning_mouth_8 = np.array(
            [
                [-10.0, 0.0],  # p0: left corner
                [-5.0, 6.0],   # p1: top-left
                [0.0, 7.5],    # p2: top-center
                [5.0, 6.0],    # p3: top-right
                [10.0, 0.0],   # p4: right corner
                [5.0, -6.0],   # p5: bottom-right
                [0.0, -7.5],   # p6: bottom-center
                [-5.0, -6.0],  # p7: bottom-left
            ],
            dtype=np.float64,
        )
        mar = calculate_mar(yawning_mouth_8)
        self.assertAlmostEqual(mar, 0.975, places=7)

    def test_mar_zero_horizontal_span_raises(self):
        """Mouth points with zero horizontal separation must raise ValueError."""
        degenerate_mouth = np.zeros((8, 2), dtype=np.float64)
        with self.assertRaises(ValueError) as ctx:
            calculate_mar(degenerate_mouth)
        self.assertIn("Degenerate mouth geometry", str(ctx.exception))

    def test_mar_invalid_shape_raises(self):
        """Passing unsupported point counts (e.g. 4 or 10 points) must raise ValueError."""
        with self.assertRaises(ValueError):
            calculate_mar(np.zeros((4, 2)))
        with self.assertRaises(ValueError):
            calculate_mar(np.zeros((10, 2)))

    def test_mar_non_finite_coordinates_raise(self):
        """Passing NaN or Inf values must raise ValueError."""
        invalid_mouth = np.zeros((6, 2))
        invalid_mouth[2, 0] = np.nan
        with self.assertRaises(ValueError):
            calculate_mar(invalid_mouth)


class TestHeadPoseEstimation(unittest.TestCase):
    """Test suite for estimate_head_pose via cv2.solvePnP."""

    def setUp(self):
        self.image_size = (640, 480)
        self.cam_matrix = np.array(
            [
                [640.0, 0.0, 320.0],
                [0.0, 640.0, 240.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        self.model_3d = DEFAULT_CANONICAL_FACE_MODEL_3D
        self.default_tvec = np.array([[0.0], [0.0], [1000.0]], dtype=np.float64)

    def _project_model(self, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        """Helper to project 3D canonical points into 2D pixel coordinates using true camera intrinsics."""
        projected, _ = cv2.projectPoints(
            self.model_3d,
            rvec,
            tvec,
            self.cam_matrix,
            self.dist_coeffs,
        )
        return projected.reshape(-1, 2)

    def test_head_pose_neutral_orientation(self):
        """A forward-facing face with 0 rotation should produce pitch, yaw, roll near 0.0."""
        rvec_neutral = np.zeros((3, 1), dtype=np.float64)
        image_points = self._project_model(rvec_neutral, self.default_tvec)

        result: HeadPoseResult = estimate_head_pose(
            image_points=image_points,
            camera_matrix=self.cam_matrix,
            dist_coeffs=self.dist_coeffs,
        )

        self.assertTrue(result.success)
        self.assertAlmostEqual(result.pitch, 0.0, delta=0.1)
        self.assertAlmostEqual(result.yaw, 0.0, delta=0.1)
        self.assertAlmostEqual(result.roll, 0.0, delta=0.1)

    def test_head_pose_yaw_rotation(self):
        """Driver looking right by 25 degrees should be accurately recovered in yaw angle."""
        yaw_rad = np.radians(25.0)
        # Rotation around Y axis
        r_mat = np.array(
            [
                [np.cos(yaw_rad), 0.0, np.sin(yaw_rad)],
                [0.0, 1.0, 0.0],
                [-np.sin(yaw_rad), 0.0, np.cos(yaw_rad)],
            ],
            dtype=np.float64,
        )
        rvec_yaw, _ = cv2.Rodrigues(r_mat)
        image_points = self._project_model(rvec_yaw, self.default_tvec)

        result = estimate_head_pose(
            image_points=image_points,
            camera_matrix=self.cam_matrix,
            dist_coeffs=self.dist_coeffs,
        )

        self.assertTrue(result.success)
        self.assertAlmostEqual(result.yaw, 25.0, delta=0.5)
        self.assertAlmostEqual(result.pitch, 0.0, delta=0.5)
        self.assertAlmostEqual(result.roll, 0.0, delta=0.5)

    def test_head_pose_pitch_rotation(self):
        """Driver looking down (e.g. phone in lap) by 20 degrees should be recovered in pitch angle."""
        pitch_rad = np.radians(20.0)
        # Rotation around X axis
        r_mat = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(pitch_rad), -np.sin(pitch_rad)],
                [0.0, np.sin(pitch_rad), np.cos(pitch_rad)],
            ],
            dtype=np.float64,
        )
        rvec_pitch, _ = cv2.Rodrigues(r_mat)
        image_points = self._project_model(rvec_pitch, self.default_tvec)

        result = estimate_head_pose(
            image_points=image_points,
            camera_matrix=self.cam_matrix,
            dist_coeffs=self.dist_coeffs,
        )

        self.assertTrue(result.success)
        self.assertAlmostEqual(result.pitch, 20.0, delta=0.5)
        self.assertAlmostEqual(result.yaw, 0.0, delta=0.5)
        self.assertAlmostEqual(result.roll, 0.0, delta=0.5)

    def test_head_pose_camera_intrinsics_from_image_size(self):
        """Verifies that providing image_size builds a valid pinhole matrix and successfully runs."""
        rvec_neutral = np.zeros((3, 1), dtype=np.float64)
        image_points = self._project_model(rvec_neutral, self.default_tvec)

        result = estimate_head_pose(
            image_points=image_points,
            image_size=self.image_size,
        )

        self.assertTrue(result.success)
        self.assertAlmostEqual(result.yaw, 0.0, delta=0.2)

    def test_head_pose_missing_intrinsics_raises(self):
        """Omitting both camera_matrix and image_size must raise ValueError."""
        with self.assertRaises(ValueError) as ctx:
            estimate_head_pose(image_points=np.zeros((6, 2)))
        self.assertIn("Either 'camera_matrix' or 'image_size'", str(ctx.exception))

    def test_head_pose_point_count_mismatch_raises(self):
        """Mismatch between image_points count and model_points count must raise ValueError."""
        with self.assertRaises(ValueError) as ctx:
            estimate_head_pose(
                image_points=np.zeros((5, 2)),
                image_size=self.image_size,
            )
        self.assertIn("Point count mismatch", str(ctx.exception))

    def test_head_pose_non_finite_points_raises(self):
        """Image points containing NaN or Inf must raise ValueError."""
        bad_pts = np.zeros((6, 2))
        bad_pts[1, 1] = np.nan
        with self.assertRaises(ValueError):
            estimate_head_pose(image_points=bad_pts, image_size=self.image_size)


if __name__ == "__main__":
    unittest.main(verbosity=2)
