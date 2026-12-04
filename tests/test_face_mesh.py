"""Unit test suite for MediaPipe FaceMesh detection and landmark integration pipeline.

Covers:
- Missing face detection (black frames, random noise)
- Degenerate landmark geometries and non-finite coordinate handling
- Failed frame reads (None frame, empty array, non-array types, closed detector)
- Grayscale and BGRA image conversions
- Annotation alignment and frame synchronization
"""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.data.dataset import GenericVideoDataset, YawDDAnnotationParser
from src.detection.face_mesh import (
    HEAD_POSE_LANDMARKS_6,
    LEFT_EYE_LANDMARKS_6,
    MOUTH_INNER_LANDMARKS_8,
    MOUTH_OUTER_LANDMARKS_8,
    RIGHT_EYE_LANDMARKS_6,
    FaceLandmarkResult,
    FaceMeshDetector,
)
from src.detection.metrics import calculate_ear, calculate_mar


class TestFaceMeshDetector(unittest.TestCase):
    """Test suite verifying FaceMeshDetector robustness under real and edge-case inputs."""

    @classmethod
    def setUpClass(cls):
        cls.detector = FaceMeshDetector(static_image_mode=True, refine_landmarks=True)

    @classmethod
    def tearDownClass(cls):
        cls.detector.close()

    # --------------------------------------------------------------------------
    # 1. Missing Face Detection Tests
    # --------------------------------------------------------------------------
    def test_missing_face_black_frame(self):
        """Solid black frame must return face_detected=False without raising exceptions."""
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = self.detector.process_frame(black_frame)

        self.assertFalse(res.face_detected)
        self.assertIsNone(res.landmarks)
        self.assertIsNone(res.ear_left)
        self.assertIsNone(res.ear_right)
        self.assertIsNone(res.ear_mean)
        self.assertIsNone(res.mar)
        self.assertIsNone(res.head_pose)
        self.assertIn("No face detected", str(res.error_message))

    def test_missing_face_random_noise(self):
        """Random pixel noise frame must return face_detected=False cleanly."""
        np.random.seed(42)
        noise_frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        res = self.detector.process_frame(noise_frame)

        self.assertFalse(res.face_detected)
        self.assertIsNone(res.landmarks)
        self.assertIn("No face detected", str(res.error_message))

    # --------------------------------------------------------------------------
    # 2. Failed Frame Reads and Invalid Input Types
    # --------------------------------------------------------------------------
    def test_failed_frame_read_none_input(self):
        """None frame input must return safe FaceLandmarkResult with face_detected=False."""
        res = self.detector.process_frame(None)
        self.assertFalse(res.face_detected)
        self.assertIn("None", str(res.error_message))

    def test_failed_frame_read_empty_ndarray(self):
        """Empty ndarray must return face_detected=False with diagnostic error."""
        res = self.detector.process_frame(np.array([], dtype=np.uint8))
        self.assertFalse(res.face_detected)
        self.assertIn("empty", str(res.error_message).lower())

    def test_failed_frame_read_non_array_type(self):
        """Passing non-numpy object (e.g. string or list) must fail safely."""
        res = self.detector.process_frame("corrupted_video_frame.jpg")  # type: ignore
        self.assertFalse(res.face_detected)
        self.assertIn("ndarray", str(res.error_message))

    def test_failed_frame_read_zero_dimensions(self):
        """Image with 0 height or width must return face_detected=False cleanly."""
        zero_dim = np.zeros((0, 640, 3), dtype=np.uint8)
        res = self.detector.process_frame(zero_dim)
        self.assertFalse(res.face_detected)

    def test_closed_detector_call_returns_error(self):
        """Invoking process_frame on a closed detector instance must return error cleanly."""
        temp_detector = FaceMeshDetector(static_image_mode=True)
        temp_detector.close()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        res = temp_detector.process_frame(frame)
        self.assertFalse(res.face_detected)
        self.assertIn("closed", str(res.error_message))

    # --------------------------------------------------------------------------
    # 3. Channel & Format Variations
    # --------------------------------------------------------------------------
    def test_grayscale_frame_input_handling(self):
        """2D single-channel grayscale image must convert without crashing."""
        gray = np.zeros((240, 320), dtype=np.uint8)
        res = self.detector.process_frame(gray)
        self.assertFalse(res.face_detected)

    def test_bgra_4_channel_frame_input_handling(self):
        """4-channel BGRA frame must convert to RGB without raising cv2 error."""
        bgra = np.zeros((240, 320, 4), dtype=np.uint8)
        res = self.detector.process_frame(bgra)
        self.assertFalse(res.face_detected)

    # --------------------------------------------------------------------------
    # 4. Landmark Set Constants Integrity
    # --------------------------------------------------------------------------
    def test_landmark_indices_constants(self):
        """Ensure canonical indices have expected counts, uniqueness, and valid ranges."""
        self.assertEqual(len(RIGHT_EYE_LANDMARKS_6), 6)
        self.assertEqual(len(LEFT_EYE_LANDMARKS_6), 6)
        self.assertEqual(len(MOUTH_INNER_LANDMARKS_8), 8)
        self.assertEqual(len(MOUTH_OUTER_LANDMARKS_8), 8)
        self.assertEqual(len(HEAD_POSE_LANDMARKS_6), 6)

        for s in (RIGHT_EYE_LANDMARKS_6, LEFT_EYE_LANDMARKS_6, MOUTH_INNER_LANDMARKS_8, MOUTH_OUTER_LANDMARKS_8, HEAD_POSE_LANDMARKS_6):
            self.assertEqual(len(s), len(set(s)), "Indices must be unique within contour set.")
            for idx in s:
                self.assertTrue(0 <= idx < 478, f"Index {idx} out of MediaPipe range.")

    # --------------------------------------------------------------------------
    # 5. Invalid Landmarks and Degenerate Geometry Handling
    # --------------------------------------------------------------------------
    def test_degenerate_zero_span_eye_handled(self):
        """Eye points with zero horizontal span must raise ValueError in calculate_ear."""
        degenerate_eye = np.zeros((6, 2), dtype=np.float64)
        with self.assertRaises(ValueError) as ctx:
            calculate_ear(degenerate_eye)
        self.assertIn("Degenerate eye geometry", str(ctx.exception))

    def test_degenerate_zero_span_mouth_handled(self):
        """Mouth points with zero horizontal span must raise ValueError in calculate_mar."""
        degenerate_mouth = np.zeros((8, 2), dtype=np.float64)
        with self.assertRaises(ValueError) as ctx:
            calculate_mar(degenerate_mouth)
        self.assertIn("Degenerate mouth geometry", str(ctx.exception))

    def test_non_finite_coordinates_raise_value_error(self):
        """Landmarks with NaN or Inf must raise ValueError."""
        nan_pts = np.array([[0.0, 0.0], [np.nan, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0], [5.0, 5.0]])
        with self.assertRaises(ValueError):
            calculate_ear(nan_pts)

        inf_pts = np.array([[0.0, 0.0], [np.inf, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0], [5.0, 5.0], [6.0, 6.0], [7.0, 7.0]])
        with self.assertRaises(ValueError):
            calculate_mar(inf_pts)


class TestAnnotationAlignment(unittest.TestCase):
    """Test suite verifying temporal and sequential annotation alignment."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_annotation_alignment_matching_frames(self):
        """Ensure YawDD interval parser generates continuous, exact frame alignments."""
        txt_path = self.temp_path / "sample_alignment.txt"
        txt_path.write_text(
            "# Action intervals\n"
            "0 10 Normal\n"
            "11 25 Yawning\n"
            "26 30 Normal\n",
            encoding="utf-8",
        )

        mapping = YawDDAnnotationParser.parse(txt_path)
        self.assertEqual(len(mapping), 31)

        for i in range(0, 11):
            self.assertEqual(mapping[i]["raw_label"], "Normal")
            self.assertFalse(mapping[i]["is_yawning"])

        for i in range(11, 26):
            self.assertEqual(mapping[i]["raw_label"], "Yawning")
            self.assertTrue(mapping[i]["is_yawning"])

        for i in range(26, 31):
            self.assertEqual(mapping[i]["raw_label"], "Normal")
            self.assertFalse(mapping[i]["is_yawning"])

    def test_streaming_alignment_with_video(self):
        """Synthetic video stream must perfectly align frame_idx and timestamps with ground truth."""
        video_path = self.temp_path / "align_test.avi"
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        out = cv2.VideoWriter(str(video_path), fourcc, 10.0, (160, 120))
        for i in range(5):
            out.write(np.zeros((120, 160, 3), dtype=np.uint8))
        out.release()

        gt_map = {
            2: {"raw_label": "Yawning", "is_yawning": True},
            3: {"raw_label": "Yawning", "is_yawning": True},
        }

        dataset = GenericVideoDataset(video_path=video_path, annotations=gt_map)
        samples = list(dataset.stream_frames())

        self.assertEqual(len(samples), 5)
        for i, s in enumerate(samples):
            self.assertEqual(s.frame_idx, i)
            self.assertAlmostEqual(s.timestamp, i / 10.0, delta=0.01)
            if i in (2, 3):
                self.assertIsNotNone(s.ground_truth)
                self.assertTrue(s.ground_truth["is_yawning"])
            else:
                self.assertIsNone(s.ground_truth)

    def test_real_video_landmark_and_annotation_alignment(self):
        """If real YawDD video is present in data/raw/yawdd, verify first frame detection and metric ranges."""
        real_video = Path("data/raw/yawdd/1-FemaleNoGlasses-Normal.avi")
        if not real_video.is_file():
            self.skipTest("Raw YawDD video not present in local test environment.")

        cap = cv2.VideoCapture(str(real_video))
        ret, frame = cap.read()
        cap.release()
        self.assertTrue(ret, "Failed to read initial frame from real YawDD video.")

        with FaceMeshDetector(static_image_mode=True, refine_landmarks=True) as detector:
            res = detector.process_frame(frame)
            self.assertTrue(res.face_detected)
            self.assertIsNotNone(res.landmarks)
            self.assertEqual(res.landmarks.shape, (478, 3))

            # Validate realistic physiological ranges
            self.assertIsNotNone(res.ear_mean)
            self.assertGreater(res.ear_mean, 0.20, "EAR for open eyes should be > 0.20")
            self.assertLess(res.ear_mean, 0.60, "EAR should be < 0.60")

            self.assertIsNotNone(res.mar)
            self.assertGreaterEqual(res.mar, 0.0, "MAR must be non-negative")
            self.assertLess(res.mar, 0.30, "Resting closed mouth MAR should be small (< 0.30)")

            self.assertIsNotNone(res.head_pose)
            self.assertTrue(res.head_pose.success)


if __name__ == "__main__":
    unittest.main(verbosity=2)
