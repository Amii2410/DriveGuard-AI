"""Unit test suite for Dataset Validator and Streaming Dataset Loader.

Tests:
- File existence, format constraints, and header parsing.
- Fast metadata inspection vs. full decode integrity checks.
- Low FPS warnings and configurable threshold behaviors.
- CSV and TXT annotation structure, timestamp monotonicity, and taxonomy mappings.
- Video streaming iterator and FrameSample generation without memory leaks.
"""

from pathlib import Path
import csv
import tempfile
import unittest

import cv2
import numpy as np

from src.data.dataset import GenericVideoDataset, YawDDAnnotationParser
from src.data.validator import (
    DatasetValidator,
    ValidationReport,
    ValidationSeverity,
)


class TestDatasetValidator(unittest.TestCase):
    """Test suite for DatasetValidator using temporary synthetic video fixtures."""

    @classmethod
    def setUpClass(cls):
        # Create a shared temporary directory for synthetic fixtures
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.temp_path = Path(cls.temp_dir.name)

        # Generate a small 10-frame synthetic test video (640x480, 25 FPS)
        cls.synthetic_video_path = cls.temp_path / "synthetic_test_25fps.avi"
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        out = cv2.VideoWriter(str(cls.synthetic_video_path), fourcc, 25.0, (640, 480))
        for i in range(10):
            frame = np.full((480, 640, 3), i * 25, dtype=np.uint8)
            out.write(frame)
        out.release()

        # Generate a low-fps synthetic video (320x240, 5 FPS, 5 frames) with .avi extension
        cls.low_fps_video_path = cls.temp_path / "synthetic_low_fps.avi"
        fourcc_avi = cv2.VideoWriter_fourcc(*"MJPG")
        out_low = cv2.VideoWriter(str(cls.low_fps_video_path), fourcc_avi, 5.0, (320, 240))
        for i in range(5):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            out_low.write(frame)
        out_low.release()

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def setUp(self):
        self.validator = DatasetValidator()

    def test_missing_video_file_reports_error(self):
        """Validating a non-existent video path must return an invalid report with ERROR severity."""
        report = self.validator.validate_video(self.temp_path / "non_existent.mp4")
        self.assertFalse(report.is_valid)
        self.assertTrue(report.has_errors)
        self.assertTrue(any(e.field == "existence" for e in report.errors))

    def test_unsupported_video_extension_reports_error(self):
        """File with unsupported extension (.txt) must be rejected with format ERROR."""
        dummy_file = self.temp_path / "dummy.txt"
        dummy_file.write_text("not a video", encoding="utf-8")

        report = self.validator.validate_video(dummy_file)
        self.assertFalse(report.is_valid)
        self.assertTrue(any(e.field == "format" for e in report.errors))

    def test_corrupted_zero_byte_video_reports_error(self):
        """0-byte video file must be rejected as unopenable."""
        corrupted = self.temp_path / "empty.avi"
        corrupted.touch()

        report = self.validator.validate_video(corrupted)
        self.assertFalse(report.is_valid)
        self.assertTrue(any(e.field == "codec" for e in report.errors))

    def test_synthetic_video_metadata_extraction(self):
        """Valid synthetic video must pass inspection and extract matching dimensions and FPS."""
        report = self.validator.validate_video(self.synthetic_video_path)
        self.assertTrue(report.is_valid)
        self.assertFalse(report.has_errors)
        self.assertIsNotNone(report.video_metadata)

        meta = report.video_metadata
        self.assertEqual(meta.width, 640)
        self.assertEqual(meta.height, 480)
        self.assertAlmostEqual(meta.fps, 25.0, delta=0.5)
        self.assertEqual(meta.frame_count, 10)
        self.assertTrue(meta.is_readable)

    def test_full_decode_integrity_check(self):
        """Full decode check must step through all 10 frames and log INFO confirmation."""
        report = self.validator.validate_video(
            self.synthetic_video_path,
            check_full_decode=True,
        )
        self.assertTrue(report.is_valid)
        self.assertTrue(any(i.field == "decode_integrity" for i in report.infos))

    def test_low_fps_produces_warning_not_error(self):
        """FPS below target threshold triggers WARNING but does not fail report validity."""
        report = self.validator.validate_video(
            self.low_fps_video_path,
            dataset_type="yawdd",  # yawdd profile requires min_fps = 25.0
        )
        self.assertTrue(report.is_valid)  # Warnings do not invalidate report
        self.assertTrue(any(w.field == "fps" for w in report.warnings))

    def test_csv_annotations_valid_monotonic(self):
        """Valid CSV annotation with monotonic timestamps and known labels must pass."""
        csv_path = self.temp_path / "annotations_valid.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame_idx", "timestamp", "label"])
            writer.writerow([0, 0.0, "normal_alert"])
            writer.writerow([5, 0.2, "drowsy_microsleep"])
            writer.writerow([9, 0.36, "yawning"])

        report = self.validator.validate_annotations(csv_path)
        self.assertTrue(report.is_valid)
        self.assertFalse(report.has_errors)
        self.assertEqual(report.annotation_summary["total_annotations"], 3)

    def test_csv_annotations_non_monotonic_timestamp_fails(self):
        """Out-of-order timestamps must produce a timestamp ERROR."""
        csv_path = self.temp_path / "annotations_inverted.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame_idx", "timestamp", "label"])
            writer.writerow([0, 1.0, "normal"])
            writer.writerow([1, 0.5, "normal"])  # Jumps backward in time

        report = self.validator.validate_annotations(csv_path)
        self.assertFalse(report.is_valid)
        self.assertTrue(any(e.field == "timestamp" for e in report.errors))

    def test_csv_annotations_exceeding_duration_fails(self):
        """Timestamp exceeding video duration must produce timestamp_bounds ERROR."""
        meta = self.validator.validate_video(self.synthetic_video_path).video_metadata
        self.assertIsNotNone(meta)

        csv_path = self.temp_path / "annotations_overflow.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["frame_idx", "timestamp", "label"])
            writer.writerow([0, 0.0, "normal"])
            writer.writerow([1, 99.0, "normal"])  # Exceeds 0.4s synthetic video duration

        report = self.validator.validate_annotations(csv_path, video_metadata=meta)
        self.assertFalse(report.is_valid)
        self.assertTrue(any(e.field == "timestamp_bounds" for e in report.errors))

    def test_yawdd_annotation_parser(self):
        """YawDD format parser must map frame intervals to sequential dictionary."""
        txt_path = self.temp_path / "yawdd_sample.txt"
        txt_path.write_text(
            "# YawDD interval file\n0 2 Normal\n3 4 Yawning\n",
            encoding="utf-8",
        )

        parsed = YawDDAnnotationParser.parse(txt_path)
        self.assertEqual(len(parsed), 5)  # frames 0, 1, 2, 3, 4
        self.assertFalse(parsed[0]["is_yawning"])
        self.assertTrue(parsed[3]["is_yawning"])
        self.assertTrue(parsed[4]["is_yawning"])


class TestGenericVideoDataset(unittest.TestCase):
    """Test suite for GenericVideoDataset streaming loader."""

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.video_path = Path(cls.temp_dir.name) / "stream_test.avi"

        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        out = cv2.VideoWriter(str(cls.video_path), fourcc, 20.0, (320, 240))
        for i in range(6):
            frame = np.full((240, 320, 3), i * 40, dtype=np.uint8)
            out.write(frame)
        out.release()

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_stream_frames_sequential(self):
        """Verifies dataset generator yields expected frames with correct indices and dimensions."""
        dataset = GenericVideoDataset(self.video_path)
        self.assertEqual(len(dataset), 6)

        frames = list(dataset.stream_frames())
        self.assertEqual(len(frames), 6)

        for i, sample in enumerate(frames):
            self.assertEqual(sample.frame_idx, i)
            self.assertEqual(sample.frame.shape, (240, 320, 3))
            self.assertAlmostEqual(sample.timestamp, i / 20.0, delta=0.01)
            self.assertEqual(sample.metadata["width"], 320)
            self.assertEqual(sample.metadata["fps"], 20.0)

    def test_stream_with_annotations(self):
        """Verifies ground truth is properly attached when provided to GenericVideoDataset."""
        gt_dict = {
            2: {"is_yawning": True},
            3: {"is_yawning": True},
        }
        dataset = GenericVideoDataset(self.video_path, annotations=gt_dict)
        samples = list(dataset.stream_frames())

        self.assertIsNone(samples[0].ground_truth)
        self.assertIsNotNone(samples[2].ground_truth)
        self.assertTrue(samples[2].ground_truth["is_yawning"])

    def test_missing_video_raises_file_not_found(self):
        """Initializing loader with non-existent video path must raise FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            GenericVideoDataset("non_existent_file.mp4")


if __name__ == "__main__":
    unittest.main(verbosity=2)
