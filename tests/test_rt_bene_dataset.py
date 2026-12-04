"""Unit tests for RT-BENE Dataset Integration, Label Parsing, Validation, and Split Integrity.

All tests utilize small synthetic in-memory/temp image fixtures to guarantee
100% deterministic, offline execution with zero physical dataset dependencies.
"""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.data.dataset import FrameSample, RTBENEDataset, RTBENESample
from src.data.validator import (
    DatasetValidator,
    ValidationSeverity,
    parse_rt_bene_label,
    parse_rt_bene_subjects_csv,
)


class TestRTBENELabelParsing(unittest.TestCase):
    """Verifies label mapping for RT-BENE ground-truth values."""

    def test_label_mapping_open(self):
        """0.0 maps to open eye (DriveGuard taxonomy: eye_state=1, label='open')."""
        state, label = parse_rt_bene_label(0.0)
        self.assertEqual(state, 1)
        self.assertEqual(label, "open")

        state_str, label_str = parse_rt_bene_label("0.0")
        self.assertEqual(state_str, 1)
        self.assertEqual(label_str, "open")

        state_int, label_int = parse_rt_bene_label(0)
        self.assertEqual(state_int, 1)
        self.assertEqual(label_int, "open")

    def test_label_mapping_closed(self):
        """1.0 maps to closed eye / blink (DriveGuard taxonomy: eye_state=0, label='closed')."""
        state, label = parse_rt_bene_label(1.0)
        self.assertEqual(state, 0)
        self.assertEqual(label, "closed")

        state_str, label_str = parse_rt_bene_label("1.0")
        self.assertEqual(state_str, 0)
        self.assertEqual(label_str, "closed")

        state_int, label_int = parse_rt_bene_label(1)
        self.assertEqual(state_int, 0)
        self.assertEqual(label_int, "closed")

    def test_label_mapping_uncertain(self):
        """0.5 maps to uncertain / annotator disagreement (eye_state=None, label='uncertain')."""
        state, label = parse_rt_bene_label(0.5)
        self.assertIsNone(state)
        self.assertEqual(label, "uncertain")

        state_str, label_str = parse_rt_bene_label("0.5")
        self.assertIsNone(state_str)
        self.assertEqual(label_str, "uncertain")

    def test_label_mapping_invalid(self):
        """Out-of-range or non-numeric values return (None, 'invalid')."""
        self.assertEqual(parse_rt_bene_label("invalid"), (None, "invalid"))
        self.assertEqual(parse_rt_bene_label(2.0), (None, "invalid"))
        self.assertEqual(parse_rt_bene_label(-0.5), (None, "invalid"))
        self.assertEqual(parse_rt_bene_label(""), (None, "invalid"))


class TestRTBENESubjectsParsing(unittest.TestCase):
    """Verifies parsing of the official rt_bene_subjects.csv file."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "rt_bene_subjects.csv"

        # Create synthetic subjects CSV
        content = (
            "0,s000_blink_labels.csv,s000_noglasses/natural/left/,s000_noglasses/natural/right/,validation,3\n"
            "1,s001_blink_labels.csv,s001_noglasses/natural/left/,s001_noglasses/natural/right/,training,0\n"
            "5,s005_blink_labels.csv,s005_noglasses/natural/left/,s005_noglasses/natural/right/,training,2\n"
            "6,s006_blink_labels.csv,s006_noglasses/natural/left/,s006_noglasses/natural/right/,discarded,-1\n"
        )
        self.csv_path.write_text(content, encoding="utf-8")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_parse_subjects_csv(self):
        """Parses CSV into subject metadata dictionaries accurately."""
        meta = parse_rt_bene_subjects_csv(self.csv_path)
        self.assertEqual(len(meta), 4)
        self.assertIn("s000", meta)
        self.assertIn("s001", meta)
        self.assertIn("s005", meta)
        self.assertIn("s006", meta)

        s000 = meta["s000"]
        self.assertEqual(s000["subject_index"], 0)
        self.assertEqual(s000["label_file"], "s000_blink_labels.csv")
        self.assertEqual(s000["split"], "validation")
        self.assertEqual(s000["fold"], 3)

        s006 = meta["s006"]
        self.assertEqual(s006["split"], "discarded")
        self.assertEqual(s006["fold"], -1)

    def test_parse_subjects_csv_nonexistent(self):
        """Nonexistent CSV path raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            parse_rt_bene_subjects_csv(Path(self.temp_dir.name) / "missing.csv")


class TestRTBENESampleValidation(unittest.TestCase):
    """Verifies single-image validation and decoding checks via DatasetValidator."""

    def setUp(self):
        self.validator = DatasetValidator("configs/dataset_schema.yaml")
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_validate_valid_sample(self):
        """Valid 60x36 image with label 0.0 passes validation with zero errors."""
        img_path = self.temp_path / "left_000001_rgb.png"
        img = np.zeros((36, 60, 3), dtype=np.uint8)
        cv2.imwrite(str(img_path), img)

        report = self.validator.validate_rt_bene_sample(img_path, raw_label=0.0, check_decode=True)
        self.assertTrue(report.is_valid)
        self.assertEqual(len(report.errors), 0)
        self.assertEqual(report.annotation_summary["eye_state_label"], "open")
        self.assertEqual(report.annotation_summary["eye_state"], 1)

    def test_validate_uncertain_sample(self):
        """Label 0.5 produces a WARNING with field 'uncertain_sample'."""
        img_path = self.temp_path / "left_000002_rgb.png"
        img = np.zeros((36, 60, 3), dtype=np.uint8)
        cv2.imwrite(str(img_path), img)

        report = self.validator.validate_rt_bene_sample(img_path, raw_label=0.5, check_decode=True)
        self.assertTrue(report.is_valid)
        self.assertEqual(len(report.warnings), 1)
        self.assertEqual(report.warnings[0].field, "uncertain_sample")
        self.assertEqual(report.annotation_summary["eye_state_label"], "uncertain")
        self.assertIsNone(report.annotation_summary["eye_state"])

    def test_validate_missing_image(self):
        """Nonexistent image reports fatal error."""
        missing = self.temp_path / "missing.png"
        report = self.validator.validate_rt_bene_sample(missing, raw_label=1.0)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("does not exist" in err.message for err in report.errors))

    def test_validate_invalid_extension(self):
        """Non-PNG extension reports fatal error."""
        bad_ext = self.temp_path / "eye.jpg"
        bad_ext.touch()
        report = self.validator.validate_rt_bene_sample(bad_ext, raw_label=1.0)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("Unsupported RT-BENE extension" in err.message for err in report.errors))

    def test_validate_corrupt_image(self):
        """Corrupt 0-byte or non-image PNG reports fatal decode error."""
        corrupt = self.temp_path / "corrupt.png"
        corrupt.write_bytes(b"invalid image bytes")
        report = self.validator.validate_rt_bene_sample(corrupt, raw_label=1.0, check_decode=True)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("failed to decode" in err.message.lower() for err in report.errors))

    def test_validate_undersized_image(self):
        """Dimensions below 30x20 report fatal error."""
        undersized = self.temp_path / "tiny.png"
        cv2.imwrite(str(undersized), np.zeros((10, 10, 3), dtype=np.uint8))
        report = self.validator.validate_rt_bene_sample(undersized, raw_label=1.0, check_decode=True)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("below RT-BENE minimum" in err.message for err in report.errors))


class TestRTBENEDatasetSplitsAndIntegrity(unittest.TestCase):
    """Verifies subject-independent train/val/test splits and zero data leakage."""

    def test_official_folds_are_disjoint(self):
        """Official Folds 0, 1, 2, 3 are pairwise disjoint."""
        f0 = set(RTBENEDataset.OFFICIAL_FOLDS[0])
        f1 = set(RTBENEDataset.OFFICIAL_FOLDS[1])
        f2 = set(RTBENEDataset.OFFICIAL_FOLDS[2])
        f3 = set(RTBENEDataset.OFFICIAL_FOLDS[3])

        self.assertTrue(f0.isdisjoint(f1))
        self.assertTrue(f0.isdisjoint(f2))
        self.assertTrue(f0.isdisjoint(f3))
        self.assertTrue(f1.isdisjoint(f2))
        self.assertTrue(f1.isdisjoint(f3))
        self.assertTrue(f2.isdisjoint(f3))

        total_subjects = f0 | f1 | f2 | f3
        self.assertEqual(len(total_subjects), 16)

    def test_held_out_splits_are_strictly_disjoint(self):
        """Held-out 3-way train, val, and test splits have ZERO subject overlap (no leakage)."""
        train_s = set(RTBENEDataset.DEFAULT_HELD_OUT_TRAIN)
        val_s = set(RTBENEDataset.DEFAULT_HELD_OUT_VAL)
        test_s = set(RTBENEDataset.DEFAULT_HELD_OUT_TEST)

        self.assertTrue(train_s.isdisjoint(val_s))
        self.assertTrue(train_s.isdisjoint(test_s))
        self.assertTrue(val_s.isdisjoint(test_s))
        self.assertEqual(len(train_s | val_s | test_s), 16)

    def test_custom_splits_leakage_detection(self):
        """Custom splits with overlapping subjects raise ValueError."""
        temp_dir = tempfile.TemporaryDirectory()
        temp_path = Path(temp_dir.name)
        try:
            bad_splits = {
                "train": ["s001", "s002"],
                "val": ["s002", "s003"],  # s002 overlaps
                "test": ["s004"],
            }
            with self.assertRaises(ValueError) as ctx:
                RTBENEDataset(temp_path, split="train", custom_splits=bad_splits)
            self.assertIn("Data leakage detected", str(ctx.exception))
        finally:
            temp_dir.cleanup()


class TestRTBENEDatasetLoading(unittest.TestCase):
    """Verifies synthetic dataset directory loading, streaming, and exclusions."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_dir = Path(self.temp_dir.name)

        # Create subjects CSV: s001 (fold 0), s005 (fold 2), s000 (fold 3)
        subjects_csv = self.dataset_dir / "rt_bene_subjects.csv"
        csv_content = (
            "0,s000_blink_labels.csv,s000_noglasses/natural/left/,s000_noglasses/natural/right/,validation,3\n"
            "1,s001_blink_labels.csv,s001_noglasses/natural/left/,s001_noglasses/natural/right/,training,0\n"
            "5,s005_blink_labels.csv,s005_noglasses/natural/left/,s005_noglasses/natural/right/,training,2\n"
        )
        subjects_csv.write_text(csv_content, encoding="utf-8")

        # Create subject images and label CSVs
        # Each subject has 3 frames: frame 1 (0.0 open), frame 2 (1.0 closed), frame 3 (0.5 uncertain)
        dummy_eye = np.zeros((36, 60, 3), dtype=np.uint8)

        for sub_id in ["s000", "s001", "s005"]:
            left_dir = self.dataset_dir / f"{sub_id}_noglasses/natural/left"
            right_dir = self.dataset_dir / f"{sub_id}_noglasses/natural/right"
            left_dir.mkdir(parents=True, exist_ok=True)
            right_dir.mkdir(parents=True, exist_ok=True)

            label_lines = [
                "left_000001_rgb.png,0.0\n",
                "left_000002_rgb.png,1.0\n",
                "left_000003_rgb.png,0.5\n",  # uncertain
            ]
            (self.dataset_dir / f"{sub_id}_blink_labels.csv").write_text("".join(label_lines), encoding="utf-8")

            for frame_idx in ["000001", "000002", "000003"]:
                cv2.imwrite(str(left_dir / f"left_{frame_idx}_rgb.png"), dummy_eye)
                cv2.imwrite(str(right_dir / f"right_{frame_idx}_rgb.png"), dummy_eye)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_uncertain_label_exclusion_by_default(self):
        """By default (include_uncertain=False), 0.5 samples are excluded from binary classification."""
        ds = RTBENEDataset(self.dataset_dir, include_uncertain=False)
        # 3 subjects * 2 binary frames * 2 eyes = 12 images
        self.assertEqual(len(ds), 12)
        dist = ds.get_label_distribution()
        self.assertEqual(dist["open"], 6)
        self.assertEqual(dist["closed"], 6)
        self.assertEqual(dist.get("uncertain", 0), 0)

    def test_uncertain_label_inclusion(self):
        """With include_uncertain=True, 0.5 samples are retained and counted."""
        ds = RTBENEDataset(self.dataset_dir, include_uncertain=True)
        # 3 subjects * 3 frames * 2 eyes = 18 images
        self.assertEqual(len(ds), 18)
        self.assertEqual(ds.get_uncertain_count(), 6)

    def test_split_filtering(self):
        """Split filters partition samples strictly by subject without leakage."""
        # 'train' includes s001 (Fold 0), excludes s005 (Fold 2) and s000 (Fold 3)
        train_ds = RTBENEDataset(self.dataset_dir, split="train", include_uncertain=False)
        self.assertEqual(train_ds.get_subject_list(), ["s001"])
        self.assertEqual(len(train_ds), 4)  # 2 binary frames * 2 eyes

        # 'val' includes s005 (Fold 2)
        val_ds = RTBENEDataset(self.dataset_dir, split="val", include_uncertain=False)
        self.assertEqual(val_ds.get_subject_list(), ["s005"])
        self.assertEqual(len(val_ds), 4)

        # 'test' includes s000 (Fold 3)
        test_ds = RTBENEDataset(self.dataset_dir, split="test", include_uncertain=False)
        self.assertEqual(test_ds.get_subject_list(), ["s000"])
        self.assertEqual(len(test_ds), 4)

    def test_eye_sides_selection(self):
        """Filtering eye_sides=('left',) loads only left eyes."""
        ds = RTBENEDataset(self.dataset_dir, eye_sides=("left",), include_uncertain=False)
        self.assertEqual(len(ds), 6)  # 3 subjects * 2 frames * 1 eye
        self.assertTrue(all(s.eye_side == "left" for s in ds.samples))

    def test_loader_getitem_and_image_decode(self):
        """Sample indexing dynamically decodes pixel array."""
        ds = RTBENEDataset(self.dataset_dir, grayscale=True)
        sample = ds[0]
        self.assertIsInstance(sample, RTBENESample)
        self.assertIsNotNone(sample.image)
        self.assertEqual(sample.image.shape, (36, 60))

    def test_stream_frames_compatibility(self):
        """stream_frames yields FrameSample instances compatible with DriveGuard AI pipeline."""
        ds = RTBENEDataset(self.dataset_dir)
        frames = list(ds.stream_frames())
        self.assertGreater(len(frames), 0)

        f0 = frames[0]
        self.assertIsInstance(f0, FrameSample)
        self.assertEqual(f0.frame.shape, (36, 60, 3))  # 3-channel BGR
        self.assertIn("eye_state", f0.ground_truth)
        self.assertIn("is_closed", f0.ground_truth)
        self.assertIn("is_open", f0.ground_truth)
        self.assertEqual(f0.metadata["dataset"], "rt_bene")

    def test_dataset_audit(self):
        """DatasetValidator.validate_rt_bene_dataset audits directory accurately."""
        validator = DatasetValidator("configs/dataset_schema.yaml")
        audit = validator.validate_rt_bene_dataset(self.dataset_dir, check_decode=True)

        self.assertTrue(audit["exists"])
        self.assertTrue(audit["subjects_csv_found"])
        self.assertEqual(audit["total_subjects"], 3)
        self.assertEqual(audit["total_annotations"], 9)
        self.assertEqual(audit["total_images_checked"], 18)
        self.assertEqual(audit["valid_binary_images"], 12)
        self.assertEqual(audit["uncertain_images"], 6)
        self.assertEqual(audit["class_distribution"]["open"], 6)
        self.assertEqual(audit["class_distribution"]["closed"], 6)


class TestExtractedRTBENEDataset(unittest.TestCase):
    """Verifies physical dataset layout and loading when extracted on disk."""

    @classmethod
    def setUpClass(cls):
        cls.raw_dir = Path("data/raw/rt_bene")
        cls.has_extracted = (
            cls.raw_dir.is_dir()
            and (cls.raw_dir / "rt_bene_subjects.csv").is_file()
            and (cls.raw_dir / "s000_noglasses" / "natural" / "left").is_dir()
        )

    def test_extracted_validation_split_loading(self):
        """Validates that extracted dataset loads official validation split correctly."""
        if not self.has_extracted:
            self.skipTest("Extracted RT-BENE data not available.")

        # Load validation fold 3 (subjects: s000, s011, s015, s016)
        ds = RTBENEDataset(self.raw_dir, split="validation", include_uncertain=False, grayscale=False)
        self.assertEqual(sorted(ds.get_subject_list()), ["s000", "s011", "s015", "s016"])
        self.assertEqual(len(ds), 64082)

        # Inspect first sample (color)
        sample = ds[0]
        self.assertIsInstance(sample, RTBENESample)
        self.assertIn(sample.eye_state, (0, 1))
        self.assertIn(sample.eye_state_label, ("open", "closed"))
        self.assertEqual(sample.image.shape, (36, 60, 3))
        self.assertEqual(sample.image.dtype, np.uint8)

        # Inspect grayscale sample
        ds_gray = RTBENEDataset(self.raw_dir, split="validation", include_uncertain=False, grayscale=True)
        sample_gray = ds_gray[0]
        self.assertEqual(sample_gray.image.shape, (36, 60))

    def test_extracted_subject_disjointness_on_disk(self):
        """Validates that training and validation splits on disk have zero subject overlap."""
        if not self.has_extracted:
            self.skipTest("Extracted RT-BENE data not available.")

        train_ds = RTBENEDataset(self.raw_dir, split="training", include_uncertain=False)
        val_ds = RTBENEDataset(self.raw_dir, split="validation", include_uncertain=False)

        train_subs = set(train_ds.get_subject_list())
        val_subs = set(val_ds.get_subject_list())

        self.assertEqual(len(train_subs), 12)
        self.assertEqual(len(val_subs), 4)
        self.assertTrue(train_subs.isdisjoint(val_subs))


if __name__ == "__main__":
    unittest.main(verbosity=2)

