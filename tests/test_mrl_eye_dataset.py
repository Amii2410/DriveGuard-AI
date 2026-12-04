"""Unit tests for MRL Eye Dataset Integration, Filename Parsing, Validation, and Split Integrity.

All tests utilize small synthetic in-memory/temp image fixtures to guarantee
100% deterministic, offline execution with zero physical dataset dependencies.
"""

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from src.data.dataset import MRLEyeDataset, MRLEyeSample, FrameSample
from src.data.validator import DatasetValidator, ValidationSeverity, parse_mrl_filename


class TestMRLFilenameParsing(unittest.TestCase):
    """Verifies parsing of the 8-component MRL Eye dataset filename structure."""

    def test_valid_filename_parsing(self):
        """Standard MRL filename decomposes accurately into typed domain attributes."""
        filename = "s0001_00001_0_0_0_0_0_01.png"
        parsed = parse_mrl_filename(filename)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["subject_id"], "s0001")
        self.assertEqual(parsed["image_id"], "00001")
        self.assertEqual(parsed["gender"], 0)
        self.assertEqual(parsed["glasses"], 0)
        self.assertEqual(parsed["eye_state"], 0)
        self.assertEqual(parsed["eye_state_label"], "closed")
        self.assertEqual(parsed["reflections"], 0)
        self.assertEqual(parsed["lighting"], 0)
        self.assertEqual(parsed["sensor_id"], "01")
        self.assertFalse(parsed["is_ambiguous"])

    def test_label_mapping_closed_and_open(self):
        """Eye state 0 maps to 'closed', and eye state 1 maps to 'open'."""
        closed_file = "s0014_00100_1_1_0_1_1_02.png"
        open_file = "s0014_00101_1_1_1_1_1_02.png"

        closed_res = parse_mrl_filename(closed_file)
        open_res = parse_mrl_filename(open_file)

        self.assertEqual(closed_res["eye_state"], 0)
        self.assertEqual(closed_res["eye_state_label"], "closed")

        self.assertEqual(open_res["eye_state"], 1)
        self.assertEqual(open_res["eye_state_label"], "open")

    def test_malformed_token_count(self):
        """Filenames with fewer or more than 8 underscore-delimited components are rejected."""
        self.assertIsNone(parse_mrl_filename("s0001_00001_0_0_0.png"))
        self.assertIsNone(parse_mrl_filename("s0001_00001_0_0_0_0_0_01_extra.png"))
        self.assertIsNone(parse_mrl_filename("invalid_name.png"))

    def test_invalid_extension(self):
        """Non-PNG extensions are rejected."""
        self.assertIsNone(parse_mrl_filename("s0001_00001_0_0_0_0_0_01.jpg"))
        self.assertIsNone(parse_mrl_filename("s0001_00001_0_0_0_0_0_01.txt"))

    def test_non_integer_attributes(self):
        """Non-numeric values in numeric token positions are rejected."""
        self.assertIsNone(parse_mrl_filename("s0001_00001_x_0_0_0_0_01.png"))
        self.assertIsNone(parse_mrl_filename("s0001_00001_0_y_0_0_0_01.png"))

    def test_domain_constraint_violations(self):
        """Attribute values outside valid MRL specifications return None."""
        # eye_state out of range (must be 0 or 1)
        self.assertIsNone(parse_mrl_filename("s0001_00001_0_0_2_0_0_01.png"))
        # gender out of range (must be 0 or 1)
        self.assertIsNone(parse_mrl_filename("s0001_00001_2_0_0_0_0_01.png"))
        # glasses out of range (must be 0 or 1)
        self.assertIsNone(parse_mrl_filename("s0001_00001_0_2_0_0_0_01.png"))
        # reflections out of range (must be 0, 1, or 2)
        self.assertIsNone(parse_mrl_filename("s0001_00001_0_0_0_3_0_01.png"))
        # lighting out of range (must be 0 or 1)
        self.assertIsNone(parse_mrl_filename("s0001_00001_0_0_0_0_2_01.png"))
        # sensor_id unknown (must be '01', '02', or '03')
        self.assertIsNone(parse_mrl_filename("s0001_00001_0_0_0_0_0_04.png"))

    def test_ambiguity_flagging(self):
        """Large specular reflections under poor lighting flag sample as ambiguous."""
        ambiguous_file = "s0005_00010_0_1_1_2_0_03.png"
        parsed = parse_mrl_filename(ambiguous_file)
        self.assertIsNotNone(parsed)
        self.assertTrue(parsed["is_ambiguous"])

    def test_empty_and_whitespace_filename(self):
        """Empty or whitespace-only filenames return None."""
        self.assertIsNone(parse_mrl_filename(""))
        self.assertIsNone(parse_mrl_filename("   "))
        self.assertIsNone(parse_mrl_filename(".png"))

    def test_sensor_id_validation(self):
        """Valid sensor IDs ('01', '02', '03') pass, all others are rejected."""
        valid_sensors = ["01", "02", "03"]
        for s_id in valid_sensors:
            fname = f"s0001_00001_0_0_0_0_0_{s_id}.png"
            parsed = parse_mrl_filename(fname)
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed["sensor_id"], s_id)

        invalid_sensors = ["00", "04", "1", "02a", "sensor1"]
        for s_id in invalid_sensors:
            fname = f"s0001_00001_0_0_0_0_0_{s_id}.png"
            self.assertIsNone(parse_mrl_filename(fname))


class TestMRLSampleValidation(unittest.TestCase):
    """Verifies single-image validation and decoding checks via DatasetValidator."""

    def setUp(self):
        self.validator = DatasetValidator("configs/dataset_schema.yaml")
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_validate_mrl_sample_valid_image(self):
        """Valid MRL image passes validation with no errors."""
        img_path = self.temp_path / "s0001_00001_0_0_1_0_1_01.png"
        dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
        cv2.imwrite(str(img_path), dummy_img)

        report = self.validator.validate_mrl_sample(img_path, check_decode=True)
        self.assertTrue(report.is_valid)
        self.assertEqual(len(report.errors), 0)
        self.assertEqual(report.annotation_summary["eye_state_label"], "open")

    def test_validate_mrl_sample_nonexistent_file(self):
        """Nonexistent file reports fatal error."""
        missing_path = self.temp_path / "nonexistent.png"
        report = self.validator.validate_mrl_sample(missing_path)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("not found" in issue.message.lower() for issue in report.errors))

    def test_validate_mrl_sample_malformed_filename(self):
        """Malformed filename reports fatal error."""
        bad_path = self.temp_path / "bad_name.png"
        bad_path.touch()
        report = self.validator.validate_mrl_sample(bad_path)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("Malformed MRL Eye filename" in issue.message for issue in report.errors))

    def test_validate_mrl_sample_corrupt_image(self):
        """Corrupt non-image PNG reports fatal decode error."""
        corrupt_path = self.temp_path / "s0001_00001_0_0_1_0_1_01.png"
        with open(corrupt_path, "wb") as f:
            f.write(b"not_a_real_png_content")

        report = self.validator.validate_mrl_sample(corrupt_path, check_decode=True)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("Failed to decode" in issue.message for issue in report.errors))

    def test_validate_mrl_sample_undersized_image(self):
        """Image dimensions below schema minimum (24x24) report fatal error."""
        undersized_path = self.temp_path / "s0001_00001_0_0_1_0_1_01.png"
        tiny_img = np.zeros((16, 16, 3), dtype=np.uint8)
        cv2.imwrite(str(undersized_path), tiny_img)

        report = self.validator.validate_mrl_sample(undersized_path, check_decode=True)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("below minimum" in issue.message for issue in report.errors))

    def test_validate_mrl_sample_ambiguous_warning(self):
        """Specular reflection level 2 under poor lighting generates a warning issue."""
        ambiguous_path = self.temp_path / "s0001_00001_0_0_1_2_0_01.png"
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        cv2.imwrite(str(ambiguous_path), img)

        report = self.validator.validate_mrl_sample(ambiguous_path, check_decode=True)
        self.assertTrue(report.is_valid)
        self.assertEqual(len(report.warnings), 1)
        self.assertEqual(report.warnings[0].field, "ambiguous_sample")

    def test_validate_mrl_sample_without_decode(self):
        """Metadata-only validation bypasses cv2 image reading."""
        sample_path = self.temp_path / "s0001_00001_0_0_1_0_1_01.png"
        sample_path.touch()

        report = self.validator.validate_mrl_sample(sample_path, check_decode=False)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.annotation_summary["subject_id"], "s0001")

    def test_validate_mrl_sample_zero_byte_file(self):
        """A 0-byte file fails decoding during validation."""
        empty_path = self.temp_path / "s0001_00001_0_0_1_0_1_01.png"
        empty_path.touch()

        report = self.validator.validate_mrl_sample(empty_path, check_decode=True)
        self.assertFalse(report.is_valid)
        self.assertTrue(any("Failed to decode" in issue.message for issue in report.errors))


class TestMRLDatasetAuditAndSplits(unittest.TestCase):
    """Verifies directory auditing and subject-independent train/val/test splits."""

    def setUp(self):
        self.validator = DatasetValidator("configs/dataset_schema.yaml")
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

        # Create 6 synthetic images across 3 subjects:
        # s0001: 2 images (1 closed, 1 open)
        # s0027: 2 images (2 closed)
        # s0035: 2 images (1 open, 1 open with large reflection)
        self.files_to_create = [
            ("s0001_00001_0_0_0_0_1_01.png", np.zeros((32, 32), dtype=np.uint8)),
            ("s0001_00002_0_0_1_0_1_01.png", np.zeros((32, 32), dtype=np.uint8)),
            ("s0027_00001_1_1_0_1_1_02.png", np.zeros((32, 32), dtype=np.uint8)),
            ("s0027_00002_1_1_0_1_1_02.png", np.zeros((32, 32), dtype=np.uint8)),
            ("s0035_00001_0_0_1_0_1_03.png", np.zeros((32, 32), dtype=np.uint8)),
            ("s0035_00002_0_0_1_2_0_03.png", np.zeros((32, 32), dtype=np.uint8)),  # ambiguous
        ]
        for name, img in self.files_to_create:
            cv2.imwrite(str(self.temp_path / name), img)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_validate_mrl_dataset_directory(self):
        """Audits directory containing MRL images accurately."""
        # Add 1 malformed file
        (self.temp_path / "corrupted_name.png").touch()

        audit = self.validator.validate_mrl_dataset(self.temp_path, check_decode=True)
        self.assertTrue(audit["exists"])
        self.assertEqual(audit["total_files"], 7)
        self.assertEqual(audit["valid_samples"], 6)
        self.assertEqual(audit["invalid_samples"], 1)
        self.assertEqual(audit["subject_count"], 3)
        self.assertEqual(audit["class_distribution"]["closed"], 3)
        self.assertEqual(audit["class_distribution"]["open"], 3)
        self.assertEqual(audit["ambiguous_count"], 1)

    def test_default_splits_are_strictly_disjoint(self):
        """Default train, val, and test splits have ZERO subject overlap (no data leakage)."""
        train_s = set(MRLEyeDataset.DEFAULT_TRAIN_SUBJECTS)
        val_s = set(MRLEyeDataset.DEFAULT_VAL_SUBJECTS)
        test_s = set(MRLEyeDataset.DEFAULT_TEST_SUBJECTS)

        self.assertTrue(train_s.isdisjoint(val_s))
        self.assertTrue(train_s.isdisjoint(test_s))
        self.assertTrue(val_s.isdisjoint(test_s))

        # Total expected subjects = 37
        all_subjects = train_s | val_s | test_s
        self.assertEqual(len(all_subjects), 37)

    def test_subject_split_filtering(self):
        """MRLEyeDataset split filtering partitions samples strictly by subject."""
        # Train split (includes s0001, excludes s0027, s0035)
        train_ds = MRLEyeDataset(self.temp_path, split="train")
        self.assertEqual(len(train_ds), 2)
        self.assertEqual(train_ds.get_subject_list(), ["s0001"])

        # Val split (includes s0027, excludes s0001, s0035)
        val_ds = MRLEyeDataset(self.temp_path, split="val")
        self.assertEqual(len(val_ds), 2)
        self.assertEqual(val_ds.get_subject_list(), ["s0027"])

        # Test split (includes s0035, excludes s0001, s0027)
        test_ds = MRLEyeDataset(self.temp_path, split="test")
        self.assertEqual(len(test_ds), 2)
        self.assertEqual(test_ds.get_subject_list(), ["s0035"])

    def test_custom_splits_leakage_detection(self):
        """Overlapping subjects between custom train and val splits raise ValueError."""
        bad_splits = {
            "train": ["s0001", "s0002"],
            "val": ["s0002", "s0003"],  # s0002 overlaps!
            "test": ["s0004"],
        }
        with self.assertRaises(ValueError) as ctx:
            MRLEyeDataset(self.temp_path, split="train", custom_splits=bad_splits)
        self.assertIn("Data leakage detected", str(ctx.exception))

    def test_filter_large_reflections(self):
        """filter_large_reflections=True excludes samples with reflections==2."""
        ds_unfiltered = MRLEyeDataset(self.temp_path, filter_large_reflections=False)
        self.assertEqual(len(ds_unfiltered), 6)

        ds_filtered = MRLEyeDataset(self.temp_path, filter_large_reflections=True)
        self.assertEqual(len(ds_filtered), 5)
        self.assertTrue(all(s.reflections != 2 for s in ds_filtered.samples))

    def test_loader_len_and_getitem(self):
        """MRLEyeDataset indexing loads sample and dynamically decodes pixel array."""
        ds = MRLEyeDataset(self.temp_path)
        self.assertEqual(len(ds), 6)

        sample = ds[0]
        self.assertIsInstance(sample, MRLEyeSample)
        self.assertIsNotNone(sample.image)
        self.assertEqual(sample.image.shape, (32, 32))  # Grayscale default

    def test_loader_stream_samples(self):
        """stream_samples yields MRLEyeSample instances sequentially."""
        ds = MRLEyeDataset(self.temp_path)
        samples = list(ds.stream_samples())
        self.assertEqual(len(samples), 6)

    def test_loader_stream_frames_compatibility(self):
        """stream_frames yields FrameSample instances with ground-truth for pipeline integration."""
        ds = MRLEyeDataset(self.temp_path)
        frames = list(ds.stream_frames())
        self.assertEqual(len(frames), 6)

        first_frame = frames[0]
        self.assertIsInstance(first_frame, FrameSample)
        self.assertEqual(first_frame.frame.shape, (32, 32, 3))  # Converted to BGR for pipeline
        self.assertIn("eye_state", first_frame.ground_truth)
        self.assertIn("is_closed", first_frame.ground_truth)
        self.assertIn("is_open", first_frame.ground_truth)

    def test_get_label_distribution(self):
        """get_label_distribution returns accurate class counts."""
        ds = MRLEyeDataset(self.temp_path)
        dist = ds.get_label_distribution()
        self.assertEqual(dist["closed"], 3)
        self.assertEqual(dist["open"], 3)

    def test_validate_mrl_dataset_nonexistent_directory(self):
        """Auditing a nonexistent directory returns exists=False without error."""
        nonexistent = self.temp_path / "not_there"
        audit = self.validator.validate_mrl_dataset(nonexistent)
        self.assertFalse(audit["exists"])
        self.assertEqual(audit["total_files"], 0)

    def test_validate_mrl_dataset_with_undersized_image(self):
        """Dataset audit flags undersized images as invalid when check_decode=True."""
        undersized_path = self.temp_path / "s0001_00099_0_0_1_0_1_01.png"
        cv2.imwrite(str(undersized_path), np.zeros((16, 16), dtype=np.uint8))

        audit = self.validator.validate_mrl_dataset(self.temp_path, check_decode=True)
        self.assertIn("s0001_00099_0_0_1_0_1_01.png", audit["invalid_files"])

    def test_mrl_dataset_nonexistent_path_raises_filenotfound(self):
        """MRLEyeDataset raises FileNotFoundError if directory does not exist."""
        with self.assertRaises(FileNotFoundError):
            MRLEyeDataset(self.temp_path / "does_not_exist")

    def test_mrl_dataset_file_path_raises_notadirectory(self):
        """MRLEyeDataset raises NotADirectoryError if path points to a file."""
        file_path = self.temp_path / "a_file.txt"
        file_path.touch()
        with self.assertRaises(NotADirectoryError):
            MRLEyeDataset(file_path)

    def test_mrl_dataset_invalid_split_raises_valueerror(self):
        """MRLEyeDataset raises ValueError for unsupported split identifiers."""
        with self.assertRaises(ValueError) as ctx:
            MRLEyeDataset(self.temp_path, split="unsupported_split")
        self.assertIn("Unknown split", str(ctx.exception))

    def test_leakage_detection_train_test_and_val_test(self):
        """Overlapping subjects between train/test or val/test trigger leakage exceptions."""
        bad_train_test = {
            "train": ["s0001", "s0002"],
            "val": ["s0003"],
            "test": ["s0002", "s0004"],
        }
        with self.assertRaises(ValueError) as ctx1:
            MRLEyeDataset(self.temp_path, split="train", custom_splits=bad_train_test)
        self.assertIn("train and test splits share subjects", str(ctx1.exception))

        bad_val_test = {
            "train": ["s0001"],
            "val": ["s0002", "s0003"],
            "test": ["s0003", "s0004"],
        }
        with self.assertRaises(ValueError) as ctx2:
            MRLEyeDataset(self.temp_path, split="train", custom_splits=bad_val_test)
        self.assertIn("val and test splits share subjects", str(ctx2.exception))

    def test_loader_grayscale_vs_color(self):
        """grayscale=False loads 3-channel color image."""
        ds_color = MRLEyeDataset(self.temp_path, grayscale=False)
        sample = ds_color[0]
        self.assertIsNotNone(sample.image)
        self.assertEqual(len(sample.image.shape), 3)
        self.assertEqual(sample.image.shape[2], 3)

    def test_loader_in_memory_caching(self):
        """load_images_into_memory=True pre-decodes images at initialization."""
        ds_cached = MRLEyeDataset(self.temp_path, load_images_into_memory=True)
        # sample.image is already populated in raw samples list
        self.assertIsNotNone(ds_cached.samples[0].image)
        self.assertEqual(ds_cached.samples[0].image.shape, (32, 32))

    def test_loader_context_manager(self):
        """BaseDatasetLoader context manager enters and exits cleanly."""
        with MRLEyeDataset(self.temp_path) as ds:
            self.assertEqual(len(ds), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
