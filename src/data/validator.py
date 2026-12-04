"""Dataset and Video Ingestion Validation Pipeline for DriveGuard AI.

Provides structured, configurable validation for:
- Video file existence, extensions, and metadata extraction (FPS, resolution, duration).
- Fast metadata inspection vs. full video decode integrity (streaming with zero RAM overhead).
- Annotation structure, monotonic timestamp validation, and taxonomy label mapping.
- Configurable rules per dataset type (e.g. YawDD, NTHU-DDD, or generic in-cabin videos).
"""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import csv
import json

import cv2
import yaml


class ValidationSeverity(str, Enum):
    """Severity levels for dataset validation issues."""
    ERROR = "ERROR"        # Fatal issue preventing reliable training/inference
    WARNING = "WARNING"    # Non-fatal discrepancy (e.g. low FPS, unexpected codec)
    INFO = "INFO"          # Informational metadata finding


@dataclass
class ValidationIssue:
    """Represents a discrete validation issue found during inspection."""
    severity: ValidationSeverity
    field: str
    message: str
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VideoMetadata:
    """Extracted physical and temporal properties of a video clip."""
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    fourcc: str
    is_readable: bool


@dataclass
class ValidationReport:
    """Comprehensive validation report for a video clip or dataset pair."""
    is_valid: bool
    issues: List[ValidationIssue] = field(default_factory=list)
    video_metadata: Optional[VideoMetadata] = None
    annotation_summary: Optional[Dict[str, Any]] = None

    @property
    def has_errors(self) -> bool:
        return any(issue.severity == ValidationSeverity.ERROR for issue in self.issues)

    @property
    def errors(self) -> List[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == ValidationSeverity.ERROR]

    @property
    def warnings(self) -> List[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == ValidationSeverity.WARNING]

    @property
    def infos(self) -> List[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == ValidationSeverity.INFO]

    def add_issue(self, severity: ValidationSeverity, field: str, message: str, **context: Any) -> None:
        self.issues.append(ValidationIssue(severity=severity, field=field, message=message, context=context))
        if severity == ValidationSeverity.ERROR:
            self.is_valid = False


class DatasetValidator:
    """Validates raw and processed dataset files against schema specifications."""

    DEFAULT_ALLOWED_VIDEO_EXTS: Set[str] = {".avi", ".mp4", ".mov", ".mkv"}
    DEFAULT_ALLOWED_ANNOTATION_EXTS: Set[str] = {".csv", ".txt", ".json"}

    def __init__(self, config_or_path: Optional[Union[Dict[str, Any], str, Path]] = None):
        """Initializes validator with optional custom YAML configuration.

        Args:
            config_or_path: Configuration dictionary or path to a YAML schema file.
        """
        if config_or_path is None:
            schema_file = Path("configs/dataset_schema.yaml")
            if schema_file.exists():
                with open(schema_file, "r", encoding="utf-8") as f:
                    self.config = yaml.safe_load(f) or {}
            else:
                self.config = {}
        elif isinstance(config_or_path, (str, Path)):
            with open(config_or_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f) or {}
        else:
            self.config = config_or_path

        self.rules = self.config.get("validation_rules", {})
        self.formats = self.config.get("formats", {})

    def _get_rules_for_dataset(self, dataset_type: str) -> Dict[str, Any]:
        """Merges default validation rules with dataset-specific rule overrides."""
        defaults = self.rules.get("default", {})
        overrides = self.rules.get(dataset_type, {})
        merged = dict(defaults)
        merged.update(overrides)
        return merged

    def validate_video(
        self,
        video_path: Union[str, Path],
        check_full_decode: bool = False,
        dataset_type: str = "default",
    ) -> ValidationReport:
        """Inspects video metadata, tests initial decode, and optionally verifies full stream integrity.

        Args:
            video_path: Path to target video file.
            check_full_decode: If True, steps through all frames with cap.grab() without loading frames into RAM.
            dataset_type: Key in validation_rules schema to apply tailored constraints.

        Returns:
            ValidationReport: Structured findings, metadata, and status.
        """
        path = Path(video_path)
        report = ValidationReport(is_valid=True)
        rules = self._get_rules_for_dataset(dataset_type)

        # 1. Existence and extension check
        if not path.is_file():
            report.add_issue(
                severity=ValidationSeverity.ERROR,
                field="existence",
                message=f"Video file does not exist: {path}",
            )
            return report

        allowed_exts = set(rules.get("allowed_video_extensions") or self.formats.get("video") or self.DEFAULT_ALLOWED_VIDEO_EXTS)
        if path.suffix.lower() not in allowed_exts:
            report.add_issue(
                severity=ValidationSeverity.ERROR,
                field="format",
                message=f"Unsupported video extension '{path.suffix}'. Allowed: {sorted(list(allowed_exts))}",
            )
            return report

        # 2. Open with OpenCV VideoCapture
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            report.add_issue(
                severity=ValidationSeverity.ERROR,
                field="codec",
                message="OpenCV failed to open video file. File may be corrupted or missing decoder.",
            )
            return report

        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
            fourcc = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip()

            # Calculate duration safely
            duration = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0

            # 3. Read initial frame to confirm decodability
            ret, frame = cap.read()
            is_readable = bool(ret and frame is not None and frame.size > 0)

            metadata = VideoMetadata(
                path=path,
                width=width,
                height=height,
                fps=fps,
                frame_count=frame_count,
                duration_seconds=duration,
                fourcc=fourcc,
                is_readable=is_readable,
            )
            report.video_metadata = metadata

            if not is_readable:
                report.add_issue(
                    severity=ValidationSeverity.ERROR,
                    field="decode",
                    message="Video opened but failed to decode initial frame.",
                )
                return report

            # 4. Configurable Rule Checks
            min_fps = rules.get("min_fps")
            if min_fps is not None and fps < min_fps:
                report.add_issue(
                    severity=ValidationSeverity.WARNING,
                    field="fps",
                    message=f"Video FPS ({fps:.2f}) is below target threshold ({min_fps:.2f}). Temporal aliasing may occur.",
                    fps=fps,
                    min_fps=min_fps,
                )

            min_w = rules.get("min_width", 320)
            min_h = rules.get("min_height", 240)
            if width < min_w or height < min_h:
                report.add_issue(
                    severity=ValidationSeverity.WARNING,
                    field="resolution",
                    message=f"Video resolution ({width}x{height}) is lower than recommended ({min_w}x{min_h}).",
                    width=width,
                    height=height,
                )

            max_dur = rules.get("max_duration_seconds")
            if max_dur is not None and duration > max_dur:
                report.add_issue(
                    severity=ValidationSeverity.WARNING,
                    field="duration",
                    message=f"Video duration ({duration:.1f}s) exceeds maximum configured limit ({max_dur}s).",
                    duration=duration,
                )

            # 5. Optional Full Decode Integrity Check (Streaming via cap.grab() without RAM accumulation)
            if check_full_decode:
                actual_decoded = 1  # 1 frame was already read above
                while True:
                    grabbed = cap.grab()
                    if not grabbed:
                        break
                    actual_decoded += 1

                if frame_count > 0 and abs(actual_decoded - frame_count) > 1:
                    report.add_issue(
                        severity=ValidationSeverity.WARNING,
                        field="decode_integrity",
                        message=f"Header reported {frame_count} frames, but only {actual_decoded} frames were decodable.",
                        reported_frames=frame_count,
                        actual_frames=actual_decoded,
                    )
                else:
                    report.add_issue(
                        severity=ValidationSeverity.INFO,
                        field="decode_integrity",
                        message=f"Full stream verified: {actual_decoded} frames successfully decoded.",
                        actual_frames=actual_decoded,
                    )

        finally:
            cap.release()

        return report

    def validate_annotations(
        self,
        annotation_path: Union[str, Path],
        video_metadata: Optional[VideoMetadata] = None,
        dataset_type: str = "default",
    ) -> ValidationReport:
        """Validates annotation files for structure, valid taxonomy labels, and timestamp consistency.

        Args:
            annotation_path: Path to annotation file (.csv, .txt, or .json).
            video_metadata: Optional video metadata to verify timestamp boundaries and frame counts.
            dataset_type: Key in validation_rules schema to apply label mapping validation.

        Returns:
            ValidationReport: Issues, row counts, and label distributions.
        """
        path = Path(annotation_path)
        report = ValidationReport(is_valid=True)
        rules = self._get_rules_for_dataset(dataset_type)

        if not path.is_file():
            report.add_issue(
                severity=ValidationSeverity.ERROR,
                field="existence",
                message=f"Annotation file does not exist: {path}",
            )
            return report

        allowed_exts = set(rules.get("allowed_annotation_extensions") or self.formats.get("annotation") or self.DEFAULT_ALLOWED_ANNOTATION_EXTS)
        if path.suffix.lower() not in allowed_exts:
            report.add_issue(
                severity=ValidationSeverity.ERROR,
                field="format",
                message=f"Unsupported annotation extension '{path.suffix}'. Allowed: {sorted(list(allowed_exts))}",
            )
            return report

        label_mapping = rules.get("label_mapping", {})
        total_rows = 0
        last_timestamp = -1.0
        label_counts: Dict[str, int] = {}

        try:
            if path.suffix.lower() == ".csv":
                with open(path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    if not reader.fieldnames:
                        report.add_issue(
                            severity=ValidationSeverity.ERROR,
                            field="schema",
                            message="CSV annotation file is empty or missing header row.",
                        )
                        return report

                    # Detect timestamp / frame columns
                    field_lower = {k.lower(): k for k in reader.fieldnames}
                    time_col = field_lower.get("timestamp") or field_lower.get("time")
                    frame_col = field_lower.get("frame") or field_lower.get("frame_idx")
                    label_col = field_lower.get("label") or field_lower.get("class")

                    if not label_col:
                        report.add_issue(
                            severity=ValidationSeverity.ERROR,
                            field="schema",
                            message=f"CSV missing recognized label column. Found: {reader.fieldnames}",
                        )
                        return report

                    for row_idx, row in enumerate(reader):
                        total_rows += 1
                        label = row[label_col].strip()
                        label_counts[label] = label_counts.get(label, 0) + 1

                        if label_mapping and label not in label_mapping:
                            report.add_issue(
                                severity=ValidationSeverity.WARNING,
                                field="label_taxonomy",
                                message=f"Row {row_idx}: Unknown label '{label}' not present in schema mapping.",
                                row=row_idx,
                                label=label,
                            )

                        if time_col and row.get(time_col):
                            try:
                                ts = float(row[time_col])
                                if ts < 0.0:
                                    report.add_issue(
                                        severity=ValidationSeverity.ERROR,
                                        field="timestamp",
                                        message=f"Row {row_idx}: Negative timestamp ({ts}s).",
                                        row=row_idx,
                                    )
                                if rules.get("strict_timestamp_check", True) and ts < last_timestamp:
                                    report.add_issue(
                                        severity=ValidationSeverity.ERROR,
                                        field="timestamp",
                                        message=f"Row {row_idx}: Non-monotonic timestamp ({ts:.3f}s < previous {last_timestamp:.3f}s).",
                                        row=row_idx,
                                    )
                                last_timestamp = ts

                                if video_metadata and video_metadata.duration_seconds > 0:
                                    tol = rules.get("timestamp_tolerance_seconds", 0.1)
                                    if ts > (video_metadata.duration_seconds + tol):
                                        report.add_issue(
                                            severity=ValidationSeverity.ERROR,
                                            field="timestamp_bounds",
                                            message=f"Row {row_idx}: Timestamp ({ts:.2f}s) exceeds video duration ({video_metadata.duration_seconds:.2f}s).",
                                            row=row_idx,
                                        )
                            except ValueError:
                                report.add_issue(
                                    severity=ValidationSeverity.ERROR,
                                    field="timestamp",
                                    message=f"Row {row_idx}: Malformed non-numeric timestamp value '{row[time_col]}'.",
                                    row=row_idx,
                                )

                        if frame_col and row.get(frame_col) and video_metadata and video_metadata.frame_count > 0:
                            try:
                                f_idx = int(row[frame_col])
                                if f_idx >= video_metadata.frame_count:
                                    report.add_issue(
                                        severity=ValidationSeverity.ERROR,
                                        field="frame_bounds",
                                        message=f"Row {row_idx}: Frame index {f_idx} exceeds video frame count {video_metadata.frame_count}.",
                                        row=row_idx,
                                    )
                            except ValueError:
                                pass

            elif path.suffix.lower() == ".json":
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, (dict, list)):
                    report.add_issue(
                        severity=ValidationSeverity.ERROR,
                        field="json_format",
                        message="JSON annotation must be an object or list of objects.",
                    )
                total_rows = len(data) if isinstance(data, list) else len(data.keys())

            elif path.suffix.lower() == ".txt":
                # Space or tab delimited format (e.g. YawDD format: start_frame end_frame label)
                with open(path, "r", encoding="utf-8") as f:
                    lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]
                total_rows = len(lines)
                for line_idx, line in enumerate(lines):
                    parts = line.split()
                    if len(parts) >= 3:
                        try:
                            start_f = int(parts[0])
                            end_f = int(parts[1])
                            lbl = parts[2]
                            label_counts[lbl] = label_counts.get(lbl, 0) + 1
                            if start_f > end_f:
                                report.add_issue(
                                    severity=ValidationSeverity.ERROR,
                                    field="frame_interval",
                                    message=f"Line {line_idx}: Invalid interval: start frame ({start_f}) > end frame ({end_f}).",
                                    line=line_idx,
                                )
                            if video_metadata and video_metadata.frame_count > 0 and end_f > video_metadata.frame_count:
                                report.add_issue(
                                    severity=ValidationSeverity.ERROR,
                                    field="frame_bounds",
                                    message=f"Line {line_idx}: Interval end ({end_f}) exceeds video frame count ({video_metadata.frame_count}).",
                                    line=line_idx,
                                )
                        except ValueError:
                            pass

        except Exception as exc:
            report.add_issue(
                severity=ValidationSeverity.ERROR,
                field="parse_error",
                message=f"Failed to parse annotation file: {exc}",
            )
            return report

        report.annotation_summary = {
            "total_annotations": total_rows,
            "label_distribution": label_counts,
        }

        return report

    def validate_dataset_pair(
        self,
        video_path: Union[str, Path],
        annotation_path: Optional[Union[str, Path]] = None,
        check_full_decode: bool = False,
        dataset_type: str = "default",
    ) -> ValidationReport:
        """Validates a video file and its corresponding annotation jointly."""
        video_report = self.validate_video(
            video_path=video_path,
            check_full_decode=check_full_decode,
            dataset_type=dataset_type,
        )

        if annotation_path is not None:
            annot_report = self.validate_annotations(
                annotation_path=annotation_path,
                video_metadata=video_report.video_metadata,
                dataset_type=dataset_type,
            )
            # Combine reports
            video_report.issues.extend(annot_report.issues)
            video_report.annotation_summary = annot_report.annotation_summary
            if annot_report.has_errors:
                video_report.is_valid = False

        return video_report

    def parse_mrl_filename(self, filename_or_path: Union[str, Path]) -> Optional[Dict[str, Any]]:
        """Instance method wrapper for MRL filename parsing."""
        return parse_mrl_filename(filename_or_path)

    def validate_mrl_sample(
        self,
        image_path: Union[str, Path],
        check_decode: bool = True,
    ) -> ValidationReport:
        """Validates a single MRL Eye dataset image sample against naming and image specifications.

        Args:
            image_path: Path to candidate MRL Eye image file.
            check_decode: If True, decodes the image via OpenCV to ensure data integrity and dimensions.

        Returns:
            ValidationReport detailing validity, parsed attributes, or format violations.
        """
        report = ValidationReport(is_valid=True)
        path = Path(image_path)

        if not path.exists():
            report.add_issue(
                severity=ValidationSeverity.ERROR,
                field="file_existence",
                message=f"File not found: {path}",
            )
            return report

        parsed = parse_mrl_filename(path)
        if parsed is None:
            report.add_issue(
                severity=ValidationSeverity.ERROR,
                field="filename_format",
                message=(
                    f"Malformed MRL Eye filename: '{path.name}'. Expected 8 underscore-separated tokens: "
                    "{subject_id}_{image_id}_{gender}_{glasses}_{eye_state}_{reflections}_{lighting}_{sensor_id}.png"
                ),
            )
            return report

        report.annotation_summary = parsed

        if check_decode:
            img = cv2.imread(str(path))
            if img is None:
                report.add_issue(
                    severity=ValidationSeverity.ERROR,
                    field="image_decode",
                    message=f"Failed to decode image file: {path.name}",
                )
                return report

            rules = self._get_rules_for_dataset("mrl_eye")
            min_w = rules.get("min_width", 24)
            min_h = rules.get("min_height", 24)
            h, w = img.shape[:2]
            if w < min_w or h < min_h:
                report.add_issue(
                    severity=ValidationSeverity.ERROR,
                    field="image_dimensions",
                    message=f"Image dimensions {w}x{h} are below minimum {min_w}x{min_h}.",
                )

        if parsed["is_ambiguous"]:
            report.add_issue(
                severity=ValidationSeverity.WARNING,
                field="ambiguous_sample",
                message=(
                    f"Sample {path.name} has large specular reflections ({parsed['reflections']}) "
                    f"and poor lighting ({parsed['lighting']}). Eyelid/pupil boundary may be ambiguous."
                ),
            )

        return report

    def validate_mrl_dataset(
        self,
        dataset_dir: Union[str, Path],
        check_decode: bool = False,
        max_samples: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Audits an entire MRL Eye dataset directory for integrity, label distribution, and subjects.

        Args:
            dataset_dir: Directory containing MRL Eye PNG image files.
            check_decode: If True, reads and verifies pixel decoding for each image.
            max_samples: Optional limit on the number of samples to inspect.

        Returns:
            Structured summary dictionary of audit metrics.
        """
        dir_path = Path(dataset_dir)
        summary: Dict[str, Any] = {
            "dataset_dir": str(dir_path),
            "exists": dir_path.is_dir(),
            "total_files": 0,
            "valid_samples": 0,
            "invalid_samples": 0,
            "subject_count": 0,
            "unique_subjects": [],
            "class_distribution": {"closed": 0, "open": 0},
            "glasses_distribution": {"no_glasses": 0, "glasses": 0},
            "reflections_distribution": {"none": 0, "small": 0, "large": 0},
            "lighting_distribution": {"bad": 0, "good": 0},
            "sensor_distribution": {"01": 0, "02": 0, "03": 0},
            "ambiguous_count": 0,
            "invalid_files": [],
        }

        if not dir_path.is_dir():
            return summary

        png_files = sorted(list(dir_path.glob("**/*.png")))
        summary["total_files"] = len(png_files)

        subjects_set: Set[str] = set()
        count = 0

        for p in png_files:
            if max_samples is not None and count >= max_samples:
                break
            count += 1

            parsed = parse_mrl_filename(p)
            if parsed is None:
                summary["invalid_samples"] += 1
                if len(summary["invalid_files"]) < 50:
                    summary["invalid_files"].append(p.name)
                continue

            if check_decode:
                img = cv2.imread(str(p))
                if img is None:
                    summary["invalid_samples"] += 1
                    if len(summary["invalid_files"]) < 50:
                        summary["invalid_files"].append(p.name)
                    continue

                rules = self._get_rules_for_dataset("mrl_eye")
                min_w = rules.get("min_width", 24)
                min_h = rules.get("min_height", 24)
                h, w = img.shape[:2]
                if w < min_w or h < min_h:
                    summary["invalid_samples"] += 1
                    if len(summary["invalid_files"]) < 50:
                        summary["invalid_files"].append(p.name)
                    continue

            summary["valid_samples"] += 1
            subjects_set.add(parsed["subject_id"])
            summary["class_distribution"][parsed["eye_state_label"]] += 1
            summary["glasses_distribution"]["glasses" if parsed["glasses"] == 1 else "no_glasses"] += 1
            ref_keys = {0: "none", 1: "small", 2: "large"}
            summary["reflections_distribution"][ref_keys[parsed["reflections"]]] += 1
            summary["lighting_distribution"]["good" if parsed["lighting"] == 1 else "bad"] += 1
            sensor = parsed["sensor_id"]
            summary["sensor_distribution"][sensor] = summary["sensor_distribution"].get(sensor, 0) + 1
            if parsed["is_ambiguous"]:
                summary["ambiguous_count"] += 1

        summary["unique_subjects"] = sorted(list(subjects_set))
        summary["subject_count"] = len(summary["unique_subjects"])
        return summary

    def validate_rt_bene_sample(
        self,
        image_path: Union[str, Path],
        raw_label: Union[str, float, int],
        check_decode: bool = True,
    ) -> ValidationReport:
        """Validates a single RT-BENE eye image and its corresponding blink label."""
        report = ValidationReport(is_valid=True)
        path = Path(image_path)

        if not path.exists():
            report.add_issue(
                severity=ValidationSeverity.ERROR,
                field="file_existence",
                message=f"Image file does not exist: {path}",
            )
            return report

        if path.suffix.lower() != ".png":
            report.add_issue(
                severity=ValidationSeverity.ERROR,
                field="format",
                message=f"Unsupported RT-BENE extension '{path.suffix}'. Expected .png",
            )
            return report

        eye_state, label_text = parse_rt_bene_label(raw_label)
        if label_text == "invalid":
            report.add_issue(
                severity=ValidationSeverity.ERROR,
                field="label_mapping",
                message=f"Invalid RT-BENE label '{raw_label}'. Expected 0.0, 1.0, or 0.5",
            )
            return report

        if label_text == "uncertain":
            report.add_issue(
                severity=ValidationSeverity.WARNING,
                field="uncertain_sample",
                message=f"Sample {path.name} marked as uncertain (0.5 annotator disagreement).",
            )

        report.annotation_summary = {
            "image_path": path,
            "filename": path.name,
            "raw_label": float(raw_label) if str(raw_label).replace(".", "", 1).isdigit() else raw_label,
            "eye_state": eye_state,
            "eye_state_label": label_text,
            "is_uncertain": (label_text == "uncertain"),
        }

        if check_decode:
            img = cv2.imread(str(path))
            if img is None:
                report.add_issue(
                    severity=ValidationSeverity.ERROR,
                    field="image_decode",
                    message=f"OpenCV failed to decode RT-BENE image: {path.name}",
                )
                return report

            rules = self._get_rules_for_dataset("rt_bene")
            min_w = rules.get("min_width", 30)
            min_h = rules.get("min_height", 20)
            h, w = img.shape[:2]
            if w < min_w or h < min_h:
                report.add_issue(
                    severity=ValidationSeverity.ERROR,
                    field="image_dimensions",
                    message=f"Image dimensions ({w}x{h}) below RT-BENE minimum ({min_w}x{min_h}).",
                )

        return report

    def validate_rt_bene_dataset(
        self,
        dataset_dir: Union[str, Path],
        check_decode: bool = False,
        max_samples_per_subject: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Audits an RT-BENE dataset directory for subject metadata, label files, image pairings, and class distributions.

        Records every exclusion with its specific reason (e.g. uncertain label, missing image, corrupt file).
        """
        dir_path = Path(dataset_dir)
        summary: Dict[str, Any] = {
            "dataset_dir": str(dir_path),
            "exists": dir_path.is_dir(),
            "subjects_csv_found": False,
            "total_subjects": 0,
            "subject_ids": [],
            "total_annotations": 0,
            "total_images_checked": 0,
            "valid_binary_images": 0,
            "uncertain_images": 0,
            "class_distribution": {"open": 0, "closed": 0},
            "fold_distribution": {0: 0, 1: 0, 2: 0, 3: 0, -1: 0},
            "split_distribution": {"training": 0, "validation": 0, "discarded": 0},
            "exclusions": {
                "uncertain_labels": 0,
                "missing_left_images": 0,
                "missing_right_images": 0,
                "corrupt_images": 0,
                "undersized_images": 0,
                "invalid_labels": 0,
                "discarded_subject_samples": 0,
                "details": [],
            },
        }

        if not dir_path.is_dir():
            return summary

        subjects_csv = dir_path / "rt_bene_subjects.csv"
        if not subjects_csv.is_file():
            summary["exclusions"]["details"].append("rt_bene_subjects.csv not found in dataset directory.")
            return summary

        summary["subjects_csv_found"] = True
        subjects_meta = parse_rt_bene_subjects_csv(subjects_csv)
        summary["total_subjects"] = len(subjects_meta)
        summary["subject_ids"] = sorted(list(subjects_meta.keys()))

        rules = self._get_rules_for_dataset("rt_bene")
        min_w = rules.get("min_width", 30)
        min_h = rules.get("min_height", 20)

        for sub_id, meta in sorted(subjects_meta.items()):
            label_file = dir_path / meta["label_file"]
            fold = meta["fold"]
            split = meta["split"]
            is_discarded = (split == "discarded" or fold == -1)

            if not label_file.is_file():
                summary["exclusions"]["details"].append(f"Label file {meta['label_file']} missing for {sub_id}.")
                continue

            left_dir = dir_path / meta["left_eye_dir"]
            right_dir = dir_path / meta["right_eye_dir"]

            with open(label_file, "r", encoding="utf-8") as f:
                lines = [line.strip().split(",") for line in f if line.strip()]

            sample_count = 0
            for row in lines:
                if len(row) < 2:
                    summary["exclusions"]["invalid_labels"] += 1
                    continue

                if max_samples_per_subject is not None and sample_count >= max_samples_per_subject:
                    break
                sample_count += 1

                left_fname, raw_lbl = row[0].strip(), row[1].strip()
                right_fname = left_fname.replace("left_", "right_")

                summary["total_annotations"] += 1
                summary["total_images_checked"] += 2  # left and right eyes

                eye_state, label_text = parse_rt_bene_label(raw_lbl)

                if label_text == "invalid":
                    summary["exclusions"]["invalid_labels"] += 2
                    if len(summary["exclusions"]["details"]) < 50:
                        summary["exclusions"]["details"].append(f"{sub_id}: Invalid label '{raw_lbl}' for {left_fname}")
                    continue

                if label_text == "uncertain":
                    summary["uncertain_images"] += 2
                    summary["exclusions"]["uncertain_labels"] += 2
                    continue

                if is_discarded:
                    summary["exclusions"]["discarded_subject_samples"] += 2
                    continue

                # Check existence of left and right eye files
                left_path = left_dir / left_fname
                right_path = right_dir / right_fname

                if not left_path.is_file():
                    summary["exclusions"]["missing_left_images"] += 1
                if not right_path.is_file():
                    summary["exclusions"]["missing_right_images"] += 1

                if not left_path.is_file() or not right_path.is_file():
                    continue

                if check_decode:
                    for p in (left_path, right_path):
                        img = cv2.imread(str(p))
                        if img is None:
                            summary["exclusions"]["corrupt_images"] += 1
                            continue
                        h, w = img.shape[:2]
                        if w < min_w or h < min_h:
                            summary["exclusions"]["undersized_images"] += 1
                            continue
                        summary["valid_binary_images"] += 1
                        summary["class_distribution"][label_text] += 1
                        summary["fold_distribution"][fold] = summary["fold_distribution"].get(fold, 0) + 1
                        summary["split_distribution"][split] = summary["split_distribution"].get(split, 0) + 1
                else:
                    # Valid left and right images
                    summary["valid_binary_images"] += 2
                    summary["class_distribution"][label_text] += 2
                    summary["fold_distribution"][fold] = summary["fold_distribution"].get(fold, 0) + 2
                    summary["split_distribution"][split] = summary["split_distribution"].get(split, 0) + 2

        return summary



def parse_mrl_filename(filename_or_path: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Parses and validates the 8-component MRL Eye dataset filename structure.

    Filename format specification:
        {subject_id}_{image_id}_{gender}_{glasses}_{eye_state}_{reflections}_{lighting}_{sensor_id}.png

    Components:
        1. subject_id (str): Unique subject identifier, e.g. 's0001' to 's0037'
        2. image_id (str): Sequential capture image index
        3. gender (int): 0: male, 1: female
        4. glasses (int): 0: without glasses, 1: with glasses
        5. eye_state (int): 0: closed, 1: open
        6. reflections (int): 0: none, 1: small reflections, 2: large reflections
        7. lighting (int): 0: poor lighting, 1: good/normal lighting
        8. sensor_id (str): '01': RealSense (640x480), '02': IDS (1280x1024), '03': Aptina (752x480)

    Returns:
        Dictionary of parsed attributes and domain metadata, or None if the filename is malformed.
    """
    path = Path(filename_or_path)
    if path.suffix.lower() != ".png":
        return None

    stem = path.stem
    parts = stem.split("_")
    if len(parts) != 8:
        return None

    subject_id, image_id, gender_str, glasses_str, eye_state_str, reflections_str, lighting_str, sensor_id = parts

    if not subject_id or not image_id:
        return None

    try:
        gender = int(gender_str)
        glasses = int(glasses_str)
        eye_state = int(eye_state_str)
        reflections = int(reflections_str)
        lighting = int(lighting_str)
    except ValueError:
        return None

    # Strict domain validation against official MRL specifications
    if gender not in (0, 1):
        return None
    if glasses not in (0, 1):
        return None
    if eye_state not in (0, 1):
        return None
    if reflections not in (0, 1, 2):
        return None
    if lighting not in (0, 1):
        return None
    if sensor_id not in ("01", "02", "03"):
        return None

    eye_state_label = "closed" if eye_state == 0 else "open"

    return {
        "filename": path.name,
        "path": path,
        "subject_id": subject_id,
        "image_id": image_id,
        "gender": gender,
        "glasses": glasses,
        "eye_state": eye_state,
        "eye_state_label": eye_state_label,
        "reflections": reflections,
        "lighting": lighting,
        "sensor_id": sensor_id,
        "is_ambiguous": (reflections == 2 and lighting == 0),
    }


def parse_rt_bene_label(val: Union[str, float, int]) -> Tuple[Optional[int], str]:
    """Parses and maps RT-BENE annotation label to DriveGuard AI taxonomy.

    Official RT-BENE mapping:
        0.0 -> Open eye (DriveGuard taxonomy: eye_state=1, label="open")
        1.0 -> Closed eye / blink (DriveGuard taxonomy: eye_state=0, label="closed")
        0.5 -> Uncertain / annotator disagreement (eye_state=None, label="uncertain")

    Returns:
        Tuple of (eye_state_int_or_None, label_string).
        If invalid, returns (None, "invalid").
    """
    try:
        fval = float(val)
    except (ValueError, TypeError):
        return None, "invalid"

    if abs(fval - 0.0) < 1e-4:
        return 1, "open"
    elif abs(fval - 1.0) < 1e-4:
        return 0, "closed"
    elif abs(fval - 0.5) < 1e-4:
        return None, "uncertain"
    else:
        return None, "invalid"


def parse_rt_bene_subjects_csv(csv_path: Union[str, Path]) -> Dict[str, Dict[str, Any]]:
    """Parses the official RT-BENE subject and fold assignments from rt_bene_subjects.csv.

    Format per row:
        subject_index, label_file, left_eye_dir, right_eye_dir, split, fold

    Returns:
        Mapping of subject_id (e.g. 's000') to subject metadata dictionary.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"RT-BENE subjects file not found: {path}")

    subjects: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                try:
                    idx = int(parts[0])
                    lbl_file = parts[1]
                    left_dir = parts[2]
                    right_dir = parts[3]
                    split_name = parts[4].lower()
                    fold = int(parts[5])
                    sub_id = lbl_file.split("_")[0]

                    subjects[sub_id] = {
                        "subject_id": sub_id,
                        "subject_index": idx,
                        "label_file": lbl_file,
                        "left_eye_dir": left_dir,
                        "right_eye_dir": right_dir,
                        "split": split_name,
                        "fold": fold,
                    }
                except ValueError:
                    continue

    return subjects


