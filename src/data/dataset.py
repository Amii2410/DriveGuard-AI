"""Clean, modular dataset loader interface for DriveGuard AI.

Provides standard abstractions for streaming video frames, timestamps,
metadata, and synchronized ground-truth annotations without exhausting RAM.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Set, Tuple, Union

import cv2
import numpy as np


@dataclass(frozen=True)
class FrameSample:
    """Represents a single decoded video frame with timing and ground truth."""
    frame: np.ndarray
    """Decoded image array in BGR uint8 format."""

    frame_idx: int
    """0-indexed sequential frame number."""

    timestamp: float
    """Elapsed playback time in seconds from video start."""

    ground_truth: Optional[Dict[str, Any]] = None
    """Ground-truth labels active for this frame (if available)."""

    metadata: Dict[str, Any] = field(default_factory=dict)
    """Origin video path, nominal FPS, and dimensions."""


class BaseDatasetLoader(ABC):
    """Abstract base class defining the standardized dataset access contract."""

    @abstractmethod
    def __len__(self) -> int:
        """Returns the total number of clips/samples in the dataset."""
        pass

    @abstractmethod
    def stream_frames(self) -> Generator[FrameSample, None, None]:
        """Yields FrameSample instances sequentially without accumulating frames in memory."""
        pass

    def __enter__(self) -> "BaseDatasetLoader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Releases underlying video decoders and file handles."""
        pass


class GenericVideoDataset(BaseDatasetLoader):
    """Concrete video frame streaming loader for standard single-video or video directory inputs."""

    def __init__(
        self,
        video_path: Union[str, Path],
        annotations: Optional[Dict[int, Dict[str, Any]]] = None,
        convert_to_rgb: bool = False,
    ):
        """Initializes video streaming reader.

        Args:
            video_path: Path to target video file.
            annotations: Optional pre-parsed dictionary mapping frame_idx -> ground-truth dict.
            convert_to_rgb: If True, converts OpenCV's native BGR format to RGB.
        """
        self.video_path = Path(video_path)
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        self.annotations = annotations or {}
        self.convert_to_rgb = convert_to_rgb
        self._cap: Optional[cv2.VideoCapture] = None

        # Inspect basic headers
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise IOError(f"Could not open video file: {self.video_path}")

        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(cap.get(cv2.CAP_PROP_FPS))
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = (self.frame_count / self.fps) if (self.fps > 0 and self.frame_count > 0) else 0.0
        cap.release()

    def __len__(self) -> int:
        return self.frame_count

    def stream_frames(self) -> Generator[FrameSample, None, None]:
        """Streams frames sequentially from disk using a single frame buffer in memory."""
        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise IOError(f"Failed to open video stream: {self.video_path}")

        frame_idx = 0
        try:
            while True:
                ret, frame = self._cap.read()
                if not ret or frame is None:
                    break

                if self.convert_to_rgb:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Preserve native timestamp: use hardware time if valid, else calculate from FPS
                pos_msec = self._cap.get(cv2.CAP_PROP_POS_MSEC)
                if pos_msec > 0:
                    timestamp = pos_msec / 1000.0
                elif self.fps > 0:
                    timestamp = frame_idx / self.fps
                else:
                    timestamp = 0.0

                gt = self.annotations.get(frame_idx)

                yield FrameSample(
                    frame=frame,
                    frame_idx=frame_idx,
                    timestamp=timestamp,
                    ground_truth=gt,
                    metadata={
                        "source": str(self.video_path),
                        "width": self.width,
                        "height": self.height,
                        "fps": self.fps,
                    },
                )
                frame_idx += 1
        finally:
            self.close()

    def close(self) -> None:
        if self._cap is not None and self._cap.isOpened():
            self._cap.release()
            self._cap = None


class YawDDAnnotationParser:
    """Specialized adapter for University of Ottawa's YawDD ground-truth format.

    YawDD annotation format:
        <start_frame> <end_frame> <action>
    where action is 'Normal', 'Talking', or 'Yawning'.
    """

    @staticmethod
    def parse(file_path: Union[str, Path]) -> Dict[int, Dict[str, Any]]:
        """Parses interval-based YawDD annotation into per-frame ground truth mapping."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Annotation file not found: {path}")

        frame_labels: Dict[int, Dict[str, Any]] = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        start_f, end_f, label = int(parts[0]), int(parts[1]), parts[2]
                        is_yawning = (label.lower() == "yawning")
                        for idx in range(start_f, end_f + 1):
                            frame_labels[idx] = {
                                "raw_label": label,
                                "is_yawning": is_yawning,
                                "is_drowsy": is_yawning,
                            }
                    except ValueError:
                        continue

        return frame_labels


@dataclass(frozen=True)
class MRLEyeSample:
    """Represents a single parsed MRL Eye dataset image sample with metadata."""
    image_path: Path
    """Path to the eye image file."""

    subject_id: str
    """Subject identifier (e.g. 's0001' to 's0037')."""

    image_id: str
    """Sequential image capture index."""

    gender: int
    """0: male, 1: female."""

    glasses: int
    """0: without glasses, 1: with glasses."""

    eye_state: int
    """Ground truth eye state: 0: closed, 1: open."""

    eye_state_label: str
    """Text label: 'closed' or 'open'."""

    reflections: int
    """0: no reflection, 1: small reflection, 2: large reflection."""

    lighting: int
    """0: poor lighting, 1: good lighting."""

    sensor_id: str
    """'01': RealSense, '02': IDS, '03': Aptina."""

    image: Optional[np.ndarray] = None
    """Decoded pixel array (loaded dynamically or cached)."""


class MRLEyeDataset(BaseDatasetLoader):
    """Dataset loader and subject-independent split manager for the MRL Eye Dataset.

    Features:
    - Subject-independent train / val / test splitting preventing data leakage.
    - Lazy loading or cached image access with optional grayscale/color mode.
    - Filtering of ambiguous samples (e.g. large specular reflections).
    - Full compatibility with BaseDatasetLoader streaming contracts.
    """

    # Standard subject-independent partition across all 37 recorded subjects
    DEFAULT_TRAIN_SUBJECTS: List[str] = [
        f"s{i:04d}" for i in range(1, 27)
    ]  # 26 subjects (~70%)
    DEFAULT_VAL_SUBJECTS: List[str] = [
        f"s{i:04d}" for i in range(27, 32)
    ]  # 5 subjects (~14%)
    DEFAULT_TEST_SUBJECTS: List[str] = [
        f"s{i:04d}" for i in range(32, 38)
    ]  # 6 subjects (~16%)

    def __init__(
        self,
        dataset_dir: Union[str, Path],
        split: Optional[str] = None,
        subjects: Optional[List[str]] = None,
        filter_large_reflections: bool = False,
        grayscale: bool = True,
        load_images_into_memory: bool = False,
        custom_splits: Optional[Dict[str, List[str]]] = None,
    ):
        """Initializes MRL Eye Dataset reader.

        Args:
            dataset_dir: Path to directory containing MRL Eye PNG images.
            split: Optional split filter: 'train', 'val', 'test', or None for all.
            subjects: Optional explicit list of subject IDs to include.
            filter_large_reflections: If True, excludes samples with reflections==2.
            grayscale: If True, loads images in single-channel grayscale (standard for eye state).
            load_images_into_memory: If True, pre-decodes images into RAM (for small subsets).
            custom_splits: Optional custom dictionary mapping 'train', 'val', 'test' to subject IDs.
        """
        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")
        if not self.dataset_dir.is_dir():
            raise NotADirectoryError(f"Dataset path is not a directory: {self.dataset_dir}")

        self.split = split.lower() if split else None
        self.filter_large_reflections = filter_large_reflections
        self.grayscale = grayscale
        self.load_images_into_memory = load_images_into_memory

        # Setup split subjects
        splits_map = custom_splits or {
            "train": self.DEFAULT_TRAIN_SUBJECTS,
            "val": self.DEFAULT_VAL_SUBJECTS,
            "test": self.DEFAULT_TEST_SUBJECTS,
        }

        if self.split is not None and self.split not in splits_map:
            raise ValueError(
                f"Unknown split '{self.split}'. Valid splits are: {sorted(list(splits_map.keys()))}"
            )

        # Validate that default/custom splits have zero subject leakage
        if custom_splits or split:
            train_s = set(splits_map.get("train", []))
            val_s = set(splits_map.get("val", []))
            test_s = set(splits_map.get("test", []))
            if not train_s.isdisjoint(val_s):
                raise ValueError(f"Data leakage detected: train and val splits share subjects: {train_s & val_s}")
            if not train_s.isdisjoint(test_s):
                raise ValueError(f"Data leakage detected: train and test splits share subjects: {train_s & test_s}")
            if not val_s.isdisjoint(test_s):
                raise ValueError(f"Data leakage detected: val and test splits share subjects: {val_s & test_s}")

        if subjects is not None:
            self.allowed_subjects: Optional[Set[str]] = set(subjects)
        elif self.split in splits_map:
            self.allowed_subjects = set(splits_map[self.split])
        else:
            self.allowed_subjects = None

        # Discover and parse samples
        from src.data.validator import parse_mrl_filename

        self.samples: List[MRLEyeSample] = []
        if self.dataset_dir.is_dir():
            for p in sorted(self.dataset_dir.glob("**/*.png")):
                parsed = parse_mrl_filename(p)
                if parsed is None:
                    continue

                if self.allowed_subjects is not None and parsed["subject_id"] not in self.allowed_subjects:
                    continue

                if self.filter_large_reflections and parsed["reflections"] == 2:
                    continue

                img_data = None
                if self.load_images_into_memory:
                    flag = cv2.IMREAD_GRAYSCALE if self.grayscale else cv2.IMREAD_COLOR
                    img_data = cv2.imread(str(p), flag)

                sample = MRLEyeSample(
                    image_path=p,
                    subject_id=parsed["subject_id"],
                    image_id=parsed["image_id"],
                    gender=parsed["gender"],
                    glasses=parsed["glasses"],
                    eye_state=parsed["eye_state"],
                    eye_state_label=parsed["eye_state_label"],
                    reflections=parsed["reflections"],
                    lighting=parsed["lighting"],
                    sensor_id=parsed["sensor_id"],
                    image=img_data,
                )
                self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> MRLEyeSample:
        sample = self.samples[idx]
        if sample.image is None:
            flag = cv2.IMREAD_GRAYSCALE if self.grayscale else cv2.IMREAD_COLOR
            decoded = cv2.imread(str(sample.image_path), flag)
            return MRLEyeSample(
                image_path=sample.image_path,
                subject_id=sample.subject_id,
                image_id=sample.image_id,
                gender=sample.gender,
                glasses=sample.glasses,
                eye_state=sample.eye_state,
                eye_state_label=sample.eye_state_label,
                reflections=sample.reflections,
                lighting=sample.lighting,
                sensor_id=sample.sensor_id,
                image=decoded,
            )
        return sample

    def stream_samples(self) -> Generator[MRLEyeSample, None, None]:
        """Yields MRLEyeSample instances sequentially."""
        for i in range(len(self)):
            yield self[i]

    def stream_frames(self) -> Generator[FrameSample, None, None]:
        """Yields FrameSample instances for pipeline compatibility."""
        for idx in range(len(self)):
            sample = self[idx]
            frame_bgr = sample.image
            if frame_bgr is not None and len(frame_bgr.shape) == 2:
                frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)

            yield FrameSample(
                frame=frame_bgr,
                frame_idx=idx,
                timestamp=idx / 30.0,
                ground_truth={
                    "eye_state": sample.eye_state_label,
                    "is_closed": sample.eye_state == 0,
                    "is_open": sample.eye_state == 1,
                    "subject_id": sample.subject_id,
                    "glasses": sample.glasses,
                },
                metadata={
                    "source": str(sample.image_path),
                    "dataset": "mrl_eye",
                    "subject_id": sample.subject_id,
                    "sensor_id": sample.sensor_id,
                },
            )

    def get_label_distribution(self) -> Dict[str, int]:
        """Returns counts of open and closed eye samples in this dataset/split."""
        counts = {"closed": 0, "open": 0}
        for s in self.samples:
            counts[s.eye_state_label] += 1
        return counts

    def get_subject_list(self) -> List[str]:
        """Returns sorted list of distinct subjects in this dataset/split."""
        return sorted(list({s.subject_id for s in self.samples}))


@dataclass(frozen=True)
class RTBENESample:
    """Represents a single parsed RT-BENE eye image sample with metadata."""
    image_path: Path
    """Path to the eye image file."""

    subject_id: str
    """Subject identifier (e.g. 's000' to 's016')."""

    frame_id: str
    """6-digit sequential capture frame identifier (e.g. '000001')."""

    eye_side: str
    """'left' or 'right'."""

    eye_state: Optional[int]
    """Ground truth eye state: 0: closed, 1: open, or None if uncertain."""

    eye_state_label: str
    """Text label: 'open', 'closed', or 'uncertain'."""

    raw_label: float
    """Original float label: 0.0 (open), 1.0 (closed), 0.5 (uncertain)."""

    fold: int
    """Cross-validation fold index: 0, 1, 2, 3, or -1 (discarded)."""

    split: str
    """Official split assignment: 'training', 'validation', or 'discarded'."""

    image: Optional[np.ndarray] = None
    """Decoded pixel array (loaded dynamically or cached)."""


class RTBENEDataset(BaseDatasetLoader):
    """Dataset loader and subject-level split manager for the RT-BENE Dataset.

    Features:
    - Subject-disjoint train / validation / test partitioning preventing biometric leakage.
    - Official fold mapping: Fold 0, 1, 2 (training), Fold 3 (validation), Fold -1 (s006, discarded).
    - Separation of left and right eyes, with frame-level correspondence.
    - Strict handling and exclusion of uncertain (0.5) labels from binary training sets.
    - Lazy loading or cached image access with optional grayscale/color mode.
    - Full streaming compatibility with BaseDatasetLoader and FrameSample pipeline interface.
    """

    # Official subject assignments by fold from rt_bene_subjects.csv
    OFFICIAL_FOLDS: Dict[int, List[str]] = {
        0: ["s001", "s002", "s008", "s010"],
        1: ["s003", "s004", "s007", "s009"],
        2: ["s005", "s012", "s013", "s014"],
        3: ["s000", "s011", "s015", "s016"],
    }
    DISCARDED_SUBJECTS: List[str] = ["s006"]

    # Official 2-way benchmark assignment (12 train, 4 val)
    DEFAULT_TRAIN_SUBJECTS: List[str] = [
        "s001", "s002", "s008", "s010",
        "s003", "s004", "s007", "s009",
        "s005", "s012", "s013", "s014",
    ]  # Folds 0, 1, 2
    DEFAULT_VAL_SUBJECTS: List[str] = [
        "s000", "s011", "s015", "s016",
    ]  # Fold 3

    # Held-out 3-way partition (when a disjoint test set is requested)
    DEFAULT_HELD_OUT_TRAIN: List[str] = [
        "s001", "s002", "s008", "s010",
        "s003", "s004", "s007", "s009",
    ]  # Folds 0, 1 (8 subjects)
    DEFAULT_HELD_OUT_VAL: List[str] = [
        "s005", "s012", "s013", "s014",
    ]  # Fold 2 (4 subjects)
    DEFAULT_HELD_OUT_TEST: List[str] = [
        "s000", "s011", "s015", "s016",
    ]  # Fold 3 (4 subjects)

    def __init__(
        self,
        dataset_dir: Union[str, Path],
        split: Optional[str] = None,
        fold: Optional[int] = None,
        subjects: Optional[List[str]] = None,
        include_uncertain: bool = False,
        eye_sides: Tuple[str, ...] = ("left", "right"),
        grayscale: bool = True,
        load_images_into_memory: bool = False,
        custom_splits: Optional[Dict[str, List[str]]] = None,
    ):
        """Initializes RT-BENE Dataset reader."""
        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")
        if not self.dataset_dir.is_dir():
            raise NotADirectoryError(f"Dataset path is not a directory: {self.dataset_dir}")

        self.split = split.lower() if split else None
        self.fold = fold
        self.include_uncertain = include_uncertain
        self.eye_sides = set(eye_sides)
        self.grayscale = grayscale
        self.load_images_into_memory = load_images_into_memory

        splits_map = custom_splits or {
            "training": self.DEFAULT_TRAIN_SUBJECTS,
            "validation": self.DEFAULT_VAL_SUBJECTS,
            "train": self.DEFAULT_HELD_OUT_TRAIN,
            "val": self.DEFAULT_HELD_OUT_VAL,
            "test": self.DEFAULT_HELD_OUT_TEST,
        }

        # Validate disjointness for splits
        if custom_splits or (self.split in ("train", "val", "test")):
            train_s = set(splits_map.get("train", []))
            val_s = set(splits_map.get("val", []))
            test_s = set(splits_map.get("test", []))
            if not train_s.isdisjoint(val_s):
                raise ValueError(f"Data leakage detected: train and val splits share subjects: {train_s & val_s}")
            if not train_s.isdisjoint(test_s):
                raise ValueError(f"Data leakage detected: train and test splits share subjects: {train_s & test_s}")
            if not val_s.isdisjoint(test_s):
                raise ValueError(f"Data leakage detected: val and test splits share subjects: {val_s & test_s}")

        if self.split is not None and self.split not in splits_map:
            raise ValueError(f"Unknown split '{self.split}'. Valid splits are: {sorted(list(splits_map.keys()))}")

        # Determine allowed subjects
        if subjects is not None:
            self.allowed_subjects: Optional[Set[str]] = set(subjects)
        elif self.fold is not None:
            if self.fold not in self.OFFICIAL_FOLDS and self.fold != -1:
                raise ValueError(f"Invalid fold index {self.fold}. Valid folds are 0, 1, 2, 3, or -1.")
            self.allowed_subjects = set(self.OFFICIAL_FOLDS.get(self.fold, self.DISCARDED_SUBJECTS))
        elif self.split in splits_map:
            self.allowed_subjects = set(splits_map[self.split])
        else:
            self.allowed_subjects = None

        from src.data.validator import parse_rt_bene_label, parse_rt_bene_subjects_csv

        self.samples: List[RTBENESample] = []
        subjects_csv = self.dataset_dir / "rt_bene_subjects.csv"

        if subjects_csv.is_file():
            subjects_meta = parse_rt_bene_subjects_csv(subjects_csv)
            for sub_id, meta in sorted(subjects_meta.items()):
                if self.allowed_subjects is not None and sub_id not in self.allowed_subjects:
                    continue

                label_file = self.dataset_dir / meta["label_file"]
                if not label_file.is_file():
                    continue

                left_dir = self.dataset_dir / meta["left_eye_dir"]
                right_dir = self.dataset_dir / meta["right_eye_dir"]

                with open(label_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split(",")
                        if len(parts) < 2:
                            continue

                        left_fname = parts[0].strip()
                        raw_lbl_str = parts[1].strip()
                        eye_state, label_text = parse_rt_bene_label(raw_lbl_str)

                        if label_text == "invalid":
                            continue

                        if not self.include_uncertain and label_text == "uncertain":
                            continue

                        try:
                            raw_val = float(raw_lbl_str)
                        except ValueError:
                            continue

                        frame_id = left_fname.replace("left_", "").replace("_rgb.png", "").replace(".png", "")
                        right_fname = left_fname.replace("left_", "right_")

                        # Left eye
                        if "left" in self.eye_sides:
                            left_path = left_dir / left_fname
                            if left_path.is_file():
                                img_data = None
                                if self.load_images_into_memory:
                                    flag = cv2.IMREAD_GRAYSCALE if self.grayscale else cv2.IMREAD_COLOR
                                    img_data = cv2.imread(str(left_path), flag)

                                self.samples.append(
                                    RTBENESample(
                                        image_path=left_path,
                                        subject_id=sub_id,
                                        frame_id=frame_id,
                                        eye_side="left",
                                        eye_state=eye_state,
                                        eye_state_label=label_text,
                                        raw_label=raw_val,
                                        fold=meta["fold"],
                                        split=meta["split"],
                                        image=img_data,
                                    )
                                )

                        # Right eye
                        if "right" in self.eye_sides:
                            right_path = right_dir / right_fname
                            if right_path.is_file():
                                img_data = None
                                if self.load_images_into_memory:
                                    flag = cv2.IMREAD_GRAYSCALE if self.grayscale else cv2.IMREAD_COLOR
                                    img_data = cv2.imread(str(right_path), flag)

                                self.samples.append(
                                    RTBENESample(
                                        image_path=right_path,
                                        subject_id=sub_id,
                                        frame_id=frame_id,
                                        eye_side="right",
                                        eye_state=eye_state,
                                        eye_state_label=label_text,
                                        raw_label=raw_val,
                                        fold=meta["fold"],
                                        split=meta["split"],
                                        image=img_data,
                                    )
                                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> RTBENESample:
        sample = self.samples[idx]
        if sample.image is None:
            flag = cv2.IMREAD_GRAYSCALE if self.grayscale else cv2.IMREAD_COLOR
            decoded = cv2.imread(str(sample.image_path), flag)
            return RTBENESample(
                image_path=sample.image_path,
                subject_id=sample.subject_id,
                frame_id=sample.frame_id,
                eye_side=sample.eye_side,
                eye_state=sample.eye_state,
                eye_state_label=sample.eye_state_label,
                raw_label=sample.raw_label,
                fold=sample.fold,
                split=sample.split,
                image=decoded,
            )
        return sample

    def stream_samples(self) -> Generator[RTBENESample, None, None]:
        for i in range(len(self)):
            yield self[i]

    def stream_frames(self) -> Generator[FrameSample, None, None]:
        for idx in range(len(self)):
            sample = self[idx]
            frame_bgr = sample.image
            if frame_bgr is not None and len(frame_bgr.shape) == 2:
                frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)

            yield FrameSample(
                frame=frame_bgr,
                frame_idx=idx,
                timestamp=idx / 30.0,
                ground_truth={
                    "eye_state": sample.eye_state_label,
                    "is_closed": (sample.eye_state == 0) if sample.eye_state is not None else None,
                    "is_open": (sample.eye_state == 1) if sample.eye_state is not None else None,
                    "is_uncertain": (sample.eye_state is None),
                    "raw_label": sample.raw_label,
                    "subject_id": sample.subject_id,
                    "eye_side": sample.eye_side,
                    "fold": sample.fold,
                },
                metadata={
                    "source": str(sample.image_path),
                    "dataset": "rt_bene",
                    "subject_id": sample.subject_id,
                    "eye_side": sample.eye_side,
                    "frame_id": sample.frame_id,
                },
            )

    def get_label_distribution(self) -> Dict[str, int]:
        counts = {"open": 0, "closed": 0, "uncertain": 0}
        for s in self.samples:
            counts[s.eye_state_label] = counts.get(s.eye_state_label, 0) + 1
        return counts

    def get_subject_list(self) -> List[str]:
        return sorted(list({s.subject_id for s in self.samples}))

    def get_uncertain_count(self) -> int:
        return sum(1 for s in self.samples if s.eye_state_label == "uncertain")


