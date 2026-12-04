"""PyTorch Dataset Adapter and DataLoader Factory for RT-BENE Eye Dataset.

Provides efficient, streaming access to 60x36 RGB eye images with on-the-fly decoding,
preserving strict subject-level train/validation disjointness.
"""

from pathlib import Path
import random
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.dataset import RTBENEDataset, RTBENESample


class RTBENEPyTorchDataset(Dataset):
    """PyTorch Dataset wrapper around RTBENEDataset for CNN model training & evaluation.

    Maps:
        - Image: (3, 36, 60) float32 tensor normalized to [0.0, 1.0] (RGB).
        - Target: float32 tensor scalar (1.0 for Closed Eye / Blink, 0.0 for Open Eye).
        - Metadata: Dict with subject_id, frame_id, eye_side, split, fold.
    """

    def __init__(
        self,
        dataset_dir: Union[str, Path],
        split: Optional[str] = "training",
        fold: Optional[int] = None,
        subjects: Optional[List[str]] = None,
        include_uncertain: bool = False,
        augment: bool = False,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.augment = augment
        self.transform = transform

        # Underlying loader (streaming, does not load all pixels into RAM)
        self.rt_bene_ds = RTBENEDataset(
            dataset_dir=self.dataset_dir,
            split=split,
            fold=fold,
            subjects=subjects,
            include_uncertain=include_uncertain,
            eye_sides=("left", "right"),
            grayscale=False,  # Return RGB 3-channel
            load_images_into_memory=False,  # Strict on-the-fly loading for low RAM
        )

        # Filter out any sample where eye_state is None (uncertain or invalid)
        self.valid_samples: List[RTBENESample] = [
            s for s in self.rt_bene_ds.samples if s.eye_state is not None
        ]

        # Compute ground-truth class distribution
        # Positive class: Closed (eye_state == 0) -> target = 1.0
        # Negative class: Open (eye_state == 1) -> target = 0.0
        self.closed_count = sum(1 for s in self.valid_samples if s.eye_state == 0)
        self.open_count = sum(1 for s in self.valid_samples if s.eye_state == 1)

    def __len__(self) -> int:
        return len(self.valid_samples)

    def get_class_counts(self) -> Dict[str, int]:
        return {"open": self.open_count, "closed": self.closed_count, "total": len(self.valid_samples)}

    def get_pos_weight(self) -> float:
        """Computes positive class weight for BCEWithLogitsLoss: N_open / N_closed."""
        if self.closed_count == 0:
            return 1.0
        return float(self.open_count / self.closed_count)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        sample = self.valid_samples[idx]

        # Target mapping: Closed Eye = 1.0, Open Eye = 0.0
        target = 1.0 if sample.eye_state == 0 else 0.0
        target_tensor = torch.tensor([target], dtype=torch.float32)

        # Read image from disk
        img_bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            # Fallback zero-filled tensor on unreadable image
            img_tensor = torch.zeros(3, 36, 60, dtype=torch.float32)
            meta = {
                "subject_id": sample.subject_id,
                "frame_id": sample.frame_id,
                "eye_side": sample.eye_side,
                "split": sample.split,
                "fold": sample.fold,
                "corrupted": True,
            }
            return img_tensor, target_tensor, meta

        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Data augmentation (training only)
        if self.augment:
            # 1. Random horizontal flip (50% probability)
            if random.random() > 0.5:
                img_rgb = cv2.flip(img_rgb, 1)

            # 2. Random brightness/contrast jitter (+/- 12%)
            alpha = random.uniform(0.88, 1.12)
            beta = random.uniform(-10.0, 10.0)
            img_rgb = np.clip(alpha * img_rgb + beta, 0, 255).astype(np.uint8)

        # Convert to Tensor (C, H, W) and normalize to [0.0, 1.0]
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0

        if self.transform is not None:
            img_tensor = self.transform(img_tensor)

        meta = {
            "subject_id": sample.subject_id,
            "frame_id": sample.frame_id,
            "eye_side": sample.eye_side,
            "split": sample.split,
            "fold": sample.fold,
            "corrupted": False,
        }

        return img_tensor, target_tensor, meta


def create_rt_bene_dataloaders(
    data_dir: Union[str, Path] = "data/raw/rt_bene",
    batch_size: int = 64,
    num_workers: int = 0,
    augment_train: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    """Factory creating official subject-disjoint Training and Validation DataLoaders.

    Training: 12 subjects (Folds 0, 1, 2)
    Validation: 4 subjects (Fold 3)
    Excluded: s006 (Fold -1)

    Args:
        data_dir: Path to directory containing RT-BENE data.
        batch_size: Batch size (default 64, optimized for CPU).
        num_workers: Worker subprocesses (default 0 for Windows memory safety).
        augment_train: Whether to apply data augmentation to training split.
        seed: Random seed for DataLoader generator reproducibility.

    Returns:
        (train_loader, val_loader, stats_dict)
    """
    g = torch.Generator()
    g.manual_seed(seed)

    train_dataset = RTBENEPyTorchDataset(
        dataset_dir=data_dir,
        split="training",
        include_uncertain=False,
        augment=augment_train,
    )

    val_dataset = RTBENEPyTorchDataset(
        dataset_dir=data_dir,
        split="validation",
        include_uncertain=False,
        augment=False,  # Strictly untouched validation data
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=g,
        pin_memory=False,  # CPU execution
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    stats = {
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "train_class_counts": train_dataset.get_class_counts(),
        "val_class_counts": val_dataset.get_class_counts(),
        "pos_weight": train_dataset.get_pos_weight(),
        "batch_size": batch_size,
        "num_workers": num_workers,
    }

    return train_loader, val_loader, stats

