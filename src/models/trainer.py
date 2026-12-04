"""Training Pipeline Orchestrator, Checkpoint Manager & Reproducibility Controls.

Implements clean, modular training and evaluation workflows tailored for
CPU-optimized execution with strict resource limits and checkpoint management.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.metrics import compute_binary_metrics


def set_seed(seed: int = 42) -> None:
    """Sets deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class CheckpointManager:
    """Manages lean checkpoint saving and resumption under constrained disk space (<4 GB).

    Only maintains 'best_model.pt' and 'latest_checkpoint.pt' to prevent disk exhaustion.
    """

    def __init__(
        self,
        checkpoint_dir: Union[str, Path] = "checkpoints/eye_state",
        monitor_metric: str = "val_pr_auc",
        mode: str = "max",
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.monitor_metric = monitor_metric
        self.mode = mode.lower()
        self.best_metric_val = -float("inf") if self.mode == "max" else float("inf")
        self.best_epoch = 0

    def is_better(self, val: float) -> bool:
        if self.mode == "max":
            return val > self.best_metric_val
        return val < self.best_metric_val

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, Any],
        config: Optional[Dict[str, Any]] = None,
        is_best: bool = False,
    ) -> Path:
        """Saves current state dictionary and updates best checkpoint if warranted."""
        checkpoint_data = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "config": config or {},
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

        # 1. Always save latest checkpoint
        latest_path = self.checkpoint_dir / "latest_checkpoint.pt"
        torch.save(checkpoint_data, latest_path)

        # 2. Save best checkpoint if flagged
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint_data, best_path)
            cur_metric = metrics.get(self.monitor_metric, 0.0)
            self.best_metric_val = cur_metric
            self.best_epoch = epoch
            return best_path

        return latest_path

    def load_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> Dict[str, Any]:
        """Loads weights and state from checkpoint file."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found at: {path}")

        data = torch.load(path, map_location="cpu")
        model.load_state_dict(data["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in data:
            optimizer.load_state_dict(data["optimizer_state_dict"])

        return {
            "epoch": data.get("epoch", 0),
            "metrics": data.get("metrics", {}),
            "config": data.get("config", {}),
        }


class EyeStateTrainer:
    """Orchestrates model evaluation, validation loops, metric tracking, and checkpointing."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: Union[str, torch.device] = "cpu",
        checkpoint_dir: str = "checkpoints/eye_state",
        monitor_metric: str = "pr_auc",
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.criterion = criterion
        self.optimizer = optimizer or torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.checkpoint_manager = CheckpointManager(checkpoint_dir, monitor_metric=monitor_metric, mode="max")
        self.history: List[Dict[str, Any]] = []

    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        threshold: float = 0.5,
        max_batches: Optional[int] = None,
    ) -> Tuple[float, Dict[str, Any]]:
        """Evaluates model over DataLoader, returning avg loss and comprehensive metrics."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        all_targets: List[int] = []
        all_probs: List[float] = []

        for b_idx, (images, targets, _) in enumerate(dataloader):
            if max_batches is not None and b_idx >= max_batches:
                break

            images = images.to(self.device)
            targets = targets.to(self.device)

            logits = self.model(images)
            loss = self.criterion(logits, targets)
            total_loss += loss.item()
            n_batches += 1

            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            true_y = targets.cpu().numpy().ravel()

            all_probs.extend(probs.tolist())
            all_targets.extend(true_y.tolist())

        avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
        metrics = compute_binary_metrics(all_targets, all_probs, threshold=threshold)
        metrics["loss"] = float(avg_loss)

        return avg_loss, metrics

    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
        max_batches: Optional[int] = None,
        log_interval: int = 50,
    ) -> float:
        """Executes single training epoch."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for b_idx, (images, targets, _) in enumerate(train_loader):
            if max_batches is not None and b_idx >= max_batches:
                break

            images = images.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, targets)
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

            if b_idx % log_interval == 0 and b_idx > 0:
                print(f"  [Epoch {epoch} | Batch {b_idx}/{len(train_loader)}] Loss: {loss.item():.4f}")

        return total_loss / n_batches if n_batches > 0 else 0.0

    def save_history(self, output_path: Union[str, Path] = "reports/training_history.json") -> Path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        return out_p

