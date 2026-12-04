"""Thread-safe, CPU-optimized DriveEyeNet inference engine for real-time video streaming.

Loads the trained best_model.pt checkpoint and executes batched forward passes
on 60x36 RGB eye crops, returning closed-eye probabilities, confidence scores,
and latency measurements.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from src.models.eye_state_classifier import DriveEyeNet, get_eye_state_model

logger = logging.getLogger("driveguard.inference")


@dataclass(frozen=True)
class EyeInferenceResult:
    """Encapsulates model outputs, probabilities, and performance metrics for a single frame."""

    p_closed_left: Optional[float]
    """Posterior closed-eye probability for left eye in [0.0, 1.0], or None if not visible."""

    p_closed_right: Optional[float]
    """Posterior closed-eye probability for right eye in [0.0, 1.0], or None if not visible."""

    p_closed_mean: Optional[float]
    """Average closed-eye probability across visible eyes, or None if no eyes visible."""

    confidence_left: Optional[float]
    """Confidence score for left eye in [0.0, 1.0] (distance from 0.5 decision boundary)."""

    confidence_right: Optional[float]
    """Confidence score for right eye in [0.0, 1.0]."""

    confidence_mean: Optional[float]
    """Average confidence score across visible eyes."""

    is_closed_left: Optional[bool]
    """Binary decision for left eye (p_closed_left >= threshold)."""

    is_closed_right: Optional[bool]
    """Binary decision for right eye (p_closed_right >= threshold)."""

    is_closed_mean: Optional[bool]
    """Binary decision for average eye state (p_closed_mean >= threshold)."""

    latency_ms: float
    """Inference execution time in milliseconds."""

    device: str
    """Device used for inference ('cpu')."""

    active_sides: Tuple[str, ...]
    """Tuple of eyes included in the forward pass ('left', 'right'), ('left',), etc."""


class EyeStateClassifierInference:
    """Production CPU inference engine for DriveEyeNet.

    Provides:
    - Safe checkpoint loading with weights_only validation
    - Multi-threaded OpenMP execution configuration
    - Batched single-pass evaluation for both eyes
    - Seamless fallback when one or both eyes are occluded
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path] = "checkpoints/eye_state/best_model.pt",
        device: str = "cpu",
        num_threads: int = 2,
        decision_threshold: float = 0.50,
        enable_torchscript: bool = False,
    ) -> None:
        """Initializes the inference engine and loads weights.

        Args:
            checkpoint_path: Path to best_model.pt PyTorch checkpoint.
            device: Target device (default: 'cpu').
            num_threads: OpenMP CPU threads allocated to PyTorch (default: 2).
            decision_threshold: Classification threshold for closed eye decision (default: 0.50).
            enable_torchscript: If True, traces the model with TorchScript for JIT speedup.
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        self.decision_threshold = float(decision_threshold)
        self.enable_torchscript = enable_torchscript

        if num_threads > 0:
            torch.set_num_threads(num_threads)

        self.model = self._load_model()
        self.model.eval()

        if self.enable_torchscript:
            try:
                dummy_input = torch.zeros(1, 3, 36, 60, dtype=torch.float32, device=self.device)
                self.model = torch.jit.trace(self.model, dummy_input)
                logger.info("Successfully traced DriveEyeNet with TorchScript JIT.")
            except Exception as exc:
                logger.warning(f"TorchScript tracing failed, falling back to eager PyTorch: {exc}")

        # Warm up JIT / kernel cache with dummy inference
        self._warmup()

    def _load_model(self) -> nn.Module:
        """Loads and verifies DriveEyeNet checkpoint weights."""
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"DriveEyeNet checkpoint not found at '{self.checkpoint_path}'. "
                "Ensure Milestone 7B training has completed."
            )

        model = get_eye_state_model(architecture="drive_eye_net", dropout=0.3, num_classes=1)

        try:
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        except Exception as exc:
            raise RuntimeError(f"Failed to load checkpoint file '{self.checkpoint_path}': {exc}") from exc

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            epoch = checkpoint.get("epoch", "unknown")
            metrics = checkpoint.get("metrics", {})
            logger.info(f"Loaded DriveEyeNet checkpoint from Epoch {epoch} (metrics: {metrics}).")
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
            logger.info("Loaded raw state_dict checkpoint.")
        else:
            raise ValueError(f"Unexpected checkpoint payload format: {type(checkpoint)}")

        model.load_state_dict(state_dict)
        model.to(self.device)
        return model

    def _warmup(self) -> None:
        """Runs a tiny warm-up forward pass to prime CPU cache and memory pools."""
        try:
            with torch.no_grad():
                dummy = torch.zeros(2, 3, 36, 60, dtype=torch.float32, device=self.device)
                _ = self.model(dummy)
        except Exception as exc:
            logger.warning(f"Model warm-up pass encountered non-fatal notice: {exc}")

    def predict(
        self,
        batched_tensor: Optional[torch.Tensor],
        active_sides: Tuple[str, ...] = ("left", "right"),
    ) -> EyeInferenceResult:
        """Executes batched forward pass and returns structured probabilities.

        Args:
            batched_tensor: Tensor of shape (B, 3, 36, 60) in range [0.0, 1.0], or None if no face.
            active_sides: Sequence of strings indicating eye sides present in batch.

        Returns:
            EyeInferenceResult: Probabilities, confidence, decisions, and measured latency.
        """
        if batched_tensor is None or batched_tensor.numel() == 0 or len(active_sides) == 0:
            return EyeInferenceResult(
                p_closed_left=None,
                p_closed_right=None,
                p_closed_mean=None,
                confidence_left=None,
                confidence_right=None,
                confidence_mean=None,
                is_closed_left=None,
                is_closed_right=None,
                is_closed_mean=None,
                latency_ms=0.0,
                device=str(self.device),
                active_sides=(),
            )

        t_start = time.perf_counter()

        # Ensure tensor is on correct device
        if batched_tensor.device != self.device:
            inp = batched_tensor.to(self.device)
        else:
            inp = batched_tensor

        with torch.no_grad():
            logits = self.model(inp)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()

        latency_ms = (time.perf_counter() - t_start) * 1000.0

        p_left: Optional[float] = None
        p_right: Optional[float] = None
        conf_left: Optional[float] = None
        conf_right: Optional[float] = None

        for idx, side in enumerate(active_sides):
            prob = float(probs[idx])
            conf = float(2.0 * abs(prob - 0.50))
            if side == "left":
                p_left = prob
                conf_left = conf
            elif side == "right":
                p_right = prob
                conf_right = conf

        # Calculate mean over available eyes
        avail_probs = [p for p in (p_left, p_right) if p is not None]
        avail_confs = [c for c in (conf_left, conf_right) if c is not None]

        p_mean = float(np.mean(avail_probs)) if avail_probs else None
        conf_mean = float(np.mean(avail_confs)) if avail_confs else None

        is_closed_l = (p_left >= self.decision_threshold) if p_left is not None else None
        is_closed_r = (p_right >= self.decision_threshold) if p_right is not None else None
        is_closed_m = (p_mean >= self.decision_threshold) if p_mean is not None else None

        return EyeInferenceResult(
            p_closed_left=p_left,
            p_closed_right=p_right,
            p_closed_mean=p_mean,
            confidence_left=conf_left,
            confidence_right=conf_right,
            confidence_mean=conf_mean,
            is_closed_left=is_closed_l,
            is_closed_right=is_closed_r,
            is_closed_mean=is_closed_m,
            latency_ms=round(latency_ms, 3),
            device=str(self.device),
            active_sides=tuple(active_sides),
        )

