"""Class Imbalance Loss Functions for Eye-State Classification.

Implements Weighted Binary Cross-Entropy and Binary Focal Loss with logits
for numerically stable, robust training on severely imbalanced datasets (~95.8% open, 4.2% closed).
"""

from typing import Any, Dict, Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLossWithLogits(nn.Module):
    """Numerically stable Binary Focal Loss with raw logits.

    Formula:
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    where p_t is the model probability of the true label.

    Down-weights well-classified easy samples (e.g. clearly open eyes) and focuses
    gradients on hard ambiguous cases (e.g. squinting, shadows, glasses reflections).
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Args:
            logits: Predicted raw logits of shape (B, 1) or (B,).
            targets: Binary ground-truth labels (0.0 or 1.0) of matching shape.
        """
        logits = logits.view(-1)
        targets = targets.view(-1).float()

        # Standard BCE with logits per element
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        # Probabilities
        probs = torch.sigmoid(logits)
        p_t = targets * probs + (1.0 - targets) * (1.0 - probs)

        # Alpha weighting
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)

        # Modulating factor
        modulating_factor = (1.0 - p_t).clamp(min=0.0) ** self.gamma

        focal_loss = alpha_t * modulating_factor * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


def get_loss_function(
    loss_type: str = "weighted_bce",
    pos_weight: Optional[Union[float, torch.Tensor]] = None,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> nn.Module:
    """Factory function for instantiating imbalance-aware loss functions.

    Args:
        loss_type: 'weighted_bce', 'bce', or 'focal'.
        pos_weight: Positive class weight for Weighted BCE (e.g. N_open / N_closed = ~25.3).
        alpha: Alpha weighting for Focal Loss.
        gamma: Focusing parameter for Focal Loss.

    Returns:
        Instantiated nn.Module loss criterion.
    """
    loss_name = loss_type.lower().replace("-", "_")

    if loss_name in ("weighted_bce", "weighted_binary_cross_entropy"):
        if pos_weight is not None:
            if not isinstance(pos_weight, torch.Tensor):
                pos_weight = torch.tensor([float(pos_weight)], dtype=torch.float32)
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        return nn.BCEWithLogitsLoss()

    elif loss_name in ("focal", "binary_focal_loss", "focal_loss"):
        return BinaryFocalLossWithLogits(alpha=alpha, gamma=gamma)

    elif loss_name in ("bce", "binary_cross_entropy"):
        return nn.BCEWithLogitsLoss()

    else:
        raise ValueError(f"Unknown loss_type '{loss_type}'. Valid options: 'weighted_bce', 'focal', 'bce'.")

