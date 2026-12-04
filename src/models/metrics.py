"""Comprehensive Evaluation Metrics for Driver Eye-State Classification.

Pure NumPy implementation of binary classification metrics, ensuring deterministic,
high-performance evaluation with zero external dependencies (no scikit-learn required).
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Computes Area Under the Receiver Operating Characteristic Curve (ROC-AUC).

    Uses the exact Mann-Whitney U test / rank-sum formulation.
    Complexity: O(N log N) dominated by sorting.

    Args:
        y_true: Binary ground-truth array {0, 1}.
        y_score: Continuous prediction scores / probabilities in [0, 1].

    Returns:
        ROC-AUC score between 0.0 and 1.0 (or 0.5 if single class present).
    """
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(len(y_true) - n_pos)

    if n_pos == 0 or n_neg == 0:
        return 0.5

    # Sort descending by score
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)

    # Handle ties with average rank
    sorted_scores = y_score[order]
    unique_scores, inverse_indices, counts = np.unique(
        sorted_scores, return_inverse=True, return_counts=True
    )
    if len(unique_scores) < len(y_score):
        # Ties exist
        tie_ranks = np.bincount(inverse_indices, weights=np.arange(1, len(y_score) + 1)) / counts
        ranks = tie_ranks[inverse_indices][np.argsort(order)]

    pos_ranks_sum = np.sum(ranks[y_true == 1])
    u_stat = pos_ranks_sum - (n_pos * (n_pos + 1) / 2.0)
    roc_auc = u_stat / (n_pos * n_neg)
    return float(np.clip(roc_auc, 0.0, 1.0))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Computes Area Under the Precision-Recall Curve (PR-AUC / Average Precision).

    Essential for evaluation under heavy class imbalance (~4.2% minority class).

    Args:
        y_true: Binary ground-truth array {0, 1}.
        y_score: Continuous prediction scores / probabilities in [0, 1].

    Returns:
        PR-AUC score between 0.0 and 1.0.
    """
    y_true = np.asarray(y_true, dtype=np.int32).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()

    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.0

    # Sort descending
    desc_indices = np.argsort(-y_score, kind="mergesort")
    y_true_sorted = y_true[desc_indices]
    y_score_sorted = y_score[desc_indices]

    distinct_indices = np.where(np.diff(y_score_sorted))[0]
    threshold_idxs = np.concatenate([distinct_indices, [len(y_true_sorted) - 1]])

    tps = np.cumsum(y_true_sorted)[threshold_idxs]
    fps = (threshold_idxs + 1) - tps

    recalls = tps / n_pos
    precisions = tps / (tps + fps)

    # Prepend recall=0, precision=1
    recalls = np.concatenate([[0.0], recalls])
    precisions = np.concatenate([[1.0], precisions])

    # Trapezoidal integration
    pr_auc = np.sum((recalls[1:] - recalls[:-1]) * precisions[1:])
    return float(np.clip(pr_auc, 0.0, 1.0))


def compute_binary_metrics(
    y_true: Union[np.ndarray, List[int]],
    y_prob: Union[np.ndarray, List[float]],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Computes full evaluation suite for binary driver eye-state classification.

    Positive Class (1): Closed eye / Blink (Driver Risk Event)
    Negative Class (0): Open eye (Normal Driving State)

    Args:
        y_true: Binary labels (0 for open, 1 for closed).
        y_prob: Model predicted probabilities for closed eye in [0.0, 1.0].
        threshold: Operating decision threshold (default: 0.5).

    Returns:
        Dictionary containing comprehensive metrics:
            - accuracy
            - precision (closed)
            - recall / sensitivity (closed-eye detection rate)
            - specificity (open-eye true negative rate)
            - false_positive_rate (false blink alarms)
            - false_negative_rate (missed eye closures)
            - f1_score (closed)
            - roc_auc
            - pr_auc
            - confusion_matrix [[TN, FP], [FN, TP]]
            - per_class (breakdown for open and closed classes)
    """
    y_t = np.asarray(y_true, dtype=np.int32).ravel()
    y_p = np.asarray(y_prob, dtype=np.float64).ravel()

    if len(y_t) != len(y_p):
        raise ValueError(f"Length mismatch: y_true ({len(y_t)}) vs y_prob ({len(y_p)})")

    n_samples = len(y_t)
    if n_samples == 0:
        return {}

    # Discretize predictions at operating threshold
    y_pred = (y_p >= threshold).astype(np.int32)

    # Confusion matrix elements
    tp = int(np.sum((y_t == 1) & (y_pred == 1)))
    fp = int(np.sum((y_t == 0) & (y_pred == 1)))
    tn = int(np.sum((y_t == 0) & (y_pred == 0)))
    fn = int(np.sum((y_t == 1) & (y_pred == 0)))

    # Rates
    accuracy = (tp + tn) / n_samples
    precision_closed = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_closed = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (tn + fp) if (tn + fp) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

    f1_closed = (
        (2.0 * precision_closed * recall_closed) / (precision_closed + recall_closed)
        if (precision_closed + recall_closed) > 0
        else 0.0
    )

    # Open class metrics
    precision_open = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    recall_open = specificity
    f1_open = (
        (2.0 * precision_open * recall_open) / (precision_open + recall_open)
        if (precision_open + recall_open) > 0
        else 0.0
    )

    roc_auc = compute_roc_auc(y_t, y_p)
    pr_auc = compute_pr_auc(y_t, y_p)

    return {
        "threshold": float(threshold),
        "total_samples": n_samples,
        "accuracy": float(accuracy),
        "precision": float(precision_closed),
        "recall": float(recall_closed),
        "sensitivity": float(recall_closed),
        "specificity": float(specificity),
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "f1_score": float(f1_closed),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "per_class": {
            "closed": {
                "label_id": 1,
                "support": tp + fn,
                "precision": float(precision_closed),
                "recall": float(recall_closed),
                "f1_score": float(f1_closed),
            },
            "open": {
                "label_id": 0,
                "support": tn + fp,
                "precision": float(precision_open),
                "recall": float(recall_open),
                "f1_score": float(f1_open),
            },
        },
    }

