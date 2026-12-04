"""Unit tests for Eye-State CNN Architectures, Loss Functions, Metrics, and Pipeline Infrastructure.

Follows project guidelines: utilizes synthetic fixtures to ensure 100% deterministic,
offline execution with zero physical dataset dependencies.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.models.eye_state_classifier import (
    DriveEyeNet,
    MobileEyeNet,
    export_to_torchscript,
    get_eye_state_model,
)
from src.models.losses import BinaryFocalLossWithLogits, get_loss_function
from src.models.metrics import (
    compute_binary_metrics,
    compute_pr_auc,
    compute_roc_auc,
)
from src.models.trainer import CheckpointManager, set_seed


class TestEyeStateArchitectures(unittest.TestCase):
    """Verifies model construction, forward passes, parameter bounds, and tensor dimensions."""

    def test_drive_eye_net_forward_and_shapes(self):
        """DriveEyeNet maps (B, 3, 36, 60) to (B, 1) logits."""
        model = DriveEyeNet(dropout=0.3, num_classes=1)
        x = torch.randn(4, 3, 36, 60)
        out = model(x)
        self.assertEqual(out.shape, (4, 1))

        probs = model.predict_proba(x)
        self.assertEqual(probs.shape, (4, 1))
        self.assertTrue(torch.all(probs >= 0.0) and torch.all(probs <= 1.0))

    def test_drive_eye_net_parameter_count(self):
        """DriveEyeNet has ~104K parameters, suitable for fast CPU inference."""
        model = DriveEyeNet()
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.assertGreater(n_params, 50_000)
        self.assertLess(n_params, 150_000)

    def test_mobile_eye_net_forward_and_shapes(self):
        """MobileEyeNet baseline maps (B, 3, 36, 60) to (B, 1) logits."""
        model = MobileEyeNet(dropout=0.2, num_classes=1)
        x = torch.randn(4, 3, 36, 60)
        out = model(x)
        self.assertEqual(out.shape, (4, 1))

        probs = model.predict_proba(x)
        self.assertEqual(probs.shape, (4, 1))
        self.assertTrue(torch.all(probs >= 0.0) and torch.all(probs <= 1.0))

    def test_model_factory(self):
        """Factory function correctly instantiates architectures by name."""
        m1 = get_eye_state_model("drive_eye_net")
        self.assertIsInstance(m1, DriveEyeNet)

        m2 = get_eye_state_model("mobile_eye_net")
        self.assertIsInstance(m2, MobileEyeNet)

        with self.assertRaises(ValueError):
            get_eye_state_model("unsupported_cnn")

    def test_torchscript_export(self):
        """Verifies model export to optimized TorchScript format."""
        model = DriveEyeNet()
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "test_model.pt"
            exported = export_to_torchscript(model, out_file)
            self.assertTrue(exported.is_file())

            # Load and execute traced model
            loaded = torch.jit.load(str(exported))
            dummy = torch.randn(1, 3, 36, 60)
            y = loaded(dummy)
            self.assertEqual(y.shape, (1, 1))


class TestLossFunctions(unittest.TestCase):
    """Verifies class-imbalanced loss functions (Weighted BCE and Focal Loss)."""

    def test_weighted_bce_loss_computation(self):
        """Weighted BCE scales positive class loss according to pos_weight."""
        pos_weight = torch.tensor([10.0])
        criterion = get_loss_function("weighted_bce", pos_weight=pos_weight)

        logits = torch.tensor([[0.0], [0.0]], requires_grad=True)
        # Target 1: closed (pos), Target 0: open (neg)
        targets = torch.tensor([[1.0], [0.0]])

        loss = criterion(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        # Positive sample gradient should be larger due to pos_weight
        self.assertGreater(abs(logits.grad[0].item()), abs(logits.grad[1].item()))

    def test_focal_loss_computation(self):
        """Binary Focal Loss computes finite loss and gradient."""
        criterion = get_loss_function("focal", alpha=0.75, gamma=2.0)
        logits = torch.tensor([[2.0], [-2.0]], requires_grad=True)
        targets = torch.tensor([[1.0], [0.0]])

        loss = criterion(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)


class TestEvaluationMetrics(unittest.TestCase):
    """Verifies pure NumPy binary classification metrics."""

    def test_perfect_predictions(self):
        """Perfect predictions yield 1.0 across accuracy, precision, recall, and AUCs."""
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9])

        metrics = compute_binary_metrics(y_true, y_prob, threshold=0.5)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["specificity"], 1.0)
        self.assertAlmostEqual(metrics["f1_score"], 1.0)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)
        self.assertAlmostEqual(metrics["pr_auc"], 1.0)
        self.assertEqual(metrics["confusion_matrix"]["tp"], 2)
        self.assertEqual(metrics["confusion_matrix"]["tn"], 2)
        self.assertEqual(metrics["confusion_matrix"]["fp"], 0)
        self.assertEqual(metrics["confusion_matrix"]["fn"], 0)

    def test_known_confusion_matrix(self):
        """Verifies exact rates under known synthetic errors."""
        # 10 samples: 2 positives, 8 negatives
        y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        # 1 TP (idx 0), 1 FN (idx 1), 7 TN, 1 FP (idx 2)
        y_prob = np.array([0.9, 0.2, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])

        metrics = compute_binary_metrics(y_true, y_prob, threshold=0.5)
        self.assertEqual(metrics["confusion_matrix"]["tp"], 1)
        self.assertEqual(metrics["confusion_matrix"]["fn"], 1)
        self.assertEqual(metrics["confusion_matrix"]["fp"], 1)
        self.assertEqual(metrics["confusion_matrix"]["tn"], 7)

        self.assertAlmostEqual(metrics["recall"], 0.5)  # 1/2
        self.assertAlmostEqual(metrics["precision"], 0.5)  # 1/2
        self.assertAlmostEqual(metrics["specificity"], 7 / 8)  # 7/8 = 0.875
        self.assertAlmostEqual(metrics["false_positive_rate"], 1 / 8)  # 1/8 = 0.125
        self.assertAlmostEqual(metrics["accuracy"], 8 / 10)  # 8/10 = 0.8

    def test_roc_and_pr_auc_bounds(self):
        """ROC-AUC and PR-AUC strictly reside within [0.0, 1.0]."""
        y_true = np.array([0, 1, 0, 1, 0, 0])
        y_score = np.array([0.2, 0.7, 0.3, 0.8, 0.1, 0.4])

        roc = compute_roc_auc(y_true, y_score)
        pr = compute_pr_auc(y_true, y_score)
        self.assertTrue(0.0 <= roc <= 1.0)
        self.assertTrue(0.0 <= pr <= 1.0)


class TestCheckpointManager(unittest.TestCase):
    """Verifies lean checkpoint management (saving, loading, best tracking)."""

    def test_checkpoint_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            mgr = CheckpointManager(checkpoint_dir=tmp_dir, monitor_metric="pr_auc")
            model = DriveEyeNet()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

            # Save epoch 1 (is_best=True)
            p1 = mgr.save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=1,
                metrics={"pr_auc": 0.85},
                is_best=True,
            )
            self.assertTrue((Path(tmp_dir) / "best_model.pt").is_file())
            self.assertTrue((Path(tmp_dir) / "latest_checkpoint.pt").is_file())

            # Load into fresh model
            fresh_model = DriveEyeNet()
            info = mgr.load_checkpoint(p1, fresh_model)
            self.assertEqual(info["epoch"], 1)
            self.assertEqual(info["metrics"]["pr_auc"], 0.85)

            # Check that weights match
            for p_orig, p_load in zip(model.parameters(), fresh_model.parameters()):
                self.assertTrue(torch.allclose(p_orig, p_load))


class TestReproducibility(unittest.TestCase):
    """Verifies that set_seed ensures deterministic weight initialization."""

    def test_deterministic_seeding(self):
        set_seed(12345)
        m1 = DriveEyeNet()
        w1 = list(m1.parameters())[0].clone()

        set_seed(12345)
        m2 = DriveEyeNet()
        w2 = list(m2.parameters())[0].clone()

        self.assertTrue(torch.allclose(w1, w2))


if __name__ == "__main__":
    unittest.main(verbosity=2)

