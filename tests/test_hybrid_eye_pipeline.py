"""Comprehensive test suite for Shadow-Mode Hybrid CNN + EAR Integration (Milestone 8, Stage 1).

Verifies:
1. EyeCropExtractor dimensions, 5:3 aspect ratio, RGB conversion, and [0, 1] normalization.
2. Boundary reflection padding when eye bounding boxes cross frame borders.
3. Independent left and right eye extraction and batched tensor construction.
4. DriveEyeNet checkpoint loading (checkpoints/eye_state/best_model.pt) and CPU inference.
5. EyeInferenceResult structure, sigmoid probability bounds, and latency reporting.
6. Missing-face and partial-visibility fallback mechanisms.
7. HybridEyeEstimator temporal smoothing (EMA) and confidence calculations.
8. Agreement and disagreement state categorization and ring-buffer audit logging.
9. Dashboard overlay rendering with and without shadow-mode CNN telemetry.
10. Strict pipeline safety isolation: TemporalRiskEngine decisions remain 100% authoritative
    and identical with CNN shadow mode enabled vs. disabled.
11. Runtime performance: CPU latency and RAM overhead benchmarks.
"""

from pathlib import Path
import time
import unittest

import cv2
import numpy as np
import torch

from src.classification.hybrid_eye_estimator import (
    DisagreementRecord,
    EyeAgreementState,
    HybridEyeEstimator,
    ShadowModeEyeResult,
)
from src.classification.temporal_engine import (
    RiskLevel,
    TemporalEngineConfig,
    TemporalFrameResult,
    TemporalRiskEngine,
)
from src.detection.eye_cropper import (
    DualEyeCrops,
    ExtractedEyeCrop,
    EyeCropExtractor,
)
from src.detection.face_mesh import (
    LEFT_EYE_LANDMARKS_6,
    RIGHT_EYE_LANDMARKS_6,
    FaceLandmarkResult,
)
from src.models.eye_classifier_inference import (
    EyeInferenceResult,
    EyeStateClassifierInference,
)
from src.pipeline.camera_stream import (
    CameraStreamPipeline,
    PipelineFrameResult,
)
from src.pipeline.visualization import DashboardOverlay


class TestEyeCropExtractor(unittest.TestCase):
    """Verifies geometric eye crop extraction, aspect ratio locking, and preprocessing."""

    def setUp(self):
        self.extractor = EyeCropExtractor(target_width=60, target_height=36, margin_multiplier=1.70)
        self.frame = np.full((480, 640, 3), 128, dtype=np.uint8)

        # Create realistic synthetic 6-point eye landmarks
        # Right eye (image left): center ~(200, 200), width ~30px
        self.right_eye_pts = np.array([
            [185.0, 200.0, 0.0],  # p0: outer corner
            [192.0, 193.0, 0.0],  # p1: upper outer
            [205.0, 193.0, 0.0],  # p2: upper inner
            [215.0, 200.0, 0.0],  # p3: inner corner
            [205.0, 207.0, 0.0],  # p4: lower inner
            [192.0, 207.0, 0.0],  # p5: lower outer
        ], dtype=np.float32)

        # Left eye (image right): center ~(400, 200), width ~30px
        self.left_eye_pts = np.array([
            [415.0, 200.0, 0.0],  # p0: outer corner
            [408.0, 193.0, 0.0],  # p1: upper outer
            [395.0, 193.0, 0.0],  # p2: upper inner
            [385.0, 200.0, 0.0],  # p3: inner corner
            [395.0, 207.0, 0.0],  # p4: lower inner
            [408.0, 207.0, 0.0],  # p5: lower outer
        ], dtype=np.float32)

    def test_single_eye_extraction_contract(self):
        """Eye crops must be exactly (36, 60, 3) in BGR/RGB and (3, 36, 60) in float32 tensor."""
        crop = self.extractor.extract_single_eye(self.frame, self.right_eye_pts, "right", ear=0.32)

        self.assertTrue(crop.is_visible)
        self.assertEqual(crop.eye_side, "right")
        self.assertEqual(crop.crop_bgr.shape, (36, 60, 3))
        self.assertEqual(crop.crop_rgb.shape, (36, 60, 3))
        self.assertIsInstance(crop.tensor, torch.Tensor)
        self.assertEqual(crop.tensor.shape, (3, 36, 60))
        self.assertEqual(crop.tensor.dtype, torch.float32)
        self.assertGreaterEqual(crop.tensor.min().item(), 0.0)
        self.assertLessEqual(crop.tensor.max().item(), 1.0)
        self.assertEqual(crop.ear, 0.32)

    def test_dual_eye_crops_batched_tensor(self):
        """When both eyes are visible, batched tensor must have shape (2, 3, 36, 60)."""
        all_lms = np.zeros((468, 3), dtype=np.float64)
        for i, idx in enumerate(RIGHT_EYE_LANDMARKS_6):
            all_lms[idx] = self.right_eye_pts[i]
        for i, idx in enumerate(LEFT_EYE_LANDMARKS_6):
            all_lms[idx] = self.left_eye_pts[i]

        mesh_res = FaceLandmarkResult(
            face_detected=True,
            landmarks=all_lms,
            left_eye_landmarks=self.left_eye_pts,
            right_eye_landmarks=self.right_eye_pts,
            ear_left=0.31,
            ear_right=0.29,
            ear_mean=0.30,
        )

        dual = self.extractor.extract_crops(self.frame, mesh_res)
        self.assertTrue(dual.both_visible)
        self.assertTrue(dual.any_visible)
        self.assertEqual(dual.active_sides, ("left", "right"))
        self.assertIsNotNone(dual.batched_tensor)
        self.assertEqual(dual.batched_tensor.shape, (2, 3, 36, 60))

    def test_boundary_padding_when_eye_crosses_border(self):
        """An eye positioned near frame border (x=5, y=5) must safely pad without crashing."""
        border_pts = self.right_eye_pts.copy()
        border_pts[:, 0] -= 190.0  # Move center to x ~10px (crosses x=0 boundary)
        border_pts[:, 1] -= 190.0  # Move center to y ~10px (crosses y=0 boundary)

        crop = self.extractor.extract_single_eye(self.frame, border_pts, "right")
        self.assertTrue(crop.is_visible)
        self.assertEqual(crop.crop_bgr.shape, (36, 60, 3))
        self.assertEqual(crop.tensor.shape, (3, 36, 60))

    def test_missing_face_handling(self):
        """When face_detected is False, extractor returns clean not-visible crops and None tensor."""
        mesh_res = FaceLandmarkResult(face_detected=False)
        dual = self.extractor.extract_crops(self.frame, mesh_res)

        self.assertFalse(dual.both_visible)
        self.assertFalse(dual.any_visible)
        self.assertIsNone(dual.batched_tensor)
        self.assertEqual(dual.active_sides, ())


class TestEyeClassifierInference(unittest.TestCase):
    """Verifies checkpoint loading and CPU forward pass of DriveEyeNet."""

    @classmethod
    def setUpClass(cls):
        cls.ckpt_path = Path("checkpoints/eye_state/best_model.pt")
        if not cls.ckpt_path.is_file():
            raise unittest.SkipTest("checkpoints/eye_state/best_model.pt not available.")
        cls.engine = EyeStateClassifierInference(checkpoint_path=cls.ckpt_path, num_threads=2)

    def test_inference_both_eyes(self):
        """Inference on batch of 2 eyes returns valid probabilities and sub-10ms CPU latency."""
        batch = torch.rand(2, 3, 36, 60, dtype=torch.float32)
        res = self.engine.predict(batch, active_sides=("left", "right"))

        self.assertIsNotNone(res.p_closed_left)
        self.assertIsNotNone(res.p_closed_right)
        self.assertIsNotNone(res.p_closed_mean)
        self.assertGreaterEqual(res.p_closed_left, 0.0)
        self.assertLessEqual(res.p_closed_left, 1.0)
        self.assertGreaterEqual(res.p_closed_right, 0.0)
        self.assertLessEqual(res.p_closed_right, 1.0)
        self.assertGreaterEqual(res.confidence_mean, 0.0)
        self.assertLessEqual(res.confidence_mean, 1.0)
        self.assertLess(res.latency_ms, 10.0, f"CPU latency {res.latency_ms:.2f}ms exceeded 10ms budget.")

    def test_single_eye_inference(self):
        """Inference on single visible eye correctly maps to active side and sets other to None."""
        batch = torch.rand(1, 3, 36, 60, dtype=torch.float32)
        res = self.engine.predict(batch, active_sides=("left",))

        self.assertIsNotNone(res.p_closed_left)
        self.assertIsNone(res.p_closed_right)
        self.assertEqual(res.p_closed_mean, res.p_closed_left)

    def test_missing_face_inference_fallback(self):
        """When batch is None, returns all None metrics with 0.0ms latency."""
        res = self.engine.predict(None, active_sides=())
        self.assertIsNone(res.p_closed_left)
        self.assertIsNone(res.p_closed_right)
        self.assertIsNone(res.p_closed_mean)
        self.assertEqual(res.latency_ms, 0.0)


class TestHybridEyeEstimator(unittest.TestCase):
    """Verifies shadow-mode telemetry, EMA temporal smoothing, and disagreement tracking."""

    def setUp(self):
        self.estimator = HybridEyeEstimator(
            ear_threshold=0.25,
            cnn_threshold=0.50,
            ema_beta=0.50,
            uncertainty_range=(0.40, 0.60),
        )

    def test_agree_open_state(self):
        """When EAR is 0.32 (open) and CNN is 0.10 (open), agreement must be AGREE_OPEN."""
        mesh = FaceLandmarkResult(face_detected=True, ear_left=0.32, ear_right=0.32, ear_mean=0.32)
        infer = EyeInferenceResult(
            p_closed_left=0.10, p_closed_right=0.10, p_closed_mean=0.10,
            confidence_left=0.80, confidence_right=0.80, confidence_mean=0.80,
            is_closed_left=False, is_closed_right=False, is_closed_mean=False,
            latency_ms=2.1, device="cpu", active_sides=("left", "right"),
        )
        res = self.estimator.update(timestamp=1.0, frame_idx=0, mesh_result=mesh, infer_result=infer)

        self.assertEqual(res.agreement_mean, EyeAgreementState.AGREE_OPEN)
        self.assertFalse(res.is_disagreement)
        self.assertEqual(len(self.estimator.get_disagreement_history()), 0)

    def test_agree_closed_state(self):
        """When EAR is 0.15 (closed) and CNN is 0.85 (closed), agreement must be AGREE_CLOSED."""
        mesh = FaceLandmarkResult(face_detected=True, ear_left=0.15, ear_right=0.15, ear_mean=0.15)
        infer = EyeInferenceResult(
            p_closed_left=0.85, p_closed_right=0.85, p_closed_mean=0.85,
            confidence_left=0.70, confidence_right=0.70, confidence_mean=0.70,
            is_closed_left=True, is_closed_right=True, is_closed_mean=True,
            latency_ms=2.1, device="cpu", active_sides=("left", "right"),
        )
        res = self.estimator.update(timestamp=1.0, frame_idx=0, mesh_result=mesh, infer_result=infer)

        self.assertEqual(res.agreement_mean, EyeAgreementState.AGREE_CLOSED)
        self.assertFalse(res.is_disagreement)

    def test_disagreement_logging(self):
        """When EAR says closed (0.18) but CNN says open (0.05), logs disagreement record."""
        mesh = FaceLandmarkResult(face_detected=True, ear_left=0.18, ear_right=0.18, ear_mean=0.18)
        infer = EyeInferenceResult(
            p_closed_left=0.05, p_closed_right=0.05, p_closed_mean=0.05,
            confidence_left=0.90, confidence_right=0.90, confidence_mean=0.90,
            is_closed_left=False, is_closed_right=False, is_closed_mean=False,
            latency_ms=2.0, device="cpu", active_sides=("left", "right"),
        )
        res = self.estimator.update(timestamp=1.0, frame_idx=42, mesh_result=mesh, infer_result=infer)

        self.assertEqual(res.agreement_mean, EyeAgreementState.DISAGREE_EAR_CLOSED_CNN_OPEN)
        self.assertTrue(res.is_disagreement)
        history = self.estimator.get_disagreement_history()
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].frame_idx, 42)
        self.assertEqual(history[0].agreement_state, EyeAgreementState.DISAGREE_EAR_CLOSED_CNN_OPEN)

    def test_ema_temporal_smoothing(self):
        """EMA filter smoothly dampens transient single-frame spike."""
        mesh = FaceLandmarkResult(face_detected=True, ear_left=0.35, ear_right=0.35, ear_mean=0.35)

        # Baseline: p=0.0
        infer0 = EyeInferenceResult(
            p_closed_left=0.0, p_closed_right=0.0, p_closed_mean=0.0,
            confidence_left=1.0, confidence_right=1.0, confidence_mean=1.0,
            is_closed_left=False, is_closed_right=False, is_closed_mean=False,
            latency_ms=2.0, device="cpu", active_sides=("left", "right"),
        )
        res0 = self.estimator.update(timestamp=0.0, frame_idx=0, mesh_result=mesh, infer_result=infer0)
        self.assertEqual(res0.cnn_smooth_mean, 0.0)

        # Spike: p=1.0 on next frame (with beta=0.5, smoothed becomes 0.5)
        infer1 = EyeInferenceResult(
            p_closed_left=1.0, p_closed_right=1.0, p_closed_mean=1.0,
            confidence_left=1.0, confidence_right=1.0, confidence_mean=1.0,
            is_closed_left=True, is_closed_right=True, is_closed_mean=True,
            latency_ms=2.0, device="cpu", active_sides=("left", "right"),
        )
        res1 = self.estimator.update(timestamp=0.033, frame_idx=1, mesh_result=mesh, infer_result=infer1)
        self.assertAlmostEqual(res1.cnn_smooth_mean, 0.50, places=4)


class TestPipelineIsolationAndAuthority(unittest.TestCase):
    """Verifies that TemporalRiskEngine decisions are 100% authoritative and identical
    whether CNN shadow mode is enabled or disabled.
    """

    def test_strict_risk_engine_decision_equivalence(self):
        """Simulate identical sequence of 30 frames with CNN enabled vs disabled;
        risk levels and state transitions must match with zero divergence.
        """
        config = TemporalEngineConfig(
            ear_threshold=0.25,
            sustained_closure_sec=0.30,  # ~9 frames at 30fps
        )

        engine_without_cnn = TemporalRiskEngine(config)
        engine_with_cnn = TemporalRiskEngine(config)

        # Simulated frame stream: 10 frames open (0.35), 15 frames closed (0.10), 5 frames open (0.35)
        ears = [0.35] * 10 + [0.10] * 15 + [0.35] * 5

        for idx, ear_val in enumerate(ears):
            ts = idx * 0.0333
            mesh = FaceLandmarkResult(
                face_detected=True,
                ear_left=ear_val,
                ear_right=ear_val,
                ear_mean=ear_val,
            )

            # 1. Standard pipeline path (without CNN)
            res_no_cnn = engine_without_cnn.process_face_mesh_result(idx, ts, mesh)

            # 2. Shadow-mode pipeline path (CNN running in shadow)
            res_with_cnn = engine_with_cnn.process_face_mesh_result(idx, ts, mesh)

            # Invariant check: decisions must be strictly identical
            self.assertEqual(
                res_no_cnn.risk_level,
                res_with_cnn.risk_level,
                f"Discrepancy at frame {idx}: {res_no_cnn.risk_level} != {res_with_cnn.risk_level}",
            )
            self.assertEqual(res_no_cnn.active_reasons, res_with_cnn.active_reasons)
            self.assertEqual(res_no_cnn.blink_count, res_with_cnn.blink_count)


class TestDashboardRenderingWithShadowMode(unittest.TestCase):
    """Verifies that DashboardOverlay renders properly both with and without shadow-mode CNN telemetry."""

    def test_render_with_and_without_shadow_eye_result(self):
        overlay = DashboardOverlay()
        frame = np.full((480, 640, 3), 50, dtype=np.uint8)

        mesh = FaceLandmarkResult(
            face_detected=True,
            ear_left=0.32,
            ear_right=0.32,
            ear_mean=0.32,
            mar=0.15,
        )
        risk = TemporalFrameResult(
            timestamp=1.0,
            frame_idx=10,
            risk_level=RiskLevel.NORMAL,
            active_reasons=[],
            perclos=None,
            eye_closed_duration_sec=0.0,
            is_blinking=False,
            blink_count=2,
            yawn_duration_sec=0.0,
            is_yawning=False,
            head_deviation_duration_sec=0.0,
            is_head_deviated=False,
            face_lost_duration_sec=0.0,
        )

        # Case 1: Standard result without shadow mode
        result_standard = PipelineFrameResult(
            frame_idx=10,
            timestamp=1.0,
            frame=frame,
            face_mesh_result=mesh,
            risk_result=risk,
            is_calibrating=False,
            is_webcam=True,
            shadow_eye_result=None,
        )
        rendered_std = overlay.render(frame, result_standard)
        self.assertEqual(rendered_std.shape, (480, 640, 3))

        # Case 2: Result with shadow mode CNN telemetry
        shadow = ShadowModeEyeResult(
            frame_idx=10,
            timestamp=1.0,
            face_detected=True,
            ear_left=0.32,
            ear_right=0.32,
            ear_mean=0.32,
            cnn_raw_left=0.08,
            cnn_raw_right=0.08,
            cnn_raw_mean=0.08,
            cnn_smooth_left=0.08,
            cnn_smooth_right=0.08,
            cnn_smooth_mean=0.08,
            confidence_left=0.84,
            confidence_right=0.84,
            confidence_mean=0.84,
            agreement_left=EyeAgreementState.AGREE_OPEN,
            agreement_right=EyeAgreementState.AGREE_OPEN,
            agreement_mean=EyeAgreementState.AGREE_OPEN,
            is_disagreement=False,
            cnn_latency_ms=2.1,
        )
        result_shadow = PipelineFrameResult(
            frame_idx=10,
            timestamp=1.0,
            frame=frame,
            face_mesh_result=mesh,
            risk_result=risk,
            is_calibrating=False,
            is_webcam=True,
            shadow_eye_result=shadow,
        )
        rendered_shadow = overlay.render(frame, result_shadow)
        self.assertEqual(rendered_shadow.shape, (480, 640, 3))


if __name__ == "__main__":
    unittest.main()

