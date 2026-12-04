"""Deterministic unit test suite for TemporalRiskEngine.

Verifies:
- Physiological blinks vs. sustained eye closure (microsleep)
- Yawning vs. conversational speech (talking)
- Head pose deviation thresholds (Pitch, Yaw) and multi-tier alerting
- Missing face handling and tracking loss duration rules
- Irregular frame intervals and timestamp jitter
- Sliding window boundaries and PERCLOS computation
- Deterministic risk state transitions and audit logging
- Configuration loading from configs/default_config.yaml
"""

from pathlib import Path
import unittest

from src.classification.temporal_engine import (
    PERCLOSResult,
    RiskLevel,
    StateTransition,
    TemporalEngineConfig,
    TemporalFrameResult,
    TemporalRiskEngine,
    TriggerReason,
)


class TestBlinksVsSustainedClosure(unittest.TestCase):
    """Verifies discrimination between brief physiological blinks and dangerous sustained eye closure."""

    def setUp(self):
        self.config = TemporalEngineConfig(
            ear_threshold=0.25,
            sustained_closure_sec=0.50,
            blink_min_duration_sec=0.08,
            blink_max_duration_sec=0.40,
            perclos_window_sec=10.0,
            perclos_warning_threshold=0.50,  # Elevated so PERCLOS doesn't mask single-event tests
            perclos_high_risk_threshold=0.80,
        )
        self.engine = TemporalRiskEngine(self.config)

    def test_normal_physiological_blink(self):
        """A 150ms eye closure must increment blink count and never trigger sustained closure or HIGH_RISK."""
        fps = 30.0
        dt = 1.0 / fps

        # 1. Alert baseline: eyes open (0.0s to 1.0s, 30 frames)
        for i in range(30):
            res = self.engine.process_measurement(
                frame_idx=i,
                timestamp=i * dt,
                face_detected=True,
                ear_mean=0.35,
                mar=0.10,
            )
            self.assertEqual(res.risk_level, RiskLevel.NORMAL)

        # 2. Eye closure: 5 frames at 30fps (~167ms, normal blink duration)
        start_frame = 30
        for i in range(5):
            idx = start_frame + i
            res = self.engine.process_measurement(
                frame_idx=idx,
                timestamp=idx * dt,
                face_detected=True,
                ear_mean=0.10,
                mar=0.10,
            )
            self.assertTrue(res.is_blinking)
            self.assertEqual(res.risk_level, RiskLevel.NORMAL)
            self.assertNotIn(TriggerReason.SUSTAINED_EYE_CLOSURE, res.active_reasons)

        # 3. Eyes reopen: blink completes
        reopen_idx = start_frame + 5
        res = self.engine.process_measurement(
            frame_idx=reopen_idx,
            timestamp=reopen_idx * dt,
            face_detected=True,
            ear_mean=0.35,
            mar=0.10,
        )
        self.assertFalse(res.is_blinking)
        self.assertEqual(res.blink_count, 1)
        self.assertEqual(res.risk_level, RiskLevel.NORMAL)

    def test_sustained_eye_closure_triggers_high_risk(self):
        """Eyes closed for >= 0.50s must transition immediately to HIGH_RISK with SUSTAINED_EYE_CLOSURE."""
        fps = 30.0
        dt = 1.0 / fps

        # Alert for 1s
        for i in range(30):
            self.engine.process_measurement(i, i * dt, True, ear_mean=0.35)

        # Eyes close starting at t = 1.0s
        # 15 frames = 0.50s
        for i in range(16):
            idx = 30 + i
            t = idx * dt
            res = self.engine.process_measurement(idx, t, True, ear_mean=0.12)
            closure_dur = t - 1.0

            if closure_dur < 0.50:
                self.assertNotIn(TriggerReason.SUSTAINED_EYE_CLOSURE, res.active_reasons)
                self.assertEqual(res.risk_level, RiskLevel.NORMAL)
            else:
                self.assertIn(TriggerReason.SUSTAINED_EYE_CLOSURE, res.active_reasons)
                self.assertEqual(res.risk_level, RiskLevel.HIGH_RISK)

        # Verify transition was recorded
        transitions = self.engine.get_transitions()
        self.assertEqual(len(transitions), 1)
        self.assertEqual(transitions[0].previous_state, RiskLevel.NORMAL)
        self.assertEqual(transitions[0].current_state, RiskLevel.HIGH_RISK)
        self.assertIn("sustained_eye_closure", transitions[0].reasons)

        # Driver wakes up and reopens eyes
        recovery_idx = 46
        res = self.engine.process_measurement(recovery_idx, recovery_idx * dt, True, ear_mean=0.36)
        self.assertEqual(res.risk_level, RiskLevel.NORMAL)
        self.assertEqual(len(self.engine.get_transitions()), 2)
        self.assertEqual(self.engine.get_transitions()[-1].current_state, RiskLevel.NORMAL)

    def test_micro_closure_too_short_not_counted_as_blink(self):
        """An eye closure shorter than blink_min_duration_sec (e.g. 33ms) is not counted as full blink."""
        fps = 30.0
        dt = 1.0 / fps

        # 1 frame dip: 33ms (< 80ms)
        self.engine.process_measurement(0, 0.0, True, ear_mean=0.35)
        self.engine.process_measurement(1, 1 * dt, True, ear_mean=0.10)
        res = self.engine.process_measurement(2, 2 * dt, True, ear_mean=0.35)

        self.assertEqual(res.blink_count, 0)
        self.assertEqual(res.risk_level, RiskLevel.NORMAL)


class TestYawningVsTalking(unittest.TestCase):
    """Verifies that conversation/speech does not falsely trigger yawn alerts while real yawning does."""

    def setUp(self):
        self.config = TemporalEngineConfig(
            mar_threshold=0.60,
            yawn_duration_sec=0.667,  # 20 frames at 30fps
        )
        self.engine = TemporalRiskEngine(self.config)

    def test_talking_fluctuating_mar_does_not_trigger_yawn(self):
        """Conversational speech with brief intermittent mouth opening must NEVER trigger YAWNING."""
        fps = 30.0
        dt = 1.0 / fps

        # Simulate 60 frames (2.0s) of talking: MAR spikes to 0.65 for 3 frames (100ms), then drops
        mar_sequence = [0.20, 0.35, 0.65, 0.65, 0.62, 0.25, 0.15, 0.30] * 8

        for idx, mar in enumerate(mar_sequence):
            res = self.engine.process_measurement(
                frame_idx=idx,
                timestamp=idx * dt,
                face_detected=True,
                ear_mean=0.35,
                mar=mar,
            )
            self.assertFalse(res.is_yawning)
            self.assertNotIn(TriggerReason.YAWNING, res.active_reasons)
            self.assertEqual(res.risk_level, RiskLevel.NORMAL)

        self.assertEqual(len(self.engine.get_transitions()), 0)

    def test_sustained_yawning_triggers_warning(self):
        """Mouth opening continuously >= 0.60 for >= 0.667s must trigger WARNING with YAWNING reason."""
        fps = 30.0
        dt = 1.0 / fps

        # Alert for 1s
        for i in range(30):
            self.engine.process_measurement(i, i * dt, True, ear_mean=0.35, mar=0.10)

        # Yawn begins at t = 1.0s (frame 30)
        for i in range(25):  # 25 frames = 0.833s
            idx = 30 + i
            t = idx * dt
            res = self.engine.process_measurement(idx, t, True, ear_mean=0.35, mar=0.80)
            yawn_dur = t - 1.0

            if yawn_dur < 0.667:
                self.assertFalse(res.is_yawning)
                self.assertNotIn(TriggerReason.YAWNING, res.active_reasons)
                self.assertEqual(res.risk_level, RiskLevel.NORMAL)
            else:
                self.assertTrue(res.is_yawning)
                self.assertIn(TriggerReason.YAWNING, res.active_reasons)
                self.assertEqual(res.risk_level, RiskLevel.WARNING)

        # Verify transition
        transitions = self.engine.get_transitions()
        self.assertEqual(len(transitions), 1)
        self.assertEqual(transitions[0].current_state, RiskLevel.WARNING)
        self.assertIn("yawning", transitions[0].reasons)


class TestHeadPoseThresholds(unittest.TestCase):
    """Verifies multi-tier distraction alerting for horizontal and vertical head gaze deviation."""

    def setUp(self):
        self.config = TemporalEngineConfig(
            yaw_threshold_deg=30.0,
            pitch_threshold_deg=25.0,
            head_deviation_warning_sec=0.50,
            head_deviation_high_risk_sec=1.00,
        )
        self.engine = TemporalRiskEngine(self.config)

    def test_forward_facing_normal(self):
        """Small normal head movement within bounds stays NORMAL."""
        res = self.engine.process_measurement(0, 0.0, True, ear_mean=0.35, mar=0.10, yaw=10.0, pitch=-8.0)
        self.assertEqual(res.risk_level, RiskLevel.NORMAL)
        self.assertFalse(res.is_head_deviated)

    def test_prolonged_horizontal_yaw_deviation(self):
        """Looking right (yaw=35 deg): WARNING at 0.50s, HIGH_RISK at 1.00s."""
        fps = 30.0
        dt = 1.0 / fps

        # Driver turns head right (yaw=35.0) starting at t=0
        for i in range(35):  # 35 frames = 1.167s
            t = i * dt
            res = self.engine.process_measurement(i, t, True, ear_mean=0.35, mar=0.10, yaw=35.0, pitch=0.0)

            if t < 0.50:
                self.assertEqual(res.risk_level, RiskLevel.NORMAL)
            elif 0.50 <= t < 1.00:
                self.assertEqual(res.risk_level, RiskLevel.WARNING)
                self.assertIn(TriggerReason.HEAD_DEVIATION_WARNING, res.active_reasons)
            else:
                self.assertEqual(res.risk_level, RiskLevel.HIGH_RISK)
                self.assertIn(TriggerReason.PROLONGED_HEAD_DEVIATION, res.active_reasons)

        # Return to forward gaze
        res = self.engine.process_measurement(35, 35 * dt, True, ear_mean=0.35, mar=0.10, yaw=0.0, pitch=0.0)
        self.assertEqual(res.risk_level, RiskLevel.NORMAL)

    def test_pitch_deviation_phone_use_downward(self):
        """Looking down (pitch=28 deg): HIGH_RISK after 1.0s."""
        fps = 30.0
        dt = 1.0 / fps

        for i in range(35):
            t = i * dt
            res = self.engine.process_measurement(i, t, True, ear_mean=0.35, mar=0.10, yaw=0.0, pitch=28.0)
            if t >= 1.00:
                self.assertEqual(res.risk_level, RiskLevel.HIGH_RISK)
                self.assertIn(TriggerReason.PROLONGED_HEAD_DEVIATION, res.active_reasons)


class TestMissingDataAndTrackingLoss(unittest.TestCase):
    """Verifies safe handling of missing faces, occlusions, and recovery."""

    def setUp(self):
        self.config = TemporalEngineConfig(
            face_lost_warning_sec=1.50,
            face_lost_high_risk_sec=3.00,
        )
        self.engine = TemporalRiskEngine(self.config)

    def test_brief_missing_face_does_not_alert(self):
        """A brief 0.5s face loss (e.g. hand scratch) stays NORMAL."""
        fps = 10.0
        dt = 0.10

        for i in range(5):  # 0.5s
            res = self.engine.process_measurement(i, i * dt, face_detected=False)
            self.assertEqual(res.risk_level, RiskLevel.NORMAL)
            self.assertAlmostEqual(res.face_lost_duration_sec, i * dt, places=3)

    def test_face_lost_warning_then_high_risk(self):
        """Face missing for >= 1.5s triggers WARNING; >= 3.0s triggers HIGH_RISK."""
        dt = 0.25  # 4 fps

        for i in range(15):  # 0.0s to 3.5s
            t = i * dt
            res = self.engine.process_measurement(i, t, face_detected=False)

            if t < 1.50:
                self.assertEqual(res.risk_level, RiskLevel.NORMAL)
            elif 1.50 <= t < 3.00:
                self.assertEqual(res.risk_level, RiskLevel.WARNING)
                self.assertIn(TriggerReason.FACE_LOST_WARNING, res.active_reasons)
            else:
                self.assertEqual(res.risk_level, RiskLevel.HIGH_RISK)
                self.assertIn(TriggerReason.FACE_LOST_HIGH_RISK, res.active_reasons)

        # Face re-enters
        res = self.engine.process_measurement(15, 3.75, face_detected=True, ear_mean=0.35)
        self.assertEqual(res.risk_level, RiskLevel.NORMAL)
        self.assertEqual(res.face_lost_duration_sec, 0.0)


class TestIrregularTimestamps(unittest.TestCase):
    """Verifies that irregular frame intervals, delays, and out-of-order timestamps are handled gracefully."""

    def setUp(self):
        self.engine = TemporalRiskEngine()

    def test_irregular_jittered_timestamps(self):
        """Timestamps with variable intervals (e.g. 15ms, 45ms, 80ms) calculate durations accurately."""
        # Non-uniform timestamps
        ts_list = [0.00, 0.02, 0.07, 0.15, 0.30, 0.52]

        for idx, t in enumerate(ts_list):
            res = self.engine.process_measurement(idx, t, True, ear_mean=0.10)
            self.assertAlmostEqual(res.eye_closed_duration_sec, t, places=3)

        # At t=0.52s, closure duration is 0.52s >= 0.50s threshold -> HIGH_RISK
        self.assertEqual(res.risk_level, RiskLevel.HIGH_RISK)

    def test_non_monotonic_timestamp_handled_safely(self):
        """Negative delta / out-of-order timestamp does not crash or corrupt duration."""
        self.engine.process_measurement(0, 1.0, True, ear_mean=0.35)
        # Jitter back in time
        res = self.engine.process_measurement(1, 0.8, True, ear_mean=0.35)
        self.assertEqual(res.risk_level, RiskLevel.NORMAL)
        self.assertGreaterEqual(res.timestamp, 1.0)


class TestPERCLOSSlidingWindow(unittest.TestCase):
    """Verifies PERCLOS sliding window calculation and documented caveats."""

    def setUp(self):
        self.config = TemporalEngineConfig(
            ear_threshold=0.25,
            perclos_window_sec=5.0,  # 5-second window
            perclos_warning_threshold=0.20,
            perclos_high_risk_threshold=0.40,
            perclos_min_valid_samples=5,
        )
        self.engine = TemporalRiskEngine(self.config)

    def test_perclos_insufficient_samples(self):
        """If fewer than min_valid_samples exist, PERCLOS is invalid."""
        self.engine.process_measurement(0, 0.0, True, ear_mean=0.10)
        self.engine.process_measurement(1, 0.5, True, ear_mean=0.10)

        p_res = self.engine.compute_perclos(0.5)
        self.assertFalse(p_res.is_valid)
        self.assertIsNone(p_res.perclos)
        self.assertIn("surrogate", p_res.disclaimer.lower())

    def test_perclos_calculation_and_tier_triggering(self):
        """10 samples over 5s: 3 closed (30%) triggers WARNING; 5 closed (50%) triggers HIGH_RISK."""
        # 10 samples: 7 open, 3 closed -> 3/10 = 0.30 (>= 0.20 warning, < 0.40 high risk)
        ear_vals = [0.35, 0.35, 0.10, 0.35, 0.10, 0.35, 0.35, 0.10, 0.35, 0.35]
        for idx, ear in enumerate(ear_vals):
            t = idx * 0.5  # 0.0s to 4.5s
            res = self.engine.process_measurement(idx, t, True, ear_mean=ear)

        p_res = res.perclos
        self.assertTrue(p_res.is_valid)
        self.assertEqual(p_res.total_samples, 10)
        self.assertEqual(p_res.valid_samples, 10)
        self.assertEqual(p_res.closed_samples, 3)
        self.assertEqual(p_res.perclos, 0.30)
        self.assertEqual(res.risk_level, RiskLevel.WARNING)
        self.assertIn(TriggerReason.ELEVATED_PERCLOS, res.active_reasons)

    def test_sliding_window_purges_old_samples(self):
        """Samples older than window duration fall out of PERCLOS accumulation."""
        # Add 5 closed-eye samples from t=0.0s to t=2.0s
        for i in range(5):
            self.engine.process_measurement(i, i * 0.5, True, ear_mean=0.10)

        # Add 5 open-eye samples from t=6.0s to t=8.0s (all > 5.0s after initial samples)
        for i in range(5):
            idx = 5 + i
            t = 6.0 + i * 0.5
            res = self.engine.process_measurement(idx, t, True, ear_mean=0.35)

        # Window at t=8.0s (covers [3.0s, 8.0s]): contains ONLY the 5 open-eye samples!
        p_res = self.engine.compute_perclos(8.0)
        self.assertTrue(p_res.is_valid)
        self.assertEqual(p_res.valid_samples, 5)
        self.assertEqual(p_res.closed_samples, 0)
        self.assertEqual(p_res.perclos, 0.0)


class TestConfigFromYAML(unittest.TestCase):
    """Verifies configuration loader maps configs/default_config.yaml without discrepancies."""

    def test_load_default_config_yaml(self):
        cfg = TemporalEngineConfig.from_yaml("configs/default_config.yaml")
        self.assertEqual(cfg.ear_threshold, 0.25)
        self.assertEqual(cfg.mar_threshold, 0.60)
        self.assertEqual(cfg.yaw_threshold_deg, 30.0)
        self.assertEqual(cfg.pitch_threshold_deg, 25.0)
        self.assertEqual(cfg.nominal_fps, 30.0)
        self.assertAlmostEqual(cfg.sustained_closure_sec, 0.50, places=2)
        self.assertAlmostEqual(cfg.yawn_duration_sec, 0.667, places=2)
        self.assertAlmostEqual(cfg.head_deviation_high_risk_sec, 1.00, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
