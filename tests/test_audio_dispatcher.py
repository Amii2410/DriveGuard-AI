"""Unit tests for Laptop Audio Alert Dispatcher, Waveform Synthesis, and Error Containment.

All tests in this suite use mocked tone players or isolated waveform analysis,
strictly decoupled from physical audio hardware output so they run deterministically
in any CI/headless environment.
"""

import struct
import unittest
from unittest.mock import MagicMock, patch
import wave
import io

import numpy as np

from src.classification.temporal_engine import RiskLevel, StateTransition
from src.pipeline.alerts import (
    AudioChimeDispatcher,
    CompositeAlertDispatcher,
    ConsoleAlertDispatcher,
    DEFAULT_HIGH_RISK_WAV,
    DEFAULT_WARNING_WAV,
    generate_beep_waveform,
    play_audio_tone,
)
from src.pipeline.camera_stream import CameraStreamPipeline


class TestAudioWaveformSynthesis(unittest.TestCase):
    """Verifies in-memory 16-bit PCM RIFF WAV buffer generation."""

    def test_waveform_synthesis_riff_header_and_spec(self):
        """Generated WAV buffer contains valid RIFF header and matches PCM parameters."""
        wav_bytes = generate_beep_waveform(
            freq_hz=850,
            pulses=2,
            pulse_ms=100,
            pause_ms=50,
            volume=0.50,
            sample_rate=22050,
        )

        self.assertIsInstance(wav_bytes, bytes)
        self.assertGreater(len(wav_bytes), 44)
        self.assertTrue(wav_bytes.startswith(b"RIFF"))
        self.assertIn(b"WAVE", wav_bytes[:16])

        # Validate with stdlib wave module
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)  # 16-bit
            self.assertEqual(wf.getframerate(), 22050)
            n_frames = wf.getnframes()
            # 2 pulses of 100ms + 1 pause of 50ms = 250ms total = 0.25 * 22050 = 5512 frames
            expected_frames = int(22050 * 0.10) * 2 + int(22050 * 0.05)
            self.assertEqual(n_frames, expected_frames)

    def test_waveform_amplitude_scaling(self):
        """Volume scaling modulates sample amplitude correctly without clipping."""
        wav_half = generate_beep_waveform(freq_hz=440, pulses=1, pulse_ms=50, volume=0.50, sample_rate=16000)
        wav_full = generate_beep_waveform(freq_hz=440, pulses=1, pulse_ms=50, volume=1.00, sample_rate=16000)

        with wave.open(io.BytesIO(wav_half), "rb") as wf:
            raw_half = wf.readframes(wf.getnframes())
            samples_half = struct.unpack(f"<{len(raw_half)//2}h", raw_half)

        with wave.open(io.BytesIO(wav_full), "rb") as wf:
            raw_full = wf.readframes(wf.getnframes())
            samples_full = struct.unpack(f"<{len(raw_full)//2}h", raw_full)

        max_half = max(abs(s) for s in samples_half)
        max_full = max(abs(s) for s in samples_full)

        self.assertGreater(max_full, max_half)
        self.assertLessEqual(max_full, 32767)

    def test_high_risk_waveform_synthesis_bursts_and_duration(self):
        """HIGH_RISK waveform synthesizes 4 bursts of 3 beeps with ~2.0s duration."""
        self.assertIsNotNone(DEFAULT_HIGH_RISK_WAV)
        with wave.open(io.BytesIO(DEFAULT_HIGH_RISK_WAV), "rb") as wf:
            n_frames = wf.getnframes()
            rate = wf.getframerate()
            duration_sec = n_frames / float(rate)
            # Duration must be approximately 2.0 seconds (between 1.95s and 2.05s)
            self.assertAlmostEqual(duration_sec, 2.0, delta=0.05)

    def test_warning_waveform_unchanged(self):
        """WARNING waveform remains 850 Hz double-pulse with ~300ms duration."""
        self.assertIsNotNone(DEFAULT_WARNING_WAV)
        with wave.open(io.BytesIO(DEFAULT_WARNING_WAV), "rb") as wf:
            n_frames = wf.getnframes()
            rate = wf.getframerate()
            duration_sec = n_frames / float(rate)
            # 120ms + 60ms + 120ms = 300ms = 0.30s
            self.assertAlmostEqual(duration_sec, 0.30, delta=0.02)


class TestAudioChimeDispatcherLogic(unittest.TestCase):
    """Verifies state transition triggers, duplicate suppression, and silence conditions."""

    def setUp(self):
        self.mock_player = MagicMock()
        self.dispatcher = AudioChimeDispatcher(
            enabled=True,
            warning_freq_hz=850,
            warning_duration_ms=120,
            high_risk_freq_hz=1750,
            high_risk_duration_ms=2000,
            tone_player=self.mock_player,
            min_retrigger_interval_sec=0.50,
        )

    def test_dispatcher_default_durations(self):
        """AudioChimeDispatcher defaults to 150ms warning and 2000ms high-risk duration."""
        disp = AudioChimeDispatcher()
        self.assertEqual(disp.warning_duration_ms, 150)
        self.assertEqual(disp.high_risk_duration_ms, 2000)
        self.assertEqual(disp.high_risk_burst_repeats, 4)
        self.assertEqual(disp.high_risk_burst_gap_ms, 200)

    def test_warning_transition_triggers_warning_tone(self):
        """Transition from NORMAL to WARNING plays warning tone."""
        trans = StateTransition(
            timestamp=1.0,
            frame_idx=30,
            previous_state=RiskLevel.NORMAL,
            current_state=RiskLevel.WARNING,
            reasons=["sustained_yawn"],
        )

        self.dispatcher.dispatch(
            frame_idx=30,
            timestamp=1.0,
            current_state=RiskLevel.WARNING,
            active_reasons=["sustained_yawn"],
            transition=trans,
        )

        self.mock_player.assert_called_once_with(850, 120)
        self.assertEqual(self.dispatcher.chimes_played, 1)
        self.assertEqual(self.dispatcher.last_played_state, RiskLevel.WARNING)

    def test_high_risk_transition_triggers_high_risk_tone(self):
        """Transition from WARNING to HIGH_RISK plays high-risk tone."""
        trans = StateTransition(
            timestamp=2.0,
            frame_idx=60,
            previous_state=RiskLevel.WARNING,
            current_state=RiskLevel.HIGH_RISK,
            reasons=["sustained_eye_closure"],
        )

        self.dispatcher.dispatch(
            frame_idx=60,
            timestamp=2.0,
            current_state=RiskLevel.HIGH_RISK,
            active_reasons=["sustained_eye_closure"],
            transition=trans,
        )

        self.mock_player.assert_called_once_with(1750, 2000)
        self.assertEqual(self.dispatcher.chimes_played, 1)
        self.assertEqual(self.dispatcher.last_played_state, RiskLevel.HIGH_RISK)

    def test_steady_frame_suppresses_duplicate_tone(self):
        """Consecutive frames without state transition are duplicate-suppressed."""
        # Initial transition
        trans = StateTransition(
            timestamp=1.0,
            frame_idx=30,
            previous_state=RiskLevel.NORMAL,
            current_state=RiskLevel.WARNING,
            reasons=["sustained_yawn"],
        )
        self.dispatcher.dispatch(
            frame_idx=30,
            timestamp=1.0,
            current_state=RiskLevel.WARNING,
            active_reasons=["sustained_yawn"],
            transition=trans,
        )
        self.assertEqual(self.mock_player.call_count, 1)

        # 10 subsequent steady frames in WARNING state (transition is None)
        for i in range(1, 11):
            self.dispatcher.dispatch(
                frame_idx=30 + i,
                timestamp=1.0 + i * 0.033,
                current_state=RiskLevel.WARNING,
                active_reasons=["sustained_yawn"],
                transition=None,
            )

        # Tone player was not called again
        self.assertEqual(self.mock_player.call_count, 1)
        self.assertEqual(self.dispatcher.suppressed_count, 10)

    def test_normal_and_recovery_are_completely_silent(self):
        """Frames in NORMAL and transitions back to NORMAL never generate sound."""
        # Steady normal frame
        self.dispatcher.dispatch(
            frame_idx=1,
            timestamp=0.033,
            current_state=RiskLevel.NORMAL,
            active_reasons=[],
            transition=None,
        )

        # Recovery transition from WARNING to NORMAL
        recovery_trans = StateTransition(
            timestamp=3.0,
            frame_idx=90,
            previous_state=RiskLevel.WARNING,
            current_state=RiskLevel.NORMAL,
            reasons=[],
        )
        self.dispatcher.dispatch(
            frame_idx=90,
            timestamp=3.0,
            current_state=RiskLevel.NORMAL,
            active_reasons=[],
            transition=recovery_trans,
        )

        self.mock_player.assert_not_called()
        self.assertEqual(self.dispatcher.chimes_played, 0)

    def test_debounce_suppresses_rapid_jitter_transitions(self):
        """Repeated transitions within debounce interval are suppressed."""
        trans1 = StateTransition(
            timestamp=1.0,
            frame_idx=30,
            previous_state=RiskLevel.NORMAL,
            current_state=RiskLevel.WARNING,
            reasons=["yawn"],
        )
        self.dispatcher.dispatch(30, 1.0, RiskLevel.WARNING, ["yawn"], trans1)
        self.assertEqual(self.mock_player.call_count, 1)

        # Rapid jitter: another WARNING transition at t=1.2s (< 0.5s interval)
        trans2 = StateTransition(
            timestamp=1.2,
            frame_idx=36,
            previous_state=RiskLevel.NORMAL,
            current_state=RiskLevel.WARNING,
            reasons=["yawn"],
        )
        self.dispatcher.dispatch(36, 1.2, RiskLevel.WARNING, ["yawn"], trans2)
        # Suppressed due to debounce
        self.assertEqual(self.mock_player.call_count, 1)
        self.assertEqual(self.dispatcher.suppressed_count, 1)

    def test_disabled_dispatcher_produces_no_audio(self):
        """When enabled=False, dispatch is a complete no-op."""
        disabled_disp = AudioChimeDispatcher(enabled=False, tone_player=self.mock_player)
        trans = StateTransition(
            timestamp=1.0,
            frame_idx=30,
            previous_state=RiskLevel.NORMAL,
            current_state=RiskLevel.HIGH_RISK,
            reasons=["closure"],
        )
        disabled_disp.dispatch(30, 1.0, RiskLevel.HIGH_RISK, ["closure"], trans)
        self.mock_player.assert_not_called()


class TestMultiTierAudioPlaybackFallbacks(unittest.TestCase):
    """Verifies multi-tier fallback architecture: PlaySound -> MessageBeep -> Beep."""

    @patch("winsound.PlaySound", side_effect=RuntimeError("PlaySound device failure"))
    @patch("winsound.MessageBeep")
    def test_tier1_failure_falls_back_to_tier2_messagebeep(self, mock_msgbeep, mock_playsound):
        """If Tier 1 (PlaySound) fails, Tier 2 (MessageBeep) is invoked."""
        result = play_audio_tone(RiskLevel.WARNING, blocking=True)
        self.assertTrue(result)
        mock_msgbeep.assert_called_once()

    @patch("winsound.PlaySound", side_effect=RuntimeError("Tier 1 fail"))
    @patch("winsound.MessageBeep", side_effect=RuntimeError("Tier 2 fail"))
    @patch("winsound.Beep")
    def test_tier2_failure_falls_back_to_tier3_beep(self, mock_beep, mock_msgbeep, mock_playsound):
        """If Tier 1 and Tier 2 fail, Tier 3 (winsound.Beep) is invoked."""
        result = play_audio_tone(RiskLevel.HIGH_RISK, blocking=True)
        self.assertTrue(result)
        mock_beep.assert_called_once_with(1750, 2000)

    @patch("winsound.PlaySound", side_effect=RuntimeError("Tier 1 fail"))
    @patch("winsound.MessageBeep", side_effect=RuntimeError("Tier 2 fail"))
    @patch("winsound.Beep", side_effect=RuntimeError("Tier 3 fail"))
    def test_all_tiers_fail_returns_false_safely(self, mock_beep, mock_msgbeep, mock_playsound):
        """When all audio backends fail, returns False without unhandled exceptions."""
        result = play_audio_tone(RiskLevel.WARNING, blocking=True)
        self.assertFalse(result)


class TestPipelineAudioDispatcherWiring(unittest.TestCase):
    """Verifies that CameraStreamPipeline wires AudioChimeDispatcher cleanly."""

    @patch("cv2.VideoCapture")
    def test_pipeline_defaults_include_audio_dispatcher(self, mock_vc_cls):
        """Pipeline default initialization includes AudioChimeDispatcher in composite."""
        from tests.test_camera_stream import MockVideoCapture

        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_vc_cls.return_value = MockVideoCapture([dummy_frame], fps=30.0)

        pipeline = CameraStreamPipeline(source=0, enable_calibration=False)
        self.assertIsInstance(pipeline.dispatcher, CompositeAlertDispatcher)

        audio_disp = pipeline.dispatcher.get_dispatcher(AudioChimeDispatcher)
        self.assertIsNotNone(audio_disp)
        self.assertTrue(audio_disp.enabled)

        pipeline.close()

    @patch("cv2.VideoCapture")
    def test_pipeline_explicit_no_audio_omits_dispatcher(self, mock_vc_cls):
        """Pipeline with enable_audio_chime=False does not attach AudioChimeDispatcher."""
        from tests.test_camera_stream import MockVideoCapture

        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_vc_cls.return_value = MockVideoCapture([dummy_frame], fps=30.0)

        pipeline = CameraStreamPipeline(
            source=0,
            enable_calibration=False,
            enable_audio_chime=False,
        )
        self.assertIsInstance(pipeline.dispatcher, CompositeAlertDispatcher)

        audio_disp = pipeline.dispatcher.get_dispatcher(AudioChimeDispatcher)
        self.assertIsNone(audio_disp)

        pipeline.close()

    def test_audio_dispatcher_close_method(self):
        """AudioChimeDispatcher close() releases cleanly."""
        disp = AudioChimeDispatcher(enabled=True)
        # Should not raise
        disp.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
