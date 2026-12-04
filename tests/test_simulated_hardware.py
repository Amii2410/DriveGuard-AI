"""Unit test suite for Zero-Cost Simulated ESP32 Hardware and Audio Alerts (Milestone 5B).

Verifies:
- Protocol encoding/decoding and schema validation (NDJSON v1.0)
- RiskLevel to BuzzerMode deterministic mapping (NORMAL->OFF, WARNING->PULSE, HIGH_RISK->URGENT)
- Virtual ESP32 device buzzer patterns, duty cycles, frequencies, and recovery
- Simulated in-memory serial transport (bidirectional NDJSON, faults, lifecycle)
- Duplicate suppression (deduplication of redundant steady-state commands)
- Recovery handling (immediate transition to BUZZER OFF when risk normalizes)
- Defensive error containment on malformed serial lines and mock transport failures
- Audio alert and simulated hardware dispatcher co-existence in CompositeAlertDispatcher
- Graceful audio fallback when sound is unsupported without disrupting hardware simulation
- CameraStreamPipeline default simulation wiring and resource teardown
"""

import json
from pathlib import Path
import sys
from typing import List, Optional
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classification.temporal_engine import (
    RiskLevel,
    StateTransition,
    TriggerReason,
)
from src.hardware.protocol import (
    PROTOCOL_VERSION,
    BuzzerMode,
    CommandMessage,
    MessageType,
    ResponseMessage,
    map_risk_to_buzzer_mode,
)
from src.hardware.simulated_esp32 import (
    ACOUSTIC_PROFILES,
    BuzzerAcousticProfile,
    SimulatedESP32Device,
    SimulatedSerialTransport,
)
from src.pipeline.alerts import (
    AudioChimeDispatcher,
    CompositeAlertDispatcher,
    ConsoleAlertDispatcher,
    SimulatedESP32AlertDispatcher,
)
from src.pipeline.camera_stream import CameraStreamPipeline, PipelineFrameResult


class TestProtocolEncodingDecoding(unittest.TestCase):
    """Verifies NDJSON v1.0 schema encoding, parsing, validation, and error handling."""

    def test_command_message_roundtrip(self):
        """CommandMessage serializes to valid NDJSON and deserializes identically."""
        cmd = CommandMessage(
            msg_id=42,
            timestamp=12.3456,
            frame_idx=100,
            type=MessageType.STATE_UPDATE,
            risk_state=RiskLevel.HIGH_RISK,
            trigger_reasons=["sustained_eye_closure", "high_perclos"],
            buzzer_mode=BuzzerMode.URGENT_CONTINUOUS,
        )

        json_line = cmd.to_json_line()
        self.assertTrue(json_line.endswith("\n"))

        parsed_dict = json.loads(json_line.strip())
        self.assertEqual(parsed_dict["version"], "1.0")
        self.assertEqual(parsed_dict["msg_id"], 42)
        self.assertEqual(parsed_dict["risk_state"], "HIGH_RISK")
        self.assertEqual(parsed_dict["buzzer_mode"], "URGENT_CONTINUOUS")
        self.assertEqual(parsed_dict["trigger_reasons"], ["sustained_eye_closure", "high_perclos"])

        # Reconstruct from line
        reconstructed = CommandMessage.from_json_line(json_line)
        self.assertEqual(reconstructed.msg_id, cmd.msg_id)
        self.assertEqual(reconstructed.timestamp, round(cmd.timestamp, 4))
        self.assertEqual(reconstructed.frame_idx, cmd.frame_idx)
        self.assertEqual(reconstructed.type, MessageType.STATE_UPDATE)
        self.assertEqual(reconstructed.risk_state, RiskLevel.HIGH_RISK)
        self.assertEqual(reconstructed.trigger_reasons, ["sustained_eye_closure", "high_perclos"])
        self.assertEqual(reconstructed.buzzer_mode, BuzzerMode.URGENT_CONTINUOUS)

    def test_response_message_roundtrip(self):
        """ResponseMessage serializes to valid NDJSON and deserializes identically."""
        resp = ResponseMessage(
            version="1.0",
            ack_id=42,
            status="OK",
            buzzer_state=BuzzerMode.WARNING_PULSE,
            timestamp=12.35,
        )

        json_line = resp.to_json_line()
        self.assertTrue(json_line.endswith("\n"))

        reconstructed = ResponseMessage.from_json_line(json_line)
        self.assertEqual(reconstructed.ack_id, 42)
        self.assertEqual(reconstructed.status, "OK")
        self.assertEqual(reconstructed.buzzer_state, BuzzerMode.WARNING_PULSE)

    def test_map_risk_to_buzzer_mode(self):
        """Risk states map deterministically to specific hardware buzzer modes."""
        self.assertEqual(map_risk_to_buzzer_mode(RiskLevel.NORMAL), BuzzerMode.OFF)
        self.assertEqual(map_risk_to_buzzer_mode(RiskLevel.WARNING), BuzzerMode.WARNING_PULSE)
        self.assertEqual(map_risk_to_buzzer_mode(RiskLevel.HIGH_RISK), BuzzerMode.URGENT_CONTINUOUS)

    def test_malformed_json_raises_value_error(self):
        """Malformed or incomplete JSON strings raise ValueError during parsing."""
        with self.assertRaises(ValueError):
            CommandMessage.from_json_line('{"incomplete": true, ')

        with self.assertRaises(ValueError):
            CommandMessage.from_json_line("")

    def test_missing_required_fields_raises_value_error(self):
        """Missing required fields or invalid enums raise ValueError."""
        # Missing buzzer_mode
        bad_payload = {
            "version": "1.0",
            "msg_id": 1,
            "timestamp": 0.0,
            "frame_idx": 0,
            "type": "STATE_UPDATE",
            "risk_state": "NORMAL",
        }
        with self.assertRaises(ValueError):
            CommandMessage.from_dict(bad_payload)

        # Invalid enum
        bad_enum_payload = bad_payload.copy()
        bad_enum_payload["buzzer_mode"] = "NON_EXISTENT_MODE"
        with self.assertRaises(ValueError):
            CommandMessage.from_dict(bad_enum_payload)


class TestSimulatedESP32Device(unittest.TestCase):
    """Verifies virtual ESP32 device states, acoustic profiles, and fault containment."""

    def setUp(self):
        self.device = SimulatedESP32Device()

    def test_device_buzzer_states(self):
        """Device transitions through all three buzzer states with correct acoustic profiles."""
        # 1. NORMAL -> Buzzer OFF
        cmd_normal = CommandMessage(
            msg_id=1,
            timestamp=0.033,
            frame_idx=1,
            type=MessageType.STATE_UPDATE,
            risk_state=RiskLevel.NORMAL,
            trigger_reasons=[],
            buzzer_mode=BuzzerMode.OFF,
        )
        resp1 = self.device.receive_line(cmd_normal.to_json_line())
        self.assertEqual(resp1.status, "OK")
        self.assertEqual(self.device.buzzer_mode, BuzzerMode.OFF)
        self.assertEqual(self.device.acoustic_profile.frequency_hz, 0)
        self.assertEqual(self.device.acoustic_profile.pattern_name, "SILENT")

        # 2. WARNING -> Warning Pulse (800 Hz, 50% duty)
        cmd_warning = CommandMessage(
            msg_id=2,
            timestamp=0.066,
            frame_idx=2,
            type=MessageType.STATE_UPDATE,
            risk_state=RiskLevel.WARNING,
            trigger_reasons=["yawning"],
            buzzer_mode=BuzzerMode.WARNING_PULSE,
        )
        resp2 = self.device.receive_line(cmd_warning.to_json_line())
        self.assertEqual(resp2.status, "OK")
        self.assertEqual(self.device.buzzer_mode, BuzzerMode.WARNING_PULSE)
        self.assertEqual(self.device.acoustic_profile.frequency_hz, 800)
        self.assertEqual(self.device.acoustic_profile.on_duration_ms, 200)
        self.assertEqual(self.device.acoustic_profile.off_duration_ms, 200)

        # 3. HIGH_RISK -> Urgent Continuous (2000 Hz, rapid pulse)
        cmd_urgent = CommandMessage(
            msg_id=3,
            timestamp=0.100,
            frame_idx=3,
            type=MessageType.STATE_UPDATE,
            risk_state=RiskLevel.HIGH_RISK,
            trigger_reasons=["sustained_eye_closure"],
            buzzer_mode=BuzzerMode.URGENT_CONTINUOUS,
        )
        resp3 = self.device.receive_line(cmd_urgent.to_json_line())
        self.assertEqual(resp3.status, "OK")
        self.assertEqual(self.device.buzzer_mode, BuzzerMode.URGENT_CONTINUOUS)
        self.assertEqual(self.device.acoustic_profile.frequency_hz, 2000)
        self.assertEqual(self.device.acoustic_profile.on_duration_ms, 100)
        self.assertEqual(self.device.acoustic_profile.off_duration_ms, 50)

    def test_recovery_to_normal_turns_buzzer_off(self):
        """When risk returns from HIGH_RISK to NORMAL, the buzzer turns off immediately."""
        # Enter HIGH_RISK
        cmd_urgent = CommandMessage(
            msg_id=1,
            timestamp=1.0,
            frame_idx=30,
            type=MessageType.STATE_UPDATE,
            risk_state=RiskLevel.HIGH_RISK,
            trigger_reasons=["sustained_eye_closure"],
            buzzer_mode=BuzzerMode.URGENT_CONTINUOUS,
        )
        self.device.receive_line(cmd_urgent.to_json_line())
        self.assertEqual(self.device.buzzer_mode, BuzzerMode.URGENT_CONTINUOUS)

        # Recovery to NORMAL
        cmd_recovery = CommandMessage(
            msg_id=2,
            timestamp=1.5,
            frame_idx=45,
            type=MessageType.STATE_UPDATE,
            risk_state=RiskLevel.NORMAL,
            trigger_reasons=[],
            buzzer_mode=BuzzerMode.OFF,
        )
        resp = self.device.receive_line(cmd_recovery.to_json_line())
        self.assertEqual(resp.status, "OK")
        self.assertEqual(self.device.buzzer_mode, BuzzerMode.OFF)
        self.assertEqual(self.device.acoustic_profile.frequency_hz, 0)

    def test_device_handles_malformed_lines_gracefully(self):
        """Corrupted/malformed NDJSON lines return an error response and do not crash device."""
        resp = self.device.receive_line("{this is not valid json}\n")
        self.assertEqual(resp.status, "ERROR")
        self.assertEqual(resp.error_code, "MALFORMED_INPUT")
        self.assertEqual(self.device.total_errors, 1)

    def test_device_reset(self):
        """Reset command silences the buzzer and resets device state."""
        self.device.buzzer_mode = BuzzerMode.URGENT_CONTINUOUS
        cmd_reset = CommandMessage(
            msg_id=99,
            timestamp=5.0,
            frame_idx=150,
            type=MessageType.RESET,
            risk_state=RiskLevel.NORMAL,
            trigger_reasons=[],
            buzzer_mode=BuzzerMode.OFF,
        )
        resp = self.device.receive_line(cmd_reset.to_json_line())
        self.assertEqual(resp.status, "OK")
        self.assertEqual(self.device.buzzer_mode, BuzzerMode.OFF)

    def test_device_short_status_label(self):
        """Short status label clearly indicates simulation and buzzer state."""
        self.device.buzzer_mode = BuzzerMode.OFF
        self.assertEqual(self.device.get_short_status_label(), "[SIMULATED ESP32: BUZZER OFF]")

        self.device.buzzer_mode = BuzzerMode.WARNING_PULSE
        self.assertEqual(self.device.get_short_status_label(), "[SIMULATED ESP32: BUZZER WARN (800Hz)]")

        self.device.buzzer_mode = BuzzerMode.URGENT_CONTINUOUS
        self.assertEqual(self.device.get_short_status_label(), "[SIMULATED ESP32: BUZZER URGENT (2kHz)]")


class TestSimulatedSerialTransport(unittest.TestCase):
    """Verifies in-memory UART channel operations and simulated failure containment."""

    def test_transport_open_write_close(self):
        """Transport opens, processes line, and shuts down safely without physical hardware."""
        transport = SimulatedSerialTransport()
        self.assertFalse(transport.is_open)

        transport.open()
        self.assertTrue(transport.is_open)

        cmd = CommandMessage(
            msg_id=1,
            timestamp=0.0,
            frame_idx=0,
            type=MessageType.STATE_UPDATE,
            risk_state=RiskLevel.NORMAL,
            trigger_reasons=[],
            buzzer_mode=BuzzerMode.OFF,
        )

        resp_line = transport.write_line(cmd.to_json_line())
        self.assertIsNotNone(resp_line)
        self.assertEqual(len(transport.tx_history), 1)
        self.assertEqual(len(transport.rx_history), 1)

        transport.close()
        self.assertFalse(transport.is_open)

    def test_transport_write_unopened_raises_io_error(self):
        """Writing to an unopened transport raises IOError."""
        transport = SimulatedSerialTransport()
        with self.assertRaises(IOError):
            transport.write_line('{"test": 1}\n')

    def test_transport_simulated_failure(self):
        """Simulated transport fault injection raises IOError cleanly."""
        transport = SimulatedSerialTransport()
        transport.open()
        transport.simulated_failure = True

        with self.assertRaises(IOError) as ctx:
            transport.write_line('{"test": 1}\n')
        self.assertIn("Simulated UART communication failure", str(ctx.exception))

    def test_transport_context_manager(self):
        """Transport used as a context manager closes on block exit."""
        with SimulatedSerialTransport() as t:
            self.assertTrue(t.is_open)
        self.assertFalse(t.is_open)


class TestSimulatedESP32AlertDispatcher(unittest.TestCase):
    """Verifies duplicate suppression, recovery, error containment, and dispatcher behavior."""

    def setUp(self):
        self.transport = SimulatedSerialTransport()
        self.dispatcher = SimulatedESP32AlertDispatcher(
            transport=self.transport,
            enabled=True,
            suppress_duplicates=True,
        )

    def tearDown(self):
        self.dispatcher.close()

    def test_all_three_risk_states_dispatched(self):
        """Dispatcher transmits commands for NORMAL, WARNING, and HIGH_RISK."""
        # 1. NORMAL
        self.dispatcher.dispatch(
            frame_idx=0,
            timestamp=0.0,
            current_state=RiskLevel.NORMAL,
            active_reasons=[],
        )
        self.assertEqual(self.dispatcher.dispatched_count, 1)
        self.assertEqual(self.dispatcher.device.buzzer_mode, BuzzerMode.OFF)

        # 2. WARNING
        self.dispatcher.dispatch(
            frame_idx=10,
            timestamp=0.33,
            current_state=RiskLevel.WARNING,
            active_reasons=["yawning"],
        )
        self.assertEqual(self.dispatcher.dispatched_count, 2)
        self.assertEqual(self.dispatcher.device.buzzer_mode, BuzzerMode.WARNING_PULSE)

        # 3. HIGH_RISK
        self.dispatcher.dispatch(
            frame_idx=20,
            timestamp=0.66,
            current_state=RiskLevel.HIGH_RISK,
            active_reasons=["sustained_eye_closure"],
        )
        self.assertEqual(self.dispatcher.dispatched_count, 3)
        self.assertEqual(self.dispatcher.device.buzzer_mode, BuzzerMode.URGENT_CONTINUOUS)

    def test_duplicate_suppression_on_consecutive_frames(self):
        """Identical state and reasons across consecutive frames are suppressed to save bandwidth."""
        # Frame 0: NORMAL -> transmitted
        self.dispatcher.dispatch(
            frame_idx=0,
            timestamp=0.0,
            current_state=RiskLevel.NORMAL,
            active_reasons=[],
        )
        self.assertEqual(self.dispatcher.dispatched_count, 1)
        self.assertEqual(self.dispatcher.suppressed_count, 0)

        # Frames 1..9: steady NORMAL -> suppressed
        for f in range(1, 10):
            self.dispatcher.dispatch(
                frame_idx=f,
                timestamp=f * 0.033,
                current_state=RiskLevel.NORMAL,
                active_reasons=[],
            )

        self.assertEqual(self.dispatcher.dispatched_count, 1)
        self.assertEqual(self.dispatcher.suppressed_count, 9)

    def test_duplicate_suppression_transmits_on_trigger_reasons_change(self):
        """Same risk state but new active trigger reasons must trigger transmission."""
        # Frame 0: WARNING with yawning
        self.dispatcher.dispatch(
            frame_idx=0,
            timestamp=0.0,
            current_state=RiskLevel.WARNING,
            active_reasons=["yawning"],
        )
        self.assertEqual(self.dispatcher.dispatched_count, 1)

        # Frame 1: WARNING with yawning AND elevated_perclos (new reason)
        self.dispatcher.dispatch(
            frame_idx=1,
            timestamp=0.033,
            current_state=RiskLevel.WARNING,
            active_reasons=["yawning", "elevated_perclos"],
        )
        self.assertEqual(self.dispatcher.dispatched_count, 2)

        # Frame 2: WARNING with same reasons -> suppressed
        self.dispatcher.dispatch(
            frame_idx=2,
            timestamp=0.066,
            current_state=RiskLevel.WARNING,
            active_reasons=["yawning", "elevated_perclos"],
        )
        self.assertEqual(self.dispatcher.dispatched_count, 2)
        self.assertEqual(self.dispatcher.suppressed_count, 1)

    def test_recovery_dispatch_turns_buzzer_off(self):
        """State transition from HIGH_RISK to NORMAL triggers immediate recovery command."""
        # Frame 0: HIGH_RISK
        self.dispatcher.dispatch(
            frame_idx=0,
            timestamp=1.0,
            current_state=RiskLevel.HIGH_RISK,
            active_reasons=["sustained_eye_closure"],
        )
        self.assertEqual(self.dispatcher.device.buzzer_mode, BuzzerMode.URGENT_CONTINUOUS)

        # Frame 1: Transition back to NORMAL
        transition = StateTransition(
            timestamp=1.5,
            frame_idx=15,
            previous_state=RiskLevel.HIGH_RISK,
            current_state=RiskLevel.NORMAL,
            reasons=[],
        )
        self.dispatcher.dispatch(
            frame_idx=15,
            timestamp=1.5,
            current_state=RiskLevel.NORMAL,
            active_reasons=[],
            transition=transition,
        )

        self.assertEqual(self.dispatcher.device.buzzer_mode, BuzzerMode.OFF)
        self.assertEqual(self.dispatcher.dispatched_count, 2)

    def test_simulated_device_failure_defensive_containment(self):
        """Simulated transport errors must be caught safely and never crash the dispatch pipeline."""
        self.transport.simulated_failure = True

        # Dispatching must not raise an exception
        self.dispatcher.dispatch(
            frame_idx=0,
            timestamp=0.0,
            current_state=RiskLevel.HIGH_RISK,
            active_reasons=["sustained_eye_closure"],
        )
        # Should record attempt without unhandled exception
        self.assertEqual(self.dispatcher.dispatched_count, 0)

    def test_dispatcher_disabled_skips_transmission(self):
        """When enabled=False, dispatch is a no-op."""
        disabled_disp = SimulatedESP32AlertDispatcher(
            transport=self.transport,
            enabled=False,
        )
        disabled_disp.dispatch(
            frame_idx=0,
            timestamp=0.0,
            current_state=RiskLevel.HIGH_RISK,
            active_reasons=["sustained_eye_closure"],
        )
        self.assertEqual(disabled_disp.dispatched_count, 0)


class TestAudioAndHardwareIntegration(unittest.TestCase):
    """Verifies that laptop software audio alerts and simulated hardware operate in tandem."""

    def test_composite_dispatcher_with_audio_and_simulated_hardware(self):
        """CompositeAlertDispatcher successfully drives both audio chimes and simulated serial packets."""
        mock_tone_player = MagicMock()
        audio_disp = AudioChimeDispatcher(enabled=True, tone_player=mock_tone_player)
        sim_transport = SimulatedSerialTransport()
        hw_disp = SimulatedESP32AlertDispatcher(transport=sim_transport, enabled=True)

        composite = CompositeAlertDispatcher([audio_disp, hw_disp])

        transition = StateTransition(
            timestamp=1.0,
            frame_idx=30,
            previous_state=RiskLevel.NORMAL,
            current_state=RiskLevel.HIGH_RISK,
            reasons=["sustained_eye_closure"],
        )

        composite.dispatch(
            frame_idx=30,
            timestamp=1.0,
            current_state=RiskLevel.HIGH_RISK,
            active_reasons=["sustained_eye_closure"],
            transition=transition,
        )

        # Audio chime was played
        mock_tone_player.assert_called_once_with(audio_disp.high_risk_freq_hz, audio_disp.high_risk_duration_ms)
        # Hardware buzzer was updated to URGENT
        self.assertEqual(hw_disp.device.buzzer_mode, BuzzerMode.URGENT_CONTINUOUS)

        composite.close()

    def test_audio_fails_gracefully_while_simulated_hardware_succeeds(self):
        """If audio player raises an exception, hardware alert dispatch continues uninterrupted."""
        mock_tone_player = MagicMock(side_effect=RuntimeError("Audio hardware disconnected"))
        audio_disp = AudioChimeDispatcher(enabled=True, tone_player=mock_tone_player)
        sim_transport = SimulatedSerialTransport()
        hw_disp = SimulatedESP32AlertDispatcher(transport=sim_transport, enabled=True)

        composite = CompositeAlertDispatcher([audio_disp, hw_disp])

        transition = StateTransition(
            timestamp=1.0,
            frame_idx=30,
            previous_state=RiskLevel.NORMAL,
            current_state=RiskLevel.WARNING,
            reasons=["yawning"],
        )

        # Must not raise an exception despite audio failure
        composite.dispatch(
            frame_idx=30,
            timestamp=1.0,
            current_state=RiskLevel.WARNING,
            active_reasons=["yawning"],
            transition=transition,
        )

        mock_tone_player.assert_called_once()
        # Hardware dispatcher still successfully processed WARNING
        self.assertEqual(hw_disp.device.buzzer_mode, BuzzerMode.WARNING_PULSE)

        composite.close()


class TestPipelineIntegrationWithSimulatedHardware(unittest.TestCase):
    """Verifies CameraStreamPipeline integration with simulated ESP32 alerts."""

    @patch("cv2.VideoCapture")
    def test_pipeline_defaults_to_simulated_esp32_active(self, mock_vc_cls):
        """Pipeline creates simulated ESP32 dispatcher by default and attaches status to frames."""
        from tests.test_camera_stream import MockVideoCapture

        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap = MockVideoCapture([dummy_frame.copy() for _ in range(3)], fps=30.0)
        mock_vc_cls.return_value = mock_cap

        pipeline = CameraStreamPipeline(source=0, enable_calibration=False)
        self.assertTrue(pipeline.is_webcam)

        results = list(pipeline.stream_frames())
        self.assertEqual(len(results), 3)

        for res in results:
            self.assertIsNotNone(res.simulated_device_status)
            self.assertIn("SIMULATED ESP32", res.simulated_device_status)
            self.assertIn("BUZZER OFF", res.simulated_device_status)

        pipeline.close()

    @patch("cv2.VideoCapture")
    def test_pipeline_disabled_simulated_esp32(self, mock_vc_cls):
        """When enable_simulated_esp32=False, no simulated device status is populated."""
        from tests.test_camera_stream import MockVideoCapture

        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap = MockVideoCapture([dummy_frame.copy() for _ in range(2)], fps=30.0)
        mock_vc_cls.return_value = mock_cap

        pipeline = CameraStreamPipeline(
            source=0,
            enable_calibration=False,
            enable_simulated_esp32=False,
        )

        results = list(pipeline.stream_frames())
        self.assertEqual(len(results), 2)

        for res in results:
            self.assertIsNone(res.simulated_device_status)

        pipeline.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
