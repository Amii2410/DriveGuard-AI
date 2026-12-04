"""Zero-Cost Simulated ESP32 Device and In-Memory Serial Transport.

Models an ESP32 microcontroller with an active piezoelectric buzzer circuit
communicating over UART using the DriveGuard NDJSON serial alert protocol.
Operates completely in-memory with ₹0 hardware cost, requiring no physical boards,
firmware flashing, drivers, or COM port permissions.
"""

from dataclasses import dataclass
import io
import json
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

from src.hardware.protocol import (
    PROTOCOL_VERSION,
    BuzzerMode,
    CommandMessage,
    MessageType,
    ResponseMessage,
)

logger = logging.getLogger("driveguard.hardware.simulated_esp32")


@dataclass(frozen=True)
class BuzzerAcousticProfile:
    """Acoustic and electrical characteristics of simulated buzzer states."""
    frequency_hz: int
    pattern_name: str
    on_duration_ms: int
    off_duration_ms: int
    duty_cycle_pct: float
    description: str


ACOUSTIC_PROFILES: Dict[BuzzerMode, BuzzerAcousticProfile] = {
    BuzzerMode.OFF: BuzzerAcousticProfile(
        frequency_hz=0,
        pattern_name="SILENT",
        on_duration_ms=0,
        off_duration_ms=0,
        duty_cycle_pct=0.0,
        description="Buzzer silent (NORMAL driving or full recovery)",
    ),
    BuzzerMode.WARNING_PULSE: BuzzerAcousticProfile(
        frequency_hz=800,
        pattern_name="WARNING_PULSE",
        on_duration_ms=200,
        off_duration_ms=200,
        duty_cycle_pct=50.0,
        description="Intermittent warning pulse (800 Hz, 200ms ON / 200ms OFF)",
    ),
    BuzzerMode.URGENT_CONTINUOUS: BuzzerAcousticProfile(
        frequency_hz=2000,
        pattern_name="URGENT_CONTINUOUS",
        on_duration_ms=100,
        off_duration_ms=50,
        duty_cycle_pct=66.7,
        description="Urgent rapid pulse (2000 Hz, 100ms ON / 50ms OFF)",
    ),
}


class SimulatedESP32Device:
    """Zero-cost virtual microcontroller emulator modeling ESP32 hardware buzzer behavior."""

    def __init__(
        self,
        device_id: str = "ESP32-SIM-001",
        firmware_version: str = "1.0.0-SIM",
    ) -> None:
        self.device_id = device_id
        self.firmware_version = firmware_version
        self.buzzer_mode: BuzzerMode = BuzzerMode.OFF
        self.total_messages_received: int = 0
        self.total_errors: int = 0
        self.history: List[Tuple[float, BuzzerMode, List[str]]] = []
        self._max_history: int = 100

    @property
    def acoustic_profile(self) -> BuzzerAcousticProfile:
        """Current acoustic buzzer characteristics."""
        return ACOUSTIC_PROFILES.get(self.buzzer_mode, ACOUSTIC_PROFILES[BuzzerMode.OFF])

    def receive_line(self, line: Union[str, bytes]) -> ResponseMessage:
        """Processes an incoming serial command line and updates virtual hardware state.

        Args:
            line: Single newline-delimited JSON command line.

        Returns:
            ResponseMessage: Structured device response or error acknowledgement.
        """
        try:
            cmd = CommandMessage.from_json_line(line)
        except ValueError as exc:
            self.total_errors += 1
            logger.warning(f"Simulated ESP32 received malformed message: {exc}")
            return ResponseMessage(
                version=PROTOCOL_VERSION,
                status="ERROR",
                buzzer_state=self.buzzer_mode,
                timestamp=0.0,
                error_code="MALFORMED_INPUT",
                detail=str(exc),
            )

        self.total_messages_received += 1

        if cmd.type == MessageType.RESET:
            self.reset()
            return ResponseMessage(
                version=PROTOCOL_VERSION,
                ack_id=cmd.msg_id,
                status="OK",
                buzzer_state=self.buzzer_mode,
                timestamp=cmd.timestamp,
            )

        # Update simulated buzzer mode
        previous_mode = self.buzzer_mode
        self.buzzer_mode = cmd.buzzer_mode

        if previous_mode != self.buzzer_mode:
            logger.info(
                f"[SIMULATED ESP32] State transition: {previous_mode.value} -> {self.buzzer_mode.value} | "
                f"Pattern: {self.acoustic_profile.description}"
            )

        # Append to telemetry history (with bounding)
        self.history.append((cmd.timestamp, self.buzzer_mode, cmd.trigger_reasons))
        if len(self.history) > self._max_history:
            self.history = self.history[-self._max_history:]

        return ResponseMessage(
            version=PROTOCOL_VERSION,
            ack_id=cmd.msg_id,
            status="OK",
            buzzer_state=self.buzzer_mode,
            timestamp=cmd.timestamp,
        )

    def reset(self) -> None:
        """Resets virtual device state to clean power-on defaults (buzzer OFF)."""
        self.buzzer_mode = BuzzerMode.OFF
        logger.info("[SIMULATED ESP32] Virtual device reset. Buzzer OFF.")

    def get_status_summary(self) -> Dict[str, Any]:
        """Returns structured dictionary describing virtual hardware status."""
        return {
            "device_id": self.device_id,
            "mode": "SIMULATED",
            "firmware": self.firmware_version,
            "buzzer_mode": self.buzzer_mode.value,
            "frequency_hz": self.acoustic_profile.frequency_hz,
            "pattern": self.acoustic_profile.pattern_name,
            "messages_received": self.total_messages_received,
            "errors": self.total_errors,
        }

    def get_short_status_label(self) -> str:
        """Generates concise, unambiguous status string explicitly labeled SIMULATED."""
        if self.buzzer_mode == BuzzerMode.OFF:
            return "[SIMULATED ESP32: BUZZER OFF]"
        elif self.buzzer_mode == BuzzerMode.WARNING_PULSE:
            return "[SIMULATED ESP32: BUZZER WARN (800Hz)]"
        elif self.buzzer_mode == BuzzerMode.URGENT_CONTINUOUS:
            return "[SIMULATED ESP32: BUZZER URGENT (2kHz)]"
        return f"[SIMULATED ESP32: {self.buzzer_mode.value}]"


class SimulatedSerialTransport:
    """In-memory zero-cost serial transport modeling bidirectional UART communication."""

    def __init__(self, device: Optional[SimulatedESP32Device] = None) -> None:
        self.device = device or SimulatedESP32Device()
        self.is_open: bool = False
        self.simulated_failure: bool = False
        self.tx_history: List[str] = []
        self.rx_history: List[str] = []

    def open(self) -> None:
        """Opens the simulated serial channel."""
        self.is_open = True
        logger.debug("[SIMULATED SERIAL] Virtual UART channel opened.")

    def close(self) -> None:
        """Closes the simulated serial channel and shuts down buzzer."""
        if self.is_open:
            self.device.reset()
            self.is_open = False
            logger.debug("[SIMULATED SERIAL] Virtual UART channel closed.")

    def write_line(self, line: str) -> Optional[str]:
        """Transmits a single NDJSON line to the simulated device and returns its response.

        Args:
            line: NDJSON command string.

        Returns:
            Optional[str]: NDJSON response string from device, or None on channel error.

        Raises:
            IOError: If simulated failure is triggered or channel is closed.
        """
        if not self.is_open:
            raise IOError("Simulated serial port is not open.")

        if self.simulated_failure:
            raise IOError("Simulated UART communication failure (mock fault).")

        self.tx_history.append(line)
        response_msg = self.device.receive_line(line)
        response_line = response_msg.to_json_line()
        self.rx_history.append(response_line)
        return response_line

    def __enter__(self) -> "SimulatedSerialTransport":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
