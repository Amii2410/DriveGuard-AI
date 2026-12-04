"""Zero-cost hardware alert simulation and serial protocols for DriveGuard AI."""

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

__all__ = [
    "PROTOCOL_VERSION",
    "MessageType",
    "BuzzerMode",
    "CommandMessage",
    "ResponseMessage",
    "map_risk_to_buzzer_mode",
    "SimulatedESP32Device",
    "SimulatedSerialTransport",
    "BuzzerAcousticProfile",
    "ACOUSTIC_PROFILES",
]
