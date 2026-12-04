"""Documented, Versioned Serial Protocol for DriveGuard AI Embedded Hardware Interface.

Protocol Specification: DriveGuard Serial Alert Protocol v1.0
-------------------------------------------------------------
Transport:
    Newline-Delimited JSON (NDJSON) over serial (UART / USB CDC) stream.
    Each packet is a valid single-line JSON string terminated by '\\n'.
    Strictly UTF-8 encoded.

Command Message (Host -> ESP32):
    {
      "version": "1.0",
      "msg_id": 12,
      "timestamp": 12.34,
      "frame_idx": 370,
      "type": "STATE_UPDATE",
      "risk_state": "WARNING",
      "trigger_reasons": ["elevated_perclos", "yawning"],
      "buzzer_mode": "WARNING_PULSE"
    }

Response Message (ESP32 -> Host):
    {
      "version": "1.0",
      "ack_id": 12,
      "status": "OK",
      "buzzer_state": "WARNING_PULSE",
      "timestamp": 12.341
    }

Design Goals:
    - Deterministic parsing with schema validation.
    - Full backward and forward compatibility via semantic versioning.
    - Zero external dependencies (Python standard library only).
"""

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

from src.classification.temporal_engine import RiskLevel

logger = logging.getLogger("driveguard.hardware.protocol")

PROTOCOL_VERSION: str = "1.0"


class MessageType(str, Enum):
    """Categorical serial message types."""
    STATE_UPDATE = "STATE_UPDATE"
    PING = "PING"
    RESET = "RESET"


class BuzzerMode(str, Enum):
    """Discrete buzzer operational modes mapped to driver risk states."""
    OFF = "OFF"                          # Buzzer inactive (NORMAL driving or full recovery)
    WARNING_PULSE = "WARNING_PULSE"      # Intermittent pulsed tone (WARNING: fatigue/distraction)
    URGENT_CONTINUOUS = "URGENT_CONTINUOUS" # Rapid / continuous urgent tone (HIGH_RISK: immediate danger)


def map_risk_to_buzzer_mode(risk_level: RiskLevel) -> BuzzerMode:
    """Deterministically maps a safety RiskLevel to its corresponding hardware BuzzerMode.

    Args:
        risk_level: Categorical risk level from TemporalRiskEngine.

    Returns:
        BuzzerMode: Hardware buzzer state.
    """
    if risk_level == RiskLevel.HIGH_RISK:
        return BuzzerMode.URGENT_CONTINUOUS
    elif risk_level == RiskLevel.WARNING:
        return BuzzerMode.WARNING_PULSE
    return BuzzerMode.OFF


@dataclass(frozen=True)
class CommandMessage:
    """Structured host command dispatched to the embedded device."""
    msg_id: int
    timestamp: float
    frame_idx: int
    type: MessageType
    risk_state: RiskLevel
    trigger_reasons: List[str]
    buzzer_mode: BuzzerMode
    version: str = PROTOCOL_VERSION

    def to_dict(self) -> Dict[str, Any]:
        """Converts command message to a JSON-serializable dictionary."""
        return {
            "version": self.version,
            "msg_id": self.msg_id,
            "timestamp": round(self.timestamp, 4),
            "frame_idx": self.frame_idx,
            "type": self.type.value if isinstance(self.type, Enum) else str(self.type),
            "risk_state": self.risk_state.value if isinstance(self.risk_state, Enum) else str(self.risk_state),
            "trigger_reasons": list(self.trigger_reasons),
            "buzzer_mode": self.buzzer_mode.value if isinstance(self.buzzer_mode, Enum) else str(self.buzzer_mode),
        }

    def to_json_line(self) -> str:
        """Serializes command message to a newline-delimited JSON string (NDJSON)."""
        return json.dumps(self.to_dict(), separators=(",", ":")) + "\n"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CommandMessage":
        """Constructs and validates a CommandMessage from a dictionary.

        Raises:
            ValueError: If required fields are missing, malformed, or contain invalid enums.
        """
        if not isinstance(data, dict):
            raise ValueError(f"Expected dictionary payload, got {type(data).__name__}")

        version = str(data.get("version", ""))
        if not version:
            raise ValueError("Protocol error: missing 'version' field.")

        try:
            msg_id = int(data["msg_id"])
            timestamp = float(data["timestamp"])
            frame_idx = int(data["frame_idx"])
            msg_type = MessageType(data["type"])
            risk_state = RiskLevel(data["risk_state"])
            trigger_reasons = [str(r) for r in data.get("trigger_reasons", [])]
            buzzer_mode = BuzzerMode(data["buzzer_mode"])
        except KeyError as exc:
            raise ValueError(f"Protocol error: missing required field: {exc}") from exc
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Protocol error: invalid field type or enum value: {exc}") from exc

        return cls(
            version=version,
            msg_id=msg_id,
            timestamp=timestamp,
            frame_idx=frame_idx,
            type=msg_type,
            risk_state=risk_state,
            trigger_reasons=trigger_reasons,
            buzzer_mode=buzzer_mode,
        )

    @classmethod
    def from_json_line(cls, line: Union[str, bytes]) -> "CommandMessage":
        """Parses a newline-delimited JSON string into a validated CommandMessage.

        Raises:
            ValueError: If JSON is malformed or schema validation fails.
        """
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")

        line = line.strip()
        if not line:
            raise ValueError("Empty protocol line.")

        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON: {exc}") from exc

        return cls.from_dict(parsed)


@dataclass(frozen=True)
class ResponseMessage:
    """Structured response or acknowledgement emitted by the embedded device."""
    status: str                         # "OK" or "ERROR"
    buzzer_state: BuzzerMode
    timestamp: float
    ack_id: Optional[int] = None
    version: str = PROTOCOL_VERSION
    error_code: Optional[str] = None
    detail: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Converts response message to a dictionary."""
        payload: Dict[str, Any] = {
            "version": self.version,
            "status": self.status,
            "buzzer_state": self.buzzer_state.value if isinstance(self.buzzer_state, Enum) else str(self.buzzer_state),
            "timestamp": round(self.timestamp, 4),
        }
        if self.ack_id is not None:
            payload["ack_id"] = self.ack_id
        if self.error_code is not None:
            payload["error_code"] = self.error_code
        if self.detail is not None:
            payload["detail"] = self.detail
        return payload

    def to_json_line(self) -> str:
        """Serializes response to a newline-delimited JSON string."""
        return json.dumps(self.to_dict(), separators=(",", ":")) + "\n"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResponseMessage":
        """Constructs ResponseMessage from dictionary."""
        if not isinstance(data, dict):
            raise ValueError(f"Expected dictionary payload, got {type(data).__name__}")

        version = str(data.get("version", PROTOCOL_VERSION))
        status = str(data.get("status", "OK"))
        timestamp = float(data.get("timestamp", 0.0))
        buzzer_str = data.get("buzzer_state", BuzzerMode.OFF.value)

        try:
            buzzer_state = BuzzerMode(buzzer_str)
        except ValueError:
            buzzer_state = BuzzerMode.OFF

        ack_id = int(data["ack_id"]) if "ack_id" in data and data["ack_id"] is not None else None
        error_code = data.get("error_code")
        detail = data.get("detail")

        return cls(
            version=version,
            status=status,
            buzzer_state=buzzer_state,
            timestamp=timestamp,
            ack_id=ack_id,
            error_code=error_code,
            detail=detail,
        )

    @classmethod
    def from_json_line(cls, line: Union[str, bytes]) -> "ResponseMessage":
        """Parses newline-delimited JSON string into a ResponseMessage."""
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")

        line = line.strip()
        if not line:
            raise ValueError("Empty response line.")

        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON: {exc}") from exc

        return cls.from_dict(parsed)
