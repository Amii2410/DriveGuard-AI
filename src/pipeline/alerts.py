"""Modular Alert Dispatch Interfaces for DriveGuard AI.

Provides extensible alert handlers decoupled from safety-critical risk evaluation.
Includes console logging and optional audio chime notification with graceful
error containment for environments without audio hardware.
"""

from abc import ABC, abstractmethod
import logging
from typing import Any, Callable, List, Optional

from src.classification.temporal_engine import RiskLevel, StateTransition

logger = logging.getLogger("driveguard.alerts")


class BaseAlertDispatcher(ABC):
    """Abstract base contract for alert notification handlers."""

    @abstractmethod
    def dispatch(
        self,
        frame_idx: int,
        timestamp: float,
        current_state: RiskLevel,
        active_reasons: List[str],
        transition: Optional[StateTransition] = None,
    ) -> None:
        """Dispatches alert notification based on current risk state and transitions."""
        pass

    def close(self) -> None:
        """Releases underlying resources (audio streams, handles)."""
        pass


class ConsoleAlertDispatcher(BaseAlertDispatcher):
    """Logs risk state transitions and critical safety alerts to standard logging/console."""

    def __init__(self, log_level: int = logging.INFO, verbose_heartbeat: bool = False) -> None:
        self.logger = logger
        self.logger.setLevel(log_level)
        self.verbose_heartbeat = verbose_heartbeat
        self.dispatched_count = 0

    def dispatch(
        self,
        frame_idx: int,
        timestamp: float,
        current_state: RiskLevel,
        active_reasons: List[str],
        transition: Optional[StateTransition] = None,
    ) -> None:
        self.dispatched_count += 1

        if transition is not None:
            reasons_str = ", ".join(transition.reasons) if transition.reasons else "normal_recovery"
            if transition.current_state == RiskLevel.HIGH_RISK:
                self.logger.critical(
                    f"[HIGH RISK ALERT] t={timestamp:.2f}s (frame {frame_idx}): "
                    f"{transition.previous_state.value} -> {transition.current_state.value} | "
                    f"Reasons: [{reasons_str}] | Details: {transition.details}"
                )
            elif transition.current_state == RiskLevel.WARNING:
                self.logger.warning(
                    f"[WARNING ALERT] t={timestamp:.2f}s (frame {frame_idx}): "
                    f"{transition.previous_state.value} -> {transition.current_state.value} | "
                    f"Reasons: [{reasons_str}]"
                )
            else:
                self.logger.info(
                    f"[RECOVERY] t={timestamp:.2f}s (frame {frame_idx}): "
                    f"{transition.previous_state.value} -> NORMAL | Alert cleared."
                )
        elif self.verbose_heartbeat and current_state != RiskLevel.NORMAL:
            self.logger.debug(
                f"[ACTIVE ALERT] t={timestamp:.2f}s (frame {frame_idx}): State={current_state.value}"
            )


def generate_beep_waveform(
    freq_hz: int = 850,
    pulses: int = 2,
    pulse_ms: int = 120,
    pause_ms: int = 60,
    volume: float = 0.50,
    sample_rate: int = 22050,
    burst_repeats: int = 1,
    burst_gap_ms: int = 200,
) -> bytes:
    """Synthesizes an in-memory 16-bit PCM WAV audio buffer with a pulsed tone pattern.

    Args:
        freq_hz: Sine wave frequency in Hertz.
        pulses: Number of beeps in each burst pattern.
        pulse_ms: Duration of each beep in milliseconds.
        pause_ms: Duration of silence between beeps within a burst in milliseconds.
        volume: Normalized amplitude between 0.0 and 1.0.
        sample_rate: Audio sampling rate in Hertz.
        burst_repeats: Number of times the burst is repeated (default 1).
        burst_gap_ms: Silence duration between repeated bursts in milliseconds.

    Returns:
        bytes: Complete RIFF WAV binary buffer ready for playback.
    """
    import io
    import math
    import struct
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)  # Mono
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)

        pulse_samples = int(sample_rate * (pulse_ms / 1000.0))
        pause_samples = int(sample_rate * (pause_ms / 1000.0))
        burst_gap_samples = int(sample_rate * (burst_gap_ms / 1000.0))

        # Build single burst pattern
        burst_frames = bytearray()
        for p in range(pulses):
            for i in range(pulse_samples):
                t = float(i) / sample_rate
                val = int(volume * 32767.0 * math.sin(2.0 * math.pi * freq_hz * t))
                burst_frames.extend(struct.pack("<h", val))
            if p < pulses - 1:
                burst_frames.extend(b"\x00\x00" * pause_samples)

        # Assemble full waveform across burst repetitions
        frames = bytearray()
        for b in range(burst_repeats):
            frames.extend(burst_frames)
            if b < burst_repeats - 1:
                frames.extend(b"\x00\x00" * burst_gap_samples)

        wf.writeframes(frames)

    return buf.getvalue()


# Pre-synthesize default alert WAV patterns for zero-latency instant playback
DEFAULT_WARNING_WAV: Optional[bytes] = None
DEFAULT_HIGH_RISK_WAV: Optional[bytes] = None

try:
    DEFAULT_WARNING_WAV = generate_beep_waveform(
        freq_hz=850, pulses=2, pulse_ms=120, pause_ms=60, volume=0.50, burst_repeats=1
    )
    DEFAULT_HIGH_RISK_WAV = generate_beep_waveform(
        freq_hz=1750,
        pulses=3,
        pulse_ms=90,
        pause_ms=40,
        volume=0.75,
        burst_repeats=4,
        burst_gap_ms=200,
    )
except Exception as _exc:
    logger.debug(f"Pre-synthesis of alert waveforms skipped: {_exc}")


def play_audio_tone(
    risk_level: RiskLevel,
    warning_wav: Optional[bytes] = None,
    high_risk_wav: Optional[bytes] = None,
    warning_freq_hz: int = 850,
    high_risk_freq_hz: int = 1750,
    blocking: bool = False,
) -> bool:
    """Plays an audible laptop alert tone using multi-tier Windows capabilities.

    Tiers:
    1. In-memory synthesized WAV via winsound.PlaySound (routes to default Windows audio
       endpoint: laptop speakers/headphones). Runs in daemon thread if blocking=False.
    2. Windows System Event Sound via winsound.MessageBeep (MB_ICONEXCLAMATION / MB_ICONHAND).
    3. Legacy Hardware Beep via winsound.Beep.

    Args:
        risk_level: RiskLevel.WARNING or RiskLevel.HIGH_RISK.
        warning_wav: Optional custom WAV buffer for warning alert.
        high_risk_wav: Optional custom WAV buffer for high risk alert.
        warning_freq_hz: Fallback beep frequency for warning.
        high_risk_freq_hz: Fallback beep frequency for high risk.
        blocking: If True, waits synchronously until playback completes (useful for CLI test scripts).
                  If False (default), plays in background daemon thread without stalling video capture.

    Returns:
        bool: True if playback was initiated, False if audio hardware is unavailable.
    """
    import threading

    wav_data = (
        (high_risk_wav or DEFAULT_HIGH_RISK_WAV)
        if risk_level == RiskLevel.HIGH_RISK
        else (warning_wav or DEFAULT_WARNING_WAV)
    )

    try:
        import winsound

        # Tier 1: Waveform playback
        if wav_data is not None:
            try:
                if blocking:
                    winsound.PlaySound(wav_data, winsound.SND_MEMORY)
                else:
                    def _threaded_play():
                        try:
                            winsound.PlaySound(wav_data, winsound.SND_MEMORY)
                        except Exception as inner_exc:
                            logger.debug(f"SND_MEMORY PlaySound inner error: {inner_exc}")

                    t = threading.Thread(target=_threaded_play, daemon=True)
                    t.start()
                return True
            except Exception as exc_wav:
                logger.debug(f"Tier 1 PlaySound failed: {exc_wav}")

        # Tier 2: Windows System MessageBeep
        try:
            icon = (
                winsound.MB_ICONHAND
                if risk_level == RiskLevel.HIGH_RISK
                else winsound.MB_ICONEXCLAMATION
            )
            winsound.MessageBeep(icon)
            return True
        except Exception as exc_mb:
            logger.debug(f"Tier 2 MessageBeep failed: {exc_mb}")

        # Tier 3: Legacy winsound.Beep
        try:
            freq = high_risk_freq_hz if risk_level == RiskLevel.HIGH_RISK else warning_freq_hz
            duration = 2000 if risk_level == RiskLevel.HIGH_RISK else 150
            if blocking:
                winsound.Beep(freq, duration)
            else:
                threading.Thread(target=winsound.Beep, args=(freq, duration), daemon=True).start()
            return True
        except Exception as exc_beep:
            logger.debug(f"Tier 3 winsound.Beep failed: {exc_beep}")

    except ImportError:
        pass
    except Exception as exc:
        logger.warning(f"Audio playback encountered error: {exc}")

    return False


class AudioChimeDispatcher(BaseAlertDispatcher):
    """Auditory alert dispatcher providing distinct, non-blocking laptop sound beeps.

    Features:
    - Multi-backend playback: in-memory WAV synthesis -> Windows MessageBeep -> legacy Beep.
    - Distinct patterns:
      * WARNING: 850 Hz double-pulse (two gentle beeps: 120ms ON / 60ms OFF / 120ms ON)
      * HIGH_RISK: 1750 Hz repeated triple-pulse burst (~2.0s: 4 bursts of 3 beeps with 200ms inter-burst gaps)
      * NORMAL / Recovery: Silent (no sound emitted)
    - Duplicate suppression & debounce: sounds trigger only on state transitions or
      cooldown intervals, never repeating on every individual video frame.
    - Non-blocking execution: audio plays in background threads so video capture and
      inference FPS remain smooth.
    - Defensive containment: missing audio hardware or headless execution never crashes the pipeline.
    """

    def __init__(
        self,
        enabled: bool = True,
        warning_freq_hz: int = 850,
        warning_duration_ms: int = 150,
        high_risk_freq_hz: int = 1750,
        high_risk_duration_ms: int = 2000,
        tone_player: Optional[Callable[[int, int], None]] = None,
        min_retrigger_interval_sec: float = 0.50,
        high_risk_burst_repeats: int = 4,
        high_risk_burst_gap_ms: int = 200,
    ) -> None:
        self.enabled = enabled
        self.warning_freq_hz = warning_freq_hz
        self.warning_duration_ms = warning_duration_ms
        self.high_risk_freq_hz = high_risk_freq_hz
        self.high_risk_duration_ms = high_risk_duration_ms
        self._tone_player = tone_player
        self.min_retrigger_interval_sec = min_retrigger_interval_sec
        self.high_risk_burst_repeats = high_risk_burst_repeats
        self.high_risk_burst_gap_ms = high_risk_burst_gap_ms

        self.chimes_played: int = 0
        self.suppressed_count: int = 0
        self.last_played_state: Optional[RiskLevel] = None
        self.last_played_timestamp: float = -1.0

        # Pre-generate custom WAV buffers if custom frequencies requested
        self._warning_wav: Optional[bytes] = None
        self._high_risk_wav: Optional[bytes] = None
        try:
            self._warning_wav = generate_beep_waveform(
                freq_hz=warning_freq_hz, pulses=2, pulse_ms=120, pause_ms=60, volume=0.50, burst_repeats=1
            )
            self._high_risk_wav = generate_beep_waveform(
                freq_hz=high_risk_freq_hz,
                pulses=3,
                pulse_ms=90,
                pause_ms=40,
                volume=0.75,
                burst_repeats=high_risk_burst_repeats,
                burst_gap_ms=high_risk_burst_gap_ms,
            )
        except Exception:
            pass

    def dispatch(
        self,
        frame_idx: int,
        timestamp: float,
        current_state: RiskLevel,
        active_reasons: List[str],
        transition: Optional[StateTransition] = None,
    ) -> None:
        if not self.enabled:
            return

        # NORMAL and recovery states are completely silent
        if current_state == RiskLevel.NORMAL:
            self.last_played_state = RiskLevel.NORMAL
            return

        # Check for state transition
        if transition is None:
            # Steady frame in same state -> duplicate suppressed
            self.suppressed_count += 1
            return

        # Transition occurred to WARNING or HIGH_RISK
        target_state = transition.current_state
        if target_state not in (RiskLevel.WARNING, RiskLevel.HIGH_RISK):
            return

        # Debounce check to avoid overlapping audio bursts on jittery transitions
        if (
            self.last_played_state == target_state
            and (timestamp - self.last_played_timestamp) < self.min_retrigger_interval_sec
        ):
            self.suppressed_count += 1
            return

        # Play distinct alert pattern
        self._play_alert(target_state)
        self.last_played_state = target_state
        self.last_played_timestamp = timestamp

    def _play_alert(self, risk_level: RiskLevel) -> None:
        try:
            if self._tone_player is not None:
                # Custom tone player injected (e.g. test mock)
                freq = self.high_risk_freq_hz if risk_level == RiskLevel.HIGH_RISK else self.warning_freq_hz
                dur = self.high_risk_duration_ms if risk_level == RiskLevel.HIGH_RISK else self.warning_duration_ms
                self._tone_player(freq, dur)
            else:
                # Default real audio engine
                play_audio_tone(
                    risk_level=risk_level,
                    warning_wav=self._warning_wav,
                    high_risk_wav=self._high_risk_wav,
                    warning_freq_hz=self.warning_freq_hz,
                    high_risk_freq_hz=self.high_risk_freq_hz,
                )
            self.chimes_played += 1
        except Exception as exc:
            # Defensive error containment: audio errors must NEVER crash the inference pipeline
            logger.warning(f"Audio chime player encountered non-fatal error: {exc}")


class CompositeAlertDispatcher(BaseAlertDispatcher):
    """Multiplexes alert notifications to multiple underlying dispatchers."""

    def __init__(self, dispatchers: Optional[List[BaseAlertDispatcher]] = None) -> None:
        self.dispatchers: List[BaseAlertDispatcher] = dispatchers or []

    def add_dispatcher(self, dispatcher: BaseAlertDispatcher) -> None:
        self.dispatchers.append(dispatcher)

    def dispatch(
        self,
        frame_idx: int,
        timestamp: float,
        current_state: RiskLevel,
        active_reasons: List[str],
        transition: Optional[StateTransition] = None,
    ) -> None:
        for d in self.dispatchers:
            try:
                d.dispatch(frame_idx, timestamp, current_state, active_reasons, transition)
            except Exception as exc:
                logger.error(f"Dispatcher {type(d).__name__} failed: {exc}", exc_info=True)

    def get_dispatcher(self, cls: type) -> Optional[Any]:
        """Finds the first registered dispatcher matching a specified class type."""
        for d in self.dispatchers:
            if isinstance(d, cls):
                return d
        return None

    def close(self) -> None:
        for d in self.dispatchers:
            try:
                d.close()
            except Exception as exc:
                logger.error(f"Error closing dispatcher {type(d).__name__}: {exc}")


class SimulatedESP32AlertDispatcher(BaseAlertDispatcher):
    """Serial alert dispatcher modeling an ESP32 hardware device with active buzzer.

    Features:
    - Zero-cost simulation: runs entirely in-memory without opening physical COM ports.
    - Duplicate suppression: drops redundant consecutive commands to avoid saturating UART bandwidth.
    - Deterministic buzzer mapping:
      * NORMAL -> BuzzerMode.OFF
      * WARNING -> BuzzerMode.WARNING_PULSE (800 Hz intermittent tone)
      * HIGH_RISK -> BuzzerMode.URGENT_CONTINUOUS (2000 Hz rapid urgent pulse)
      * Recovery -> BuzzerMode.OFF
    - Defensive containment: simulation and transport errors never crash the main video inference pipeline.
    """

    def __init__(
        self,
        transport: Optional[Any] = None,
        enabled: bool = True,
        suppress_duplicates: bool = True,
    ) -> None:
        from src.hardware.protocol import (
            BuzzerMode,
            CommandMessage,
            MessageType,
            map_risk_to_buzzer_mode,
        )
        from src.hardware.simulated_esp32 import (
            SimulatedESP32Device,
            SimulatedSerialTransport,
        )

        self.enabled = enabled
        self.suppress_duplicates = suppress_duplicates
        self._map_risk_to_buzzer_mode = map_risk_to_buzzer_mode
        self._CommandMessage = CommandMessage
        self._MessageType = MessageType

        self.transport = transport or SimulatedSerialTransport()
        if not self.transport.is_open:
            self.transport.open()

        self.last_dispatched_state: Optional[RiskLevel] = None
        self.last_dispatched_reasons: Optional[List[str]] = None
        self.dispatched_count: int = 0
        self.suppressed_count: int = 0
        self.msg_id_counter: int = 0

    @property
    def device(self) -> Any:
        """Access underlying virtual device emulator."""
        return self.transport.device

    @property
    def short_status_label(self) -> str:
        """Returns concise human-readable device status explicitly labeled SIMULATED."""
        if hasattr(self.device, "get_short_status_label"):
            return self.device.get_short_status_label()
        return "[SIMULATED ESP32: ACTIVE]"

    def dispatch(
        self,
        frame_idx: int,
        timestamp: float,
        current_state: RiskLevel,
        active_reasons: List[str],
        transition: Optional[StateTransition] = None,
    ) -> None:
        if not self.enabled:
            return

        # Check duplicate suppression on steady frames without transitions
        if self.suppress_duplicates and transition is None:
            if (
                self.last_dispatched_state == current_state
                and sorted(self.last_dispatched_reasons or []) == sorted(active_reasons)
            ):
                self.suppressed_count += 1
                return

        # Prepare command
        self.msg_id_counter += 1
        buzzer_mode = self._map_risk_to_buzzer_mode(current_state)

        cmd = self._CommandMessage(
            msg_id=self.msg_id_counter,
            timestamp=timestamp,
            frame_idx=frame_idx,
            type=self._MessageType.STATE_UPDATE,
            risk_state=current_state,
            trigger_reasons=list(active_reasons),
            buzzer_mode=buzzer_mode,
        )

        try:
            line = cmd.to_json_line()
            self.transport.write_line(line)
            self.last_dispatched_state = current_state
            self.last_dispatched_reasons = list(active_reasons)
            self.dispatched_count += 1
        except Exception as exc:
            # Defensive error containment: hardware simulation faults must NEVER crash pipeline
            logger.error(f"[SIMULATED ESP32] Error transmitting command to virtual device: {exc}")

    def close(self) -> None:
        try:
            self.transport.close()
        except Exception as exc:
            logger.error(f"[SIMULATED ESP32] Error closing virtual transport: {exc}")
