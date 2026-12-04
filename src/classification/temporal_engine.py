"""Deterministic Temporal Risk Engine for Driver Drowsiness and Distraction Monitoring.

Implements a time-based sliding-window analysis of Eye Aspect Ratio (EAR),
Mouth Aspect Ratio (MAR), and 3D Head Pose (Pitch, Yaw, Roll), handling
irregular frame rates, missing faces, and physiological state transitions.

Safety Architecture Note:
-------------------------
All alert decisions in this engine are strictly deterministic, rule-based,
and auditable. No LLM, probabilistic agent, or non-deterministic heuristic
is involved in state classification.
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union
import yaml

from src.detection.face_mesh import FaceLandmarkResult


class RiskLevel(str, Enum):
    """Discrete driver safety risk levels."""
    NORMAL = "NORMAL"          # Alert, normal driving posture and blink patterns
    WARNING = "WARNING"        # Early fatigue / moderate deviation (yawn, elevated PERCLOS, brief gaze drop)
    HIGH_RISK = "HIGH_RISK"    # Immediate danger (sustained eye closure, prolonged gaze diversion, face loss)


class TriggerReason(str, Enum):
    """Categorical reasons for risk state transitions and active alerts."""
    # High Risk Triggers
    SUSTAINED_EYE_CLOSURE = "sustained_eye_closure"          # Microsleep / eyes closed >= threshold duration
    PROLONGED_HEAD_DEVIATION = "prolonged_head_deviation"    # Sustained gaze diversion away from roadway
    HIGH_PERCLOS = "high_perclos"                            # Proportion of time eyes closed exceeds critical limit
    FACE_LOST_HIGH_RISK = "face_lost_high_risk"              # Face undetected for prolonged period

    # Warning Triggers
    YAWNING = "yawning"                                      # Sustained mouth opening indicative of fatigue
    ELEVATED_PERCLOS = "elevated_perclos"                    # Early drowsiness indicator
    HEAD_DEVIATION_WARNING = "head_deviation_warning"        # Gaze starting to deviate from forward roadway
    FACE_LOST_WARNING = "face_lost_warning"                  # Brief face occlusion / temporary loss of tracking


@dataclass(frozen=True)
class TemporalSample:
    """Represents a timestamped observation from a single video frame."""
    timestamp: float
    frame_idx: int
    face_detected: bool
    ear: Optional[float] = None
    mar: Optional[float] = None
    pitch: Optional[float] = None
    yaw: Optional[float] = None
    roll: Optional[float] = None


@dataclass(frozen=True)
class StateTransition:
    """Audit record emitted when the safety risk level transitions between states."""
    timestamp: float
    frame_idx: int
    previous_state: RiskLevel
    current_state: RiskLevel
    reasons: List[str]
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PERCLOSResult:
    """Documented PERCLOS calculation result with explicit clinical caveats.

    Note on Diagnostic Utility:
    --------------------------
    PERCLOS (Percentage of Eye Closure over time) is a well-established physiological
    surrogate indicator of slow-eyelid closure associated with drowsiness (Dinges et al., 1998).
    However, PERCLOS ALONE MUST NOT BE TREATED AS A DEFINITIVE OR STANDALONE MEDICAL/CLINICAL
    DIAGNOSIS of drowsiness. It is subject to lighting conditions, camera angle, facial morphology,
    and individual baseline variations.
    """
    perclos: Optional[float]
    """Fraction of valid face-detection time eyes were closed (0.0 to 1.0), or None if insufficient data."""

    window_duration_sec: float
    """Effective time span evaluated."""

    total_samples: int
    """Total frame samples within window."""

    valid_samples: int
    """Number of samples with valid face detection."""

    closed_samples: int
    """Number of samples meeting eye closure criterion."""

    closure_criterion: str
    """Explicit threshold definition used to determine closed eyes."""

    is_valid: bool
    """Whether sufficient samples existed in window to calculate a reliable metric."""

    disclaimer: str = (
        "PERCLOS is a surrogate physiological measurement and must not be treated "
        "as a definitive standalone diagnosis of drowsiness."
    )


@dataclass
class TemporalEngineConfig:
    """Configuration parameters for sliding window and safety rule evaluation."""

    # Drowsiness / Eye thresholds
    ear_threshold: float = 0.25
    """Eye Aspect Ratio below which eyes are considered closed."""

    nominal_fps: float = 30.0
    """Nominal video frame rate used for frame-to-time conversions."""

    sustained_closure_sec: float = 0.50
    """Duration (seconds) of continuous eye closure triggering HIGH_RISK (e.g. 15 frames at 30fps)."""

    blink_min_duration_sec: float = 0.08
    """Minimum closure duration (seconds) to qualify as a physiological blink."""

    blink_max_duration_sec: float = 0.40
    """Maximum closure duration (seconds) considered a normal blink rather than microsleep."""

    # Drowsiness / Mouth thresholds
    mar_threshold: float = 0.60
    """Mouth Aspect Ratio above which mouth is considered wide open."""

    yawn_duration_sec: float = 0.667
    """Duration (seconds) of sustained mouth opening to trigger YAWNING (e.g. 20 frames at 30fps)."""

    # Distraction / Head pose thresholds
    yaw_threshold_deg: float = 30.0
    """Absolute horizontal yaw deviation (degrees) triggering distraction warning."""

    pitch_threshold_deg: float = 25.0
    """Absolute vertical pitch deviation (degrees) triggering distraction warning."""

    baseline_yaw_deg: float = 0.0
    """Nominal forward-looking yaw calibration (0.0 for dash, ~-30.0 for mirror mount)."""

    baseline_pitch_deg: float = 0.0
    """Nominal forward-looking pitch calibration (0.0 for level, offset for elevated cameras)."""

    head_deviation_warning_sec: float = 0.50
    """Duration (seconds) of sustained head deviation triggering WARNING."""

    head_deviation_high_risk_sec: float = 1.00
    """Duration (seconds) of sustained head deviation triggering HIGH_RISK (e.g. 30 frames at 30fps)."""

    # Face tracking loss thresholds
    face_lost_warning_sec: float = 1.50
    """Duration (seconds) of continuous missing face detection triggering WARNING."""

    face_lost_high_risk_sec: float = 3.00
    """Duration (seconds) of continuous missing face detection triggering HIGH_RISK."""

    # PERCLOS sliding window
    perclos_window_sec: float = 10.0
    """Time window (seconds) over which PERCLOS is accumulated."""

    perclos_warning_threshold: float = 0.15
    """PERCLOS threshold (15%) triggering WARNING state."""

    perclos_high_risk_threshold: float = 0.30
    """PERCLOS threshold (30%) triggering HIGH_RISK state."""

    perclos_min_valid_samples: int = 30
    """Minimum face-detected frames required in window to validate PERCLOS calculation (~1s at 30fps)."""

    # Buffer memory
    max_history_sec: float = 60.0
    """Maximum sample history maintained in sliding window buffer."""

    @classmethod
    def from_yaml(cls, config_path: Union[str, Path]) -> "TemporalEngineConfig":
        """Loads configuration from YAML file, mapping existing DriveGuard config keys."""
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        camera_cfg = data.get("camera", {})
        fps = float(camera_cfg.get("fps", 30.0))

        drowsiness_cfg = data.get("drowsiness", {})
        ear_thresh = float(drowsiness_cfg.get("ear_threshold", 0.25))
        closed_frames = int(drowsiness_cfg.get("closed_eyes_consec_frames", 15))
        closure_sec = closed_frames / fps if fps > 0 else 0.50

        mar_thresh = float(drowsiness_cfg.get("mar_threshold", 0.60))
        yawn_frames = int(drowsiness_cfg.get("yawn_consec_frames", 20))
        yawn_sec = yawn_frames / fps if fps > 0 else 0.667

        distraction_cfg = data.get("distraction", {})
        hp_cfg = distraction_cfg.get("head_pose", {})
        yaw_thresh = float(hp_cfg.get("yaw_threshold_deg", 30.0))
        pitch_thresh = float(hp_cfg.get("pitch_threshold_deg", 25.0))
        dev_frames = int(hp_cfg.get("consec_frames", 30))
        dev_sec = dev_frames / fps if fps > 0 else 1.00

        # Check for optional explicit temporal_engine overrides
        t_cfg = data.get("temporal_engine", {})
        p_cfg = t_cfg.get("perclos", {})

        return cls(
            ear_threshold=ear_thresh,
            nominal_fps=fps,
            sustained_closure_sec=float(t_cfg.get("sustained_closure_sec", closure_sec)),
            blink_min_duration_sec=float(t_cfg.get("blink_min_duration_sec", 0.08)),
            blink_max_duration_sec=float(t_cfg.get("blink_max_duration_sec", 0.40)),
            mar_threshold=mar_thresh,
            yawn_duration_sec=float(t_cfg.get("yawn_duration_sec", yawn_sec)),
            yaw_threshold_deg=yaw_thresh,
            pitch_threshold_deg=pitch_thresh,
            baseline_yaw_deg=float(t_cfg.get("baseline_yaw_deg", hp_cfg.get("baseline_yaw_deg", 0.0))),
            baseline_pitch_deg=float(t_cfg.get("baseline_pitch_deg", hp_cfg.get("baseline_pitch_deg", 0.0))),
            head_deviation_warning_sec=float(t_cfg.get("head_deviation_warning_sec", 0.50)),
            head_deviation_high_risk_sec=float(t_cfg.get("head_deviation_high_risk_sec", dev_sec)),
            face_lost_warning_sec=float(t_cfg.get("face_lost_warning_sec", 1.50)),
            face_lost_high_risk_sec=float(t_cfg.get("face_lost_high_risk_sec", 3.00)),
            perclos_window_sec=float(p_cfg.get("window_sec", 10.0)),
            perclos_warning_threshold=float(p_cfg.get("warning_threshold", 0.15)),
            perclos_high_risk_threshold=float(p_cfg.get("high_risk_threshold", 0.30)),
            perclos_min_valid_samples=int(p_cfg.get("min_valid_samples", 30)),
            max_history_sec=float(t_cfg.get("max_history_sec", 60.0)),
        )


@dataclass(frozen=True)
class TemporalFrameResult:
    """Structured assessment output for each evaluated frame."""
    timestamp: float
    frame_idx: int
    risk_level: RiskLevel
    active_reasons: List[TriggerReason]
    perclos: PERCLOSResult
    eye_closed_duration_sec: float
    is_blinking: bool
    blink_count: int
    yawn_duration_sec: float
    is_yawning: bool
    head_deviation_duration_sec: float
    is_head_deviated: bool
    face_lost_duration_sec: float
    state_transition: Optional[StateTransition] = None


class TemporalRiskEngine:
    """Time-based sliding-window driver monitoring engine."""

    def __init__(self, config: Optional[TemporalEngineConfig] = None) -> None:
        """Initializes the temporal engine with specified or default configuration."""
        self.config = config or TemporalEngineConfig()
        self.buffer: Deque[TemporalSample] = deque()

        # Continuous state timers (tracking active event onset timestamps)
        self._eye_closed_start_time: Optional[float] = None
        self._eye_closure_duration: float = 0.0
        self._last_eye_closure_duration: float = 0.0

        self._yawn_start_time: Optional[float] = None
        self._yawn_duration: float = 0.0

        self._head_dev_start_time: Optional[float] = None
        self._head_dev_duration: float = 0.0

        self._face_lost_start_time: Optional[float] = None
        self._face_lost_duration: float = 0.0

        self._blink_count: int = 0
        self._is_blinking: bool = False

        self._current_risk_level: RiskLevel = RiskLevel.NORMAL
        self._transitions: List[StateTransition] = []
        self._last_processed_timestamp: Optional[float] = None

    def reset(self) -> None:
        """Resets all internal buffers, continuous timers, and transition history."""
        self.buffer.clear()
        self._eye_closed_start_time = None
        self._eye_closure_duration = 0.0
        self._last_eye_closure_duration = 0.0
        self._yawn_start_time = None
        self._yawn_duration = 0.0
        self._head_dev_start_time = None
        self._head_dev_duration = 0.0
        self._face_lost_start_time = None
        self._face_lost_duration = 0.0
        self._blink_count = 0
        self._is_blinking = False
        self._current_risk_level = RiskLevel.NORMAL
        self._transitions.clear()
        self._last_processed_timestamp = None

    def get_transitions(self) -> List[StateTransition]:
        """Returns the full history of risk state transitions."""
        return list(self._transitions)

    def _purge_old_samples(self, current_timestamp: float) -> None:
        """Purges samples exceeding the maximum history retention horizon."""
        cutoff = current_timestamp - self.config.max_history_sec
        while self.buffer and self.buffer[0].timestamp < cutoff:
            self.buffer.popleft()

    def compute_perclos(
        self,
        current_timestamp: float,
        window_sec: Optional[float] = None,
    ) -> PERCLOSResult:
        """Computes PERCLOS over the specified sliding time window up to current_timestamp.

        Definition:
            PERCLOS = (Sum of closed-eye duration) / (Sum of valid face detection duration)
            where eyes are considered closed when EAR < ear_threshold.
        """
        win_duration = window_sec if window_sec is not None else self.config.perclos_window_sec
        cutoff = current_timestamp - win_duration

        # Filter samples within window
        window_samples = [s for s in self.buffer if s.timestamp >= cutoff]
        total_count = len(window_samples)
        valid_samples = [s for s in window_samples if s.face_detected and s.ear is not None]
        valid_count = len(valid_samples)

        criterion_str = f"EAR < {self.config.ear_threshold:.2f}"

        if valid_count < self.config.perclos_min_valid_samples:
            return PERCLOSResult(
                perclos=None,
                window_duration_sec=win_duration,
                total_samples=total_count,
                valid_samples=valid_count,
                closed_samples=0,
                closure_criterion=criterion_str,
                is_valid=False,
            )

        closed_count = sum(1 for s in valid_samples if s.ear < self.config.ear_threshold)
        perclos_val = float(closed_count) / float(valid_count)

        return PERCLOSResult(
            perclos=round(perclos_val, 4),
            window_duration_sec=win_duration,
            total_samples=total_count,
            valid_samples=valid_count,
            closed_samples=closed_count,
            closure_criterion=criterion_str,
            is_valid=True,
        )

    def process_measurement(
        self,
        frame_idx: int,
        timestamp: float,
        face_detected: bool,
        ear_mean: Optional[float] = None,
        mar: Optional[float] = None,
        pitch: Optional[float] = None,
        yaw: Optional[float] = None,
        roll: Optional[float] = None,
        evaluate_head_pose: bool = True,
    ) -> TemporalFrameResult:
        """Processes a single measurement sample, updates sliding window, and evaluates risk."""
        # Enforce non-negative and monotonic timestamp safety
        ts = max(0.0, float(timestamp))
        if self._last_processed_timestamp is not None and ts < self._last_processed_timestamp:
            # Handle out-of-order or jittered timestamp gracefully
            ts = self._last_processed_timestamp

        sample = TemporalSample(
            timestamp=ts,
            frame_idx=frame_idx,
            face_detected=face_detected,
            ear=ear_mean,
            mar=mar,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
        )
        self.buffer.append(sample)
        self._purge_old_samples(ts)

        active_reasons: List[TriggerReason] = []
        self._is_blinking = False

        # ----------------------------------------------------------------------
        # 1. Face Presence Tracking
        # ----------------------------------------------------------------------
        if not face_detected:
            if self._face_lost_start_time is None:
                self._face_lost_start_time = ts
            self._face_lost_duration = ts - self._face_lost_start_time

            # Reset facial metric onset timers (since no face is observable)
            self._eye_closed_start_time = None
            self._eye_closure_duration = 0.0
            self._yawn_start_time = None
            self._yawn_duration = 0.0
            self._head_dev_start_time = None
            self._head_dev_duration = 0.0

            # Evaluate face lost severity
            if self._face_lost_duration >= self.config.face_lost_high_risk_sec:
                active_reasons.append(TriggerReason.FACE_LOST_HIGH_RISK)
            elif self._face_lost_duration >= self.config.face_lost_warning_sec:
                active_reasons.append(TriggerReason.FACE_LOST_WARNING)
        else:
            self._face_lost_start_time = None
            self._face_lost_duration = 0.0

            # ------------------------------------------------------------------
            # 2. Eye Closure and Blink Evaluation
            # ------------------------------------------------------------------
            if ear_mean is not None and ear_mean < self.config.ear_threshold:
                if self._eye_closed_start_time is None:
                    self._eye_closed_start_time = ts
                self._eye_closure_duration = ts - self._eye_closed_start_time

                # Check if currently within normal blink duration window
                if self._eye_closure_duration <= self.config.blink_max_duration_sec:
                    self._is_blinking = True

                # Check if sustained closure threshold exceeded (microsleep)
                if self._eye_closure_duration >= self.config.sustained_closure_sec:
                    active_reasons.append(TriggerReason.SUSTAINED_EYE_CLOSURE)
            else:
                # Eyes reopened
                if self._eye_closed_start_time is not None:
                    completed_duration = ts - self._eye_closed_start_time
                    self._last_eye_closure_duration = completed_duration
                    # Register completed physiological blink
                    if self.config.blink_min_duration_sec <= completed_duration <= self.config.blink_max_duration_sec:
                        self._blink_count += 1
                self._eye_closed_start_time = None
                self._eye_closure_duration = 0.0

            # ------------------------------------------------------------------
            # 3. Yawning vs Talking Evaluation
            # ------------------------------------------------------------------
            if mar is not None and mar >= self.config.mar_threshold:
                if self._yawn_start_time is None:
                    self._yawn_start_time = ts
                self._yawn_duration = ts - self._yawn_start_time

                if self._yawn_duration >= self.config.yawn_duration_sec:
                    active_reasons.append(TriggerReason.YAWNING)
            else:
                self._yawn_start_time = None
                self._yawn_duration = 0.0

            # ------------------------------------------------------------------
            # 4. Head Pose Deviation (Distraction) Evaluation
            # ------------------------------------------------------------------
            if not evaluate_head_pose:
                self._head_dev_start_time = None
                self._head_dev_duration = 0.0
            else:
                is_deviated = False
                diff_yaw = abs(yaw - self.config.baseline_yaw_deg) if yaw is not None else 0.0
                diff_pitch = abs(pitch - self.config.baseline_pitch_deg) if pitch is not None else 0.0
                if yaw is not None and diff_yaw >= self.config.yaw_threshold_deg:
                    is_deviated = True
                if pitch is not None and diff_pitch >= self.config.pitch_threshold_deg:
                    is_deviated = True

                if is_deviated:
                    if self._head_dev_start_time is None:
                        self._head_dev_start_time = ts
                    self._head_dev_duration = ts - self._head_dev_start_time

                    if self._head_dev_duration >= self.config.head_deviation_high_risk_sec:
                        active_reasons.append(TriggerReason.PROLONGED_HEAD_DEVIATION)
                    elif self._head_dev_duration >= self.config.head_deviation_warning_sec:
                        active_reasons.append(TriggerReason.HEAD_DEVIATION_WARNING)
                else:
                    self._head_dev_start_time = None
                    self._head_dev_duration = 0.0

        # ----------------------------------------------------------------------
        # 5. PERCLOS Evaluation over Sliding Window
        # ----------------------------------------------------------------------
        perclos_res = self.compute_perclos(ts)
        if perclos_res.is_valid and perclos_res.perclos is not None:
            if perclos_res.perclos >= self.config.perclos_high_risk_threshold:
                active_reasons.append(TriggerReason.HIGH_PERCLOS)
            elif perclos_res.perclos >= self.config.perclos_warning_threshold:
                active_reasons.append(TriggerReason.ELEVATED_PERCLOS)

        # ----------------------------------------------------------------------
        # 6. Deterministic Risk State Resolution
        # ----------------------------------------------------------------------
        high_risk_reasons = {
            TriggerReason.SUSTAINED_EYE_CLOSURE,
            TriggerReason.PROLONGED_HEAD_DEVIATION,
            TriggerReason.HIGH_PERCLOS,
            TriggerReason.FACE_LOST_HIGH_RISK,
        }
        warning_reasons = {
            TriggerReason.YAWNING,
            TriggerReason.ELEVATED_PERCLOS,
            TriggerReason.HEAD_DEVIATION_WARNING,
            TriggerReason.FACE_LOST_WARNING,
        }

        if any(r in high_risk_reasons for r in active_reasons):
            resolved_risk = RiskLevel.HIGH_RISK
        elif any(r in warning_reasons for r in active_reasons):
            resolved_risk = RiskLevel.WARNING
        else:
            resolved_risk = RiskLevel.NORMAL

        # ----------------------------------------------------------------------
        # 7. State Transition Detection & Audit Logging
        # ----------------------------------------------------------------------
        transition: Optional[StateTransition] = None
        if resolved_risk != self._current_risk_level:
            transition = StateTransition(
                timestamp=ts,
                frame_idx=frame_idx,
                previous_state=self._current_risk_level,
                current_state=resolved_risk,
                reasons=[r.value for r in active_reasons],
                details={
                    "ear": ear_mean,
                    "mar": mar,
                    "pitch": pitch,
                    "yaw": yaw,
                    "perclos": perclos_res.perclos,
                    "eye_closed_sec": round(self._eye_closure_duration, 3),
                    "yawn_sec": round(self._yawn_duration, 3),
                    "head_dev_sec": round(self._head_dev_duration, 3),
                    "face_lost_sec": round(self._face_lost_duration, 3),
                },
            )
            self._transitions.append(transition)
            self._current_risk_level = resolved_risk

        self._last_processed_timestamp = ts

        return TemporalFrameResult(
            timestamp=ts,
            frame_idx=frame_idx,
            risk_level=resolved_risk,
            active_reasons=active_reasons,
            perclos=perclos_res,
            eye_closed_duration_sec=self._eye_closure_duration,
            is_blinking=self._is_blinking,
            blink_count=self._blink_count,
            yawn_duration_sec=self._yawn_duration,
            is_yawning=(self._yawn_duration >= self.config.yawn_duration_sec),
            head_deviation_duration_sec=self._head_dev_duration,
            is_head_deviated=(self._head_dev_duration > 0.0),
            face_lost_duration_sec=self._face_lost_duration,
            state_transition=transition,
        )

    def process_face_mesh_result(
        self,
        frame_idx: int,
        timestamp: float,
        result: FaceLandmarkResult,
        evaluate_head_pose: bool = True,
    ) -> TemporalFrameResult:
        """Convenience method to process the output of FaceMeshDetector directly."""
        pitch = result.head_pose.pitch if (result.head_pose and result.head_pose.success) else None
        yaw = result.head_pose.yaw if (result.head_pose and result.head_pose.success) else None
        roll = result.head_pose.roll if (result.head_pose and result.head_pose.success) else None

        return self.process_measurement(
            frame_idx=frame_idx,
            timestamp=timestamp,
            face_detected=result.face_detected,
            ear_mean=result.ear_mean,
            mar=result.mar,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            evaluate_head_pose=evaluate_head_pose,
        )
