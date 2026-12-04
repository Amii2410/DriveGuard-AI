"""Shadow-Mode Hybrid Eye State Estimator for DriveGuard AI (Milestone 8, Stage 1).

Maintains independent left and right eye telemetry across geometric EAR and
CNN appearance probabilities. Tracks temporal smoothing, model confidence,
visibility, and agreement/disagreement classifications WITHOUT altering or
influencing the authoritative TemporalRiskEngine risk state machine.
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

from src.detection.face_mesh import FaceLandmarkResult
from src.models.eye_classifier_inference import EyeInferenceResult


class EyeAgreementState(str, Enum):
    """Categorical classification of geometric EAR vs CNN prediction alignment."""

    AGREE_OPEN = "AGREE_OPEN"
    """Both EAR and CNN agree the eye is OPEN (EAR >= threshold, CNN < threshold)."""

    AGREE_CLOSED = "AGREE_CLOSED"
    """Both EAR and CNN agree the eye is CLOSED (EAR < threshold, CNN >= threshold)."""

    DISAGREE_EAR_CLOSED_CNN_OPEN = "DISAGREE_EAR_CLOSED_CNN_OPEN"
    """Geometric EAR indicates closure, but CNN indicates eye is open."""

    DISAGREE_EAR_OPEN_CNN_CLOSED = "DISAGREE_EAR_OPEN_CNN_CLOSED"
    """Geometric EAR indicates open, but CNN indicates closure."""

    UNCERTAIN_CNN = "UNCERTAIN_CNN"
    """CNN prediction falls within configured uncertainty deadband (e.g. 0.40 - 0.60)."""

    PARTIAL_VISIBILITY = "PARTIAL_VISIBILITY"
    """One eye is occluded or not detected; single-eye evaluation active."""

    NO_FACE = "NO_FACE"
    """Face is lost or undetected; eye states unavailable."""


@dataclass(frozen=True)
class DisagreementRecord:
    """Audit record capturing single-frame metric disagreement between EAR and CNN."""

    timestamp: float
    frame_idx: int
    eye_side: str
    ear: Optional[float]
    cnn_raw: Optional[float]
    cnn_smoothed: Optional[float]
    agreement_state: EyeAgreementState
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ShadowModeEyeResult:
    """Comprehensive snapshot of geometric EAR and shadow-mode CNN telemetry."""

    frame_idx: int
    timestamp: float
    face_detected: bool

    # Geometric EAR metrics (authoritative inputs to TemporalRiskEngine)
    ear_left: Optional[float]
    ear_right: Optional[float]
    ear_mean: Optional[float]

    # Raw CNN posterior probabilities [0.0, 1.0]
    cnn_raw_left: Optional[float]
    cnn_raw_right: Optional[float]
    cnn_raw_mean: Optional[float]

    # Exponentially smoothed CNN probabilities
    cnn_smooth_left: Optional[float]
    cnn_smooth_right: Optional[float]
    cnn_smooth_mean: Optional[float]

    # Model confidence scores [0.0, 1.0] (2 * |P - 0.5|)
    confidence_left: Optional[float]
    confidence_right: Optional[float]
    confidence_mean: Optional[float]

    # Agreement states
    agreement_left: EyeAgreementState
    agreement_right: EyeAgreementState
    agreement_mean: EyeAgreementState

    is_disagreement: bool
    """True if mean EAR and mean CNN disagree on binary open vs closed state."""

    cnn_latency_ms: float
    """Inference execution latency in milliseconds."""


class HybridEyeEstimator:
    """Manages independent shadow-mode telemetry and disagreement tracking.

    Safety Architecture Guarantee:
    - Never modifies EAR or injects synthetic values into TemporalRiskEngine.
    - Purely passive observer in Stage 1, logging telemetry for subsequent Stage 2 calibration.
    """

    def __init__(
        self,
        ear_threshold: float = 0.25,
        cnn_threshold: float = 0.50,
        ema_beta: float = 0.50,
        uncertainty_range: Tuple[float, float] = (0.40, 0.60),
        max_disagreement_history: int = 500,
    ) -> None:
        """Initializes the shadow-mode estimator.

        Args:
            ear_threshold: Authoritative EAR closure threshold (default: 0.25).
            cnn_threshold: CNN decision threshold (default: 0.50).
            ema_beta: Exponential moving average smoothing factor (default: 0.50).
            uncertainty_range: Lower and upper probabilities considered ambiguous (default: (0.40, 0.60)).
            max_disagreement_history: Maximum disagreement events retained in memory (default: 500).
        """
        self.ear_threshold = float(ear_threshold)
        self.cnn_threshold = float(cnn_threshold)
        self.ema_beta = float(ema_beta)
        self.uncertainty_lower, self.uncertainty_upper = uncertainty_range
        self.max_disagreement_history = max_disagreement_history

        # Running smoothed probabilities
        self._smooth_p_left: Optional[float] = None
        self._smooth_p_right: Optional[float] = None
        self._smooth_p_mean: Optional[float] = None

        # Disagreement event log
        self._disagreements: Deque[DisagreementRecord] = deque(maxlen=max_disagreement_history)

        # Cumulative statistics
        self._total_evaluated_frames: int = 0
        self._total_disagreements: int = 0
        self._total_agreed_open: int = 0
        self._total_agreed_closed: int = 0
        self._total_uncertain: int = 0

    def reset(self) -> None:
        """Resets smoothed filters, history buffers, and counters."""
        self._smooth_p_left = None
        self._smooth_p_right = None
        self._smooth_p_mean = None
        self._disagreements.clear()
        self._total_evaluated_frames = 0
        self._total_disagreements = 0
        self._total_agreed_open = 0
        self._total_agreed_closed = 0
        self._total_uncertain = 0

    def _classify_agreement(
        self,
        ear: Optional[float],
        cnn_prob: Optional[float],
    ) -> EyeAgreementState:
        """Evaluates alignment between continuous EAR and continuous CNN probability."""
        if ear is None or cnn_prob is None:
            return EyeAgreementState.PARTIAL_VISIBILITY

        # Check uncertainty band
        if self.uncertainty_lower <= cnn_prob <= self.uncertainty_upper:
            return EyeAgreementState.UNCERTAIN_CNN

        ear_closed = ear < self.ear_threshold
        cnn_closed = cnn_prob >= self.cnn_threshold

        if ear_closed and cnn_closed:
            return EyeAgreementState.AGREE_CLOSED
        elif not ear_closed and not cnn_closed:
            return EyeAgreementState.AGREE_OPEN
        elif ear_closed and not cnn_closed:
            return EyeAgreementState.DISAGREE_EAR_CLOSED_CNN_OPEN
        else:
            return EyeAgreementState.DISAGREE_EAR_OPEN_CNN_CLOSED

    def update(
        self,
        timestamp: float,
        frame_idx: int,
        mesh_result: FaceLandmarkResult,
        infer_result: EyeInferenceResult,
    ) -> ShadowModeEyeResult:
        """Updates smoothed telemetry and logs agreement state for a face-detected frame."""
        if not mesh_result.face_detected:
            return self.update_missing_face(timestamp, frame_idx)

        self._total_evaluated_frames += 1

        # 1. Update EMA smoothed values
        # Left eye
        if infer_result.p_closed_left is not None:
            if self._smooth_p_left is None:
                self._smooth_p_left = infer_result.p_closed_left
            else:
                self._smooth_p_left = (
                    self.ema_beta * self._smooth_p_left + (1.0 - self.ema_beta) * infer_result.p_closed_left
                )
        else:
            self._smooth_p_left = None

        # Right eye
        if infer_result.p_closed_right is not None:
            if self._smooth_p_right is None:
                self._smooth_p_right = infer_result.p_closed_right
            else:
                self._smooth_p_right = (
                    self.ema_beta * self._smooth_p_right + (1.0 - self.ema_beta) * infer_result.p_closed_right
                )
        else:
            self._smooth_p_right = None

        # Mean probability
        avail_smoothed = [p for p in (self._smooth_p_left, self._smooth_p_right) if p is not None]
        if avail_smoothed:
            self._smooth_p_mean = float(sum(avail_smoothed) / len(avail_smoothed))
        else:
            self._smooth_p_mean = None

        # 2. Compute confidence (distance from 0.50)
        conf_l = 2.0 * abs(self._smooth_p_left - 0.50) if self._smooth_p_left is not None else None
        conf_r = 2.0 * abs(self._smooth_p_right - 0.50) if self._smooth_p_right is not None else None
        conf_m = 2.0 * abs(self._smooth_p_mean - 0.50) if self._smooth_p_mean is not None else None

        # 3. Classify agreement states
        agree_l = self._classify_agreement(mesh_result.ear_left, self._smooth_p_left)
        agree_r = self._classify_agreement(mesh_result.ear_right, self._smooth_p_right)
        agree_m = self._classify_agreement(mesh_result.ear_mean, self._smooth_p_mean)

        is_disagree = agree_m in (
            EyeAgreementState.DISAGREE_EAR_CLOSED_CNN_OPEN,
            EyeAgreementState.DISAGREE_EAR_OPEN_CNN_CLOSED,
        )

        # 4. Statistics and Logging
        if agree_m == EyeAgreementState.AGREE_OPEN:
            self._total_agreed_open += 1
        elif agree_m == EyeAgreementState.AGREE_CLOSED:
            self._total_agreed_closed += 1
        elif agree_m == EyeAgreementState.UNCERTAIN_CNN:
            self._total_uncertain += 1
        elif is_disagree:
            self._total_disagreements += 1
            record = DisagreementRecord(
                timestamp=timestamp,
                frame_idx=frame_idx,
                eye_side="mean",
                ear=mesh_result.ear_mean,
                cnn_raw=infer_result.p_closed_mean,
                cnn_smoothed=self._smooth_p_mean,
                agreement_state=agree_m,
                details={
                    "ear_left": mesh_result.ear_left,
                    "ear_right": mesh_result.ear_right,
                    "cnn_left": self._smooth_p_left,
                    "cnn_right": self._smooth_p_right,
                },
            )
            self._disagreements.append(record)

        return ShadowModeEyeResult(
            frame_idx=frame_idx,
            timestamp=timestamp,
            face_detected=True,
            ear_left=mesh_result.ear_left,
            ear_right=mesh_result.ear_right,
            ear_mean=mesh_result.ear_mean,
            cnn_raw_left=infer_result.p_closed_left,
            cnn_raw_right=infer_result.p_closed_right,
            cnn_raw_mean=infer_result.p_closed_mean,
            cnn_smooth_left=self._smooth_p_left,
            cnn_smooth_right=self._smooth_p_right,
            cnn_smooth_mean=self._smooth_p_mean,
            confidence_left=conf_l,
            confidence_right=conf_r,
            confidence_mean=conf_m,
            agreement_left=agree_l,
            agreement_right=agree_r,
            agreement_mean=agree_m,
            is_disagreement=is_disagree,
            cnn_latency_ms=infer_result.latency_ms,
        )

    def update_missing_face(self, timestamp: float, frame_idx: int) -> ShadowModeEyeResult:
        """Handles missing-face conditions cleanly without accumulating stale filters."""
        # Reset filters when face is lost to prevent carrying obsolete state across interruptions
        self._smooth_p_left = None
        self._smooth_p_right = None
        self._smooth_p_mean = None

        return ShadowModeEyeResult(
            frame_idx=frame_idx,
            timestamp=timestamp,
            face_detected=False,
            ear_left=None,
            ear_right=None,
            ear_mean=None,
            cnn_raw_left=None,
            cnn_raw_right=None,
            cnn_raw_mean=None,
            cnn_smooth_left=None,
            cnn_smooth_right=None,
            cnn_smooth_mean=None,
            confidence_left=None,
            confidence_right=None,
            confidence_mean=None,
            agreement_left=EyeAgreementState.NO_FACE,
            agreement_right=EyeAgreementState.NO_FACE,
            agreement_mean=EyeAgreementState.NO_FACE,
            is_disagreement=False,
            cnn_latency_ms=0.0,
        )

    def get_disagreement_history(self) -> List[DisagreementRecord]:
        """Returns snapshot of recent logged disagreement events."""
        return list(self._disagreements)

    def get_summary_statistics(self) -> Dict[str, Any]:
        """Returns summary metrics of shadow-mode agreement and disagreement rates."""
        total = max(1, self._total_evaluated_frames)
        return {
            "total_evaluated_frames": self._total_evaluated_frames,
            "agreed_open_frames": self._total_agreed_open,
            "agreed_open_rate": round(self._total_agreed_open / total, 4),
            "agreed_closed_frames": self._total_agreed_closed,
            "agreed_closed_rate": round(self._total_agreed_closed / total, 4),
            "disagreement_frames": self._total_disagreements,
            "disagreement_rate": round(self._total_disagreements / total, 4),
            "uncertain_frames": self._total_uncertain,
            "uncertain_rate": round(self._total_uncertain / total, 4),
            "recent_disagreements_buffered": len(self._disagreements),
        }

