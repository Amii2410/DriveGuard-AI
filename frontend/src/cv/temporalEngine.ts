/**
 * Deterministic Temporal Risk Engine for Browser-Side DriveGuard AI.
 *
 * Parity port of `src/classification/temporal_engine.py` and `configs/default_config.yaml`.
 */

import { RiskLevel, PerclosData } from '../types';

export type TriggerReason =
  | 'sustained_eye_closure'
  | 'prolonged_head_deviation'
  | 'high_perclos'
  | 'face_lost_high_risk'
  | 'yawning'
  | 'elevated_perclos'
  | 'head_deviation_warning'
  | 'face_lost_warning';

export interface TemporalSample {
  timestamp: number;
  frameIdx: number;
  faceDetected: boolean;
  ear: number | null;
  mar: number | null;
  pitch: number | null;
  yaw: number | null;
  roll: number | null;
}

export interface TemporalStateTransition {
  timestamp: number;
  frameIdx: number;
  previousState: RiskLevel;
  currentState: RiskLevel;
  reasons: TriggerReason[];
  details: Record<string, unknown>;
}

export interface TemporalEngineConfig {
  earThreshold: number;
  nominalFps: number;
  sustainedClosureSec: number;
  blinkMinDurationSec: number;
  blinkMaxDurationSec: number;
  marThreshold: number;
  yawnDurationSec: number;
  yawThresholdDeg: number;
  pitchThresholdDeg: number;
  baselineYawDeg: number;
  baselinePitchDeg: number;
  headDeviationWarningSec: number;
  headDeviationHighRiskSec: number;
  faceLostWarningSec: number;
  faceLostHighRiskSec: number;
  perclosWindowSec: number;
  perclosWarningThreshold: number;
  perclosHighRiskThreshold: number;
  perclosMinValidSamples: number;
  maxHistorySec: number;
}

export const DEFAULT_TEMPORAL_CONFIG: TemporalEngineConfig = {
  earThreshold: 0.25,
  nominalFps: 30.0,
  sustainedClosureSec: 0.5, // 15 frames at 30fps
  blinkMinDurationSec: 0.08,
  blinkMaxDurationSec: 0.4,
  marThreshold: 0.6,
  yawnDurationSec: 20.0 / 30.0, // 0.6667s (20 frames at 30fps)
  yawThresholdDeg: 30.0,
  pitchThresholdDeg: 25.0,
  baselineYawDeg: 0.0,
  baselinePitchDeg: 0.0,
  headDeviationWarningSec: 0.5,
  headDeviationHighRiskSec: 1.0, // 30 frames at 30fps
  faceLostWarningSec: 1.5,
  faceLostHighRiskSec: 3.0,
  perclosWindowSec: 10.0,
  perclosWarningThreshold: 0.15,
  perclosHighRiskThreshold: 0.3,
  perclosMinValidSamples: 90, // matches configs/default_config.yaml
  maxHistorySec: 60.0,
};

export interface TemporalFrameResult {
  timestamp: number;
  frameIdx: number;
  riskLevel: RiskLevel;
  activeReasons: TriggerReason[];
  perclos: PerclosData;
  eyeClosedDurationSec: number;
  isBlinking: boolean;
  blinkCount: number;
  yawnDurationSec: number;
  isYawning: boolean;
  headDeviationDurationSec: number;
  isHeadDeviated: boolean;
  faceLostDurationSec: number;
  stateTransition: TemporalStateTransition | null;
}

const HIGH_RISK_REASONS = new Set<TriggerReason>([
  'sustained_eye_closure',
  'prolonged_head_deviation',
  'high_perclos',
  'face_lost_high_risk',
]);

const WARNING_REASONS = new Set<TriggerReason>([
  'yawning',
  'elevated_perclos',
  'head_deviation_warning',
  'face_lost_warning',
]);

export class TemporalRiskEngine {
  public config: TemporalEngineConfig;
  private buffer: TemporalSample[] = [];

  private eyeClosedStartTime: number | null = null;
  private eyeClosureDuration = 0;

  private yawnStartTime: number | null = null;
  private yawnDuration = 0;

  private headDevStartTime: number | null = null;
  private headDevDuration = 0;

  private faceLostStartTime: number | null = null;
  private faceLostDuration = 0;

  private blinkCount = 0;
  private isBlinking = false;

  private currentRiskLevel: RiskLevel = 'NORMAL';
  private transitions: TemporalStateTransition[] = [];
  private lastProcessedTimestamp: number | null = null;

  constructor(config?: Partial<TemporalEngineConfig>) {
    this.config = { ...DEFAULT_TEMPORAL_CONFIG, ...config };
  }

  reset(): void {
    this.buffer = [];
    this.eyeClosedStartTime = null;
    this.eyeClosureDuration = 0;
    this.yawnStartTime = null;
    this.yawnDuration = 0;
    this.headDevStartTime = null;
    this.headDevDuration = 0;
    this.faceLostStartTime = null;
    this.faceLostDuration = 0;
    this.blinkCount = 0;
    this.isBlinking = false;
    this.currentRiskLevel = 'NORMAL';
    this.transitions = [];
    this.lastProcessedTimestamp = null;
  }

  getTransitions(): TemporalStateTransition[] {
    return [...this.transitions];
  }

  private purgeOldSamples(currentTimestamp: number): void {
    const cutoff = currentTimestamp - this.config.maxHistorySec;
    while (this.buffer.length > 0 && this.buffer[0].timestamp < cutoff) {
      this.buffer.shift();
    }
  }

  computePerclos(currentTimestamp: number, windowSec?: number): PerclosData {
    const winDuration = windowSec ?? this.config.perclosWindowSec;
    const cutoff = currentTimestamp - winDuration;
    const validSamples = this.buffer.filter(
      (s) => s.timestamp >= cutoff && s.faceDetected && s.ear !== null
    );
    const validCount = validSamples.length;

    if (validCount < this.config.perclosMinValidSamples) {
      return {
        value: null,
        is_valid: false,
        window_duration_sec: winDuration,
      };
    }

    let closedCount = 0;
    for (let i = 0; i < validSamples.length; i += 1) {
      const ear = validSamples[i].ear;
      if (ear !== null && ear < this.config.earThreshold) {
        closedCount += 1;
      }
    }

    const rawPerclos = closedCount / validCount;
    return {
      value: Number(rawPerclos.toFixed(4)),
      is_valid: true,
      window_duration_sec: winDuration,
    };
  }

  processMeasurement(input: {
    frameIdx: number;
    timestamp: number;
    faceDetected: boolean;
    earMean?: number | null;
    mar?: number | null;
    pitch?: number | null;
    yaw?: number | null;
    roll?: number | null;
    evaluateHeadPose?: boolean;
  }): TemporalFrameResult {
    let ts = Math.max(0.0, Number(input.timestamp));
    if (this.lastProcessedTimestamp !== null && ts < this.lastProcessedTimestamp) {
      ts = this.lastProcessedTimestamp;
    }

    const earMean = input.earMean ?? null;
    const mar = input.mar ?? null;
    const pitch = input.pitch ?? null;
    const yaw = input.yaw ?? null;
    const roll = input.roll ?? null;
    const evaluateHeadPose = input.evaluateHeadPose ?? true;

    this.buffer.push({
      timestamp: ts,
      frameIdx: input.frameIdx,
      faceDetected: input.faceDetected,
      ear: earMean,
      mar,
      pitch,
      yaw,
      roll,
    });
    this.purgeOldSamples(ts);

    const activeReasons: TriggerReason[] = [];
    this.isBlinking = false;

    if (!input.faceDetected) {
      if (this.faceLostStartTime === null) {
        this.faceLostStartTime = ts;
      }
      this.faceLostDuration = ts - this.faceLostStartTime;

      this.eyeClosedStartTime = null;
      this.eyeClosureDuration = 0;
      this.yawnStartTime = null;
      this.yawnDuration = 0;
      this.headDevStartTime = null;
      this.headDevDuration = 0;

      if (this.faceLostDuration >= this.config.faceLostHighRiskSec) {
        activeReasons.push('face_lost_high_risk');
      } else if (this.faceLostDuration >= this.config.faceLostWarningSec) {
        activeReasons.push('face_lost_warning');
      }
    } else {
      this.faceLostStartTime = null;
      this.faceLostDuration = 0;

      // Eye closure & blink evaluation
      if (earMean !== null && earMean < this.config.earThreshold) {
        if (this.eyeClosedStartTime === null) {
          this.eyeClosedStartTime = ts;
        }
        this.eyeClosureDuration = ts - this.eyeClosedStartTime;

        if (this.eyeClosureDuration <= this.config.blinkMaxDurationSec) {
          this.isBlinking = true;
        }
        if (this.eyeClosureDuration >= this.config.sustainedClosureSec) {
          activeReasons.push('sustained_eye_closure');
        }
      } else {
        if (this.eyeClosedStartTime !== null) {
          const completed = ts - this.eyeClosedStartTime;
          if (
            completed >= this.config.blinkMinDurationSec &&
            completed <= this.config.blinkMaxDurationSec
          ) {
            this.blinkCount += 1;
          }
        }
        this.eyeClosedStartTime = null;
        this.eyeClosureDuration = 0;
      }

      // Yawning evaluation
      if (mar !== null && mar >= this.config.marThreshold) {
        if (this.yawnStartTime === null) {
          this.yawnStartTime = ts;
        }
        this.yawnDuration = ts - this.yawnStartTime;
        if (this.yawnDuration >= this.config.yawnDurationSec) {
          activeReasons.push('yawning');
        }
      } else {
        this.yawnStartTime = null;
        this.yawnDuration = 0;
      }

      // Head pose deviation evaluation
      if (!evaluateHeadPose) {
        this.headDevStartTime = null;
        this.headDevDuration = 0;
      } else {
        let isDeviated = false;
        const diffYaw = yaw !== null ? Math.abs(yaw - this.config.baselineYawDeg) : 0;
        const diffPitch = pitch !== null ? Math.abs(pitch - this.config.baselinePitchDeg) : 0;
        if (yaw !== null && diffYaw >= this.config.yawThresholdDeg) isDeviated = true;
        if (pitch !== null && diffPitch >= this.config.pitchThresholdDeg) isDeviated = true;

        if (isDeviated) {
          if (this.headDevStartTime === null) {
            this.headDevStartTime = ts;
          }
          this.headDevDuration = ts - this.headDevStartTime;

          if (this.headDevDuration >= this.config.headDeviationHighRiskSec) {
            activeReasons.push('prolonged_head_deviation');
          } else if (this.headDevDuration >= this.config.headDeviationWarningSec) {
            activeReasons.push('head_deviation_warning');
          }
        } else {
          this.headDevStartTime = null;
          this.headDevDuration = 0;
        }
      }
    }

    // Sliding window PERCLOS evaluation
    const perclosRes = this.computePerclos(ts);
    if (perclosRes.is_valid && perclosRes.value !== null) {
      if (perclosRes.value >= this.config.perclosHighRiskThreshold) {
        activeReasons.push('high_perclos');
      } else if (perclosRes.value >= this.config.perclosWarningThreshold) {
        activeReasons.push('elevated_perclos');
      }
    }

    // Deterministic Risk State Resolution
    let resolvedRisk: RiskLevel = 'NORMAL';
    if (activeReasons.some((r) => HIGH_RISK_REASONS.has(r))) {
      resolvedRisk = 'HIGH_RISK';
    } else if (activeReasons.some((r) => WARNING_REASONS.has(r))) {
      resolvedRisk = 'WARNING';
    }

    // State Transition Detection
    let transition: TemporalStateTransition | null = null;
    if (resolvedRisk !== this.currentRiskLevel) {
      transition = {
        timestamp: ts,
        frameIdx: input.frameIdx,
        previousState: this.currentRiskLevel,
        currentState: resolvedRisk,
        reasons: [...activeReasons],
        details: {
          ear: earMean,
          mar,
          pitch,
          yaw,
          perclos: perclosRes.value,
          eye_closed_sec: Number(this.eyeClosureDuration.toFixed(3)),
          yawn_sec: Number(this.yawnDuration.toFixed(3)),
          head_dev_sec: Number(this.headDevDuration.toFixed(3)),
          face_lost_sec: Number(this.faceLostDuration.toFixed(3)),
        },
      };
      this.transitions.push(transition);
      this.currentRiskLevel = resolvedRisk;
    }

    this.lastProcessedTimestamp = ts;

    return {
      timestamp: ts,
      frameIdx: input.frameIdx,
      riskLevel: resolvedRisk,
      activeReasons,
      perclos: perclosRes,
      eyeClosedDurationSec: this.eyeClosureDuration,
      isBlinking: this.isBlinking,
      blinkCount: this.blinkCount,
      yawnDurationSec: this.yawnDuration,
      isYawning: this.yawnDuration >= this.config.yawnDurationSec,
      headDeviationDurationSec: this.headDevDuration,
      isHeadDeviated: this.headDevDuration > 0,
      faceLostDurationSec: this.faceLostDuration,
      stateTransition: transition,
    };
  }
}
