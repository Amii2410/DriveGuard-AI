/**
 * Neutral Head-Pose Calibration Module for DriveGuard AI (Browser Port).
 *
 * Parity port of `src/pipeline/calibration.py`.
 */

import { BrowserHeadPoseResult } from './metrics';

export interface CalibrationResult {
  success: boolean;
  baselineYawDeg: number;
  baselinePitchDeg: number;
  samplesCollected: number;
  durationSeconds: number;
  message: string;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid];
  return (sorted[mid - 1] + sorted[mid]) / 2.0;
}

export class HeadPoseCalibrator {
  public readonly durationSec: number;
  public readonly minValidSamples: number;
  public readonly defaultBaselineYaw: number;
  public readonly defaultBaselinePitch: number;
  public readonly enabled: boolean;

  private startTimestamp: number | null = null;
  private collectedYaw: number[] = [];
  private collectedPitch: number[] = [];

  private _isCalibrating: boolean;
  private _isCalibrated: boolean;

  public baselineYaw: number;
  public baselinePitch: number;
  public result: CalibrationResult | null = null;

  constructor(options?: {
    durationSec?: number;
    minValidSamples?: number;
    defaultBaselineYaw?: number;
    defaultBaselinePitch?: number;
    enabled?: boolean;
  }) {
    this.durationSec = options?.durationSec ?? 3.0;
    this.minValidSamples = options?.minValidSamples ?? 15;
    this.defaultBaselineYaw = options?.defaultBaselineYaw ?? 0.0;
    this.defaultBaselinePitch = options?.defaultBaselinePitch ?? 0.0;
    this.enabled = options?.enabled ?? true;

    this._isCalibrating = this.enabled;
    this._isCalibrated = !this.enabled;
    this.baselineYaw = this.defaultBaselineYaw;
    this.baselinePitch = this.defaultBaselinePitch;
  }

  get isCalibrating(): boolean {
    return this._isCalibrating;
  }

  get isCalibrated(): boolean {
    return this._isCalibrated;
  }

  reset(): void {
    this.startTimestamp = null;
    this.collectedYaw = [];
    this.collectedPitch = [];
    this._isCalibrating = this.enabled;
    this._isCalibrated = !this.enabled;
    this.baselineYaw = this.defaultBaselineYaw;
    this.baselinePitch = this.defaultBaselinePitch;
    this.result = null;
  }

  update(
    timestamp: number,
    headPose: BrowserHeadPoseResult | null,
    faceDetected: boolean
  ): CalibrationResult | null {
    if (!this.enabled || this._isCalibrated) return null;

    if (this.startTimestamp === null) {
      this.startTimestamp = timestamp;
    }

    const elapsed = timestamp - this.startTimestamp;

    if (elapsed <= this.durationSec) {
      if (faceDetected && headPose !== null && headPose.success) {
        if (
          Math.abs(headPose.yaw) <= 60.0 &&
          Math.abs(headPose.pitch) <= 45.0 &&
          Math.abs(headPose.roll) <= 35.0
        ) {
          this.collectedYaw.push(headPose.yaw);
          this.collectedPitch.push(headPose.pitch);
        }
      }
      return null;
    }

    this._isCalibrating = false;
    const nSamples = this.collectedYaw.length;

    if (nSamples >= this.minValidSamples) {
      this.baselineYaw = median(this.collectedYaw);
      this.baselinePitch = median(this.collectedPitch);
      this._isCalibrated = true;

      this.result = {
        success: true,
        baselineYawDeg: this.baselineYaw,
        baselinePitchDeg: this.baselinePitch,
        samplesCollected: nSamples,
        durationSeconds: elapsed,
        message: `Head-pose calibration successful: yaw=${this.baselineYaw.toFixed(1)}°, pitch=${this.baselinePitch.toFixed(1)}° (${nSamples} frames).`,
      };
    } else {
      this.baselineYaw = this.defaultBaselineYaw;
      this.baselinePitch = this.defaultBaselinePitch;
      this._isCalibrated = true;

      this.result = {
        success: false,
        baselineYawDeg: this.baselineYaw,
        baselinePitchDeg: this.baselinePitch,
        samplesCollected: nSamples,
        durationSeconds: elapsed,
        message: `Calibration fallback (${nSamples}/${this.minValidSamples} samples). Using default baseline.`,
      };
    }

    return this.result;
  }
}
