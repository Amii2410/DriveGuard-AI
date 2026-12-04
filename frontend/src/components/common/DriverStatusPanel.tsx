import React from 'react';
import { UserCheck, UserX, Eye, EyeOff, Smile, Compass } from 'lucide-react';
import { LiveTelemetryPayload } from '../../types';

interface DriverStatusPanelProps {
  isActive: boolean;
  isTelemetryFresh: boolean;
  telemetry: LiveTelemetryPayload | null;
}

export const DriverStatusPanel: React.FC<DriverStatusPanelProps> = ({
  isActive,
  isTelemetryFresh,
  telemetry,
}) => {
  const faceDetected = isTelemetryFresh ? Boolean(telemetry?.face_detected) : false;
  const earMean = isTelemetryFresh ? (telemetry?.ear?.mean ?? null) : null;
  const mar = isTelemetryFresh ? (telemetry?.mar ?? null) : null;
  const hp = isTelemetryFresh ? (telemetry?.head_pose ?? null) : null;

  const eyesClosed = earMean !== null && earMean < 0.25;
  const isYawningMouth = mar !== null && mar >= 0.60;

  let headLabel = 'Awaiting stream';
  let headTone: 'neutral' | 'ok' | 'warn' = 'neutral';
  if (isTelemetryFresh && faceDetected && hp) {
    const yawAbs = Math.abs(hp.yaw);
    const pitchAbs = Math.abs(hp.pitch);
    if (yawAbs >= 30 || pitchAbs >= 25) {
      headTone = 'warn';
      if (yawAbs >= 30) {
        headLabel = hp.yaw > 0 ? 'Turned Right' : 'Turned Left';
      } else {
        headLabel = hp.pitch > 0 ? 'Tilted Down' : 'Tilted Up';
      }
    } else {
      headTone = 'ok';
      headLabel = 'Facing Forward';
    }
  } else if (isTelemetryFresh && !faceDetected) {
    headLabel = 'Unavailable';
  }

  const items = [
    {
      label: 'Face Tracking',
      status: !isActive
        ? 'Standby'
        : !isTelemetryFresh
        ? 'Unavailable'
        : faceDetected
        ? 'Face Detected'
        : 'No Face Detected',
      tone: !isActive || !isTelemetryFresh ? 'neutral' : faceDetected ? 'ok' : 'danger',
      icon: faceDetected || !isActive ? UserCheck : UserX,
    },
    {
      label: 'Eye State',
      status:
        !isActive || !isTelemetryFresh || !faceDetected || earMean === null
          ? isActive && isTelemetryFresh && !faceDetected
            ? 'Unavailable'
            : 'Standby'
          : eyesClosed
          ? 'Eyes Closed'
          : 'Eyes Open',
      tone:
        !isActive || !isTelemetryFresh || !faceDetected || earMean === null
          ? 'neutral'
          : eyesClosed
          ? 'warn'
          : 'ok',
      icon: eyesClosed ? EyeOff : Eye,
    },
    {
      label: 'Mouth / Yawn',
      status:
        !isActive || !isTelemetryFresh || !faceDetected || mar === null
          ? isActive && isTelemetryFresh && !faceDetected
            ? 'Unavailable'
            : 'Standby'
          : isYawningMouth
          ? 'Wide Open (Yawn)'
          : 'Normal',
      tone:
        !isActive || !isTelemetryFresh || !faceDetected || mar === null
          ? 'neutral'
          : isYawningMouth
          ? 'warn'
          : 'ok',
      icon: Smile,
    },
    {
      label: 'Head Orientation',
      status: !isActive ? 'Standby' : headLabel,
      tone: !isActive ? 'neutral' : headTone,
      icon: Compass,
    },
  ] as const;

  const toneClasses = {
    ok: 'bg-emerald-500/10 text-emerald-200 ring-emerald-500/25',
    warn: 'bg-amber-500/12 text-amber-200 ring-amber-500/35',
    danger: 'bg-rose-500/12 text-rose-200 ring-rose-500/35',
    neutral: 'bg-[#070b15]/80 text-slate-400 ring-white/[0.05]',
  };

  const dotClasses = {
    ok: 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)]',
    warn: 'bg-amber-400 shadow-[0_0_8px_rgba(251,191,36,0.7)]',
    danger: 'bg-rose-400 shadow-[0_0_8px_rgba(251,113,133,0.7)]',
    neutral: 'bg-slate-500',
  };

  return (
    <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] space-y-3.5">
      <div>
        <h3 className="text-sm font-semibold text-white">Driver Activity</h3>
        <p className="text-xs text-slate-400">
          Instantaneous detections prior to temporal risk evaluation
        </p>
      </div>

      <div className="grid grid-cols-2 gap-2.5">
        {items.map((item) => {
          const Icon = item.icon;
          return (
            <div
              key={item.label}
              className={`rounded-xl p-3 ring-1 transition-all duration-200 ${toneClasses[item.tone]}`}
            >
              <div className="flex items-center justify-between gap-2 mb-1.5">
                <span className="text-[11px] font-medium text-slate-400">{item.label}</span>
                <Icon className="w-3.5 h-3.5 opacity-80" />
              </div>
              <div className="flex items-center gap-2">
                <span className={`h-2 w-2 rounded-full shrink-0 transition-colors ${dotClasses[item.tone]}`} />
                <span className="text-xs font-semibold truncate">{item.status}</span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
