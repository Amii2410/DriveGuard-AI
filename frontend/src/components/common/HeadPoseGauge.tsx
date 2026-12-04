import React from 'react';
import { Compass } from 'lucide-react';
import { HeadPoseData } from '../../types';

interface HeadPoseGaugeProps {
  pose: HeadPoseData | null;
  yawThreshold?: number;
  pitchThreshold?: number;
}

export const HeadPoseGauge: React.FC<HeadPoseGaugeProps> = ({
  pose,
  yawThreshold = 30,
  pitchThreshold = 25,
}) => {
  const pitch = pose?.pitch ?? 0;
  const yaw = pose?.yaw ?? 0;
  const roll = pose?.roll ?? 0;

  const isPitchAlert = pose !== null && Math.abs(pitch) > pitchThreshold;
  const isYawAlert = pose !== null && Math.abs(yaw) > yawThreshold;
  const isDeviated = isPitchAlert || isYawAlert;

  const dotX = Math.max(-36, Math.min(36, (yaw / 45) * 36));
  const dotY = Math.max(-36, Math.min(36, (pitch / 35) * 36));

  const getPitchLabel = (val: number) => {
    if (val > 15) return 'Tilted Down';
    if (val < -15) return 'Tilted Up';
    return 'Level';
  };

  const getYawLabel = (val: number) => {
    if (val > 15) return 'Turned Right';
    if (val < -15) return 'Turned Left';
    return 'Forward';
  };

  return (
    <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] space-y-4">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <div className="p-2 rounded-xl bg-teal-500/10 text-teal-400">
            <Compass className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-white">Head Orientation (3D Pose)</h3>
            <p className="text-xs text-slate-400">
              solvePnP angles relative to camera (not eye gaze)
            </p>
          </div>
        </div>
        {isDeviated && (
          <span className="text-xs font-medium px-2.5 py-1 rounded-full bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30">
            Deviated
          </span>
        )}
      </div>

      <div className="flex flex-col sm:flex-row items-center gap-4">
        <div className="shrink-0 flex flex-col items-center">
          <svg width="104" height="104" viewBox="-54 -54 108 108" className="overflow-visible">
            <circle cx="0" cy="0" r="46" fill="#070b15" stroke="rgba(148,163,184,0.16)" strokeWidth="1.5" />
            <rect
              x={-((yawThreshold / 45) * 36)}
              y={-((pitchThreshold / 35) * 36)}
              width={((yawThreshold / 45) * 36) * 2}
              height={((pitchThreshold / 35) * 36) * 2}
              rx="8"
              fill="rgba(20,184,166,0.08)"
              stroke="rgba(45,212,191,0.35)"
              strokeDasharray="3 3"
              strokeWidth="1"
            />
            <line x1="-42" y1="0" x2="42" y2="0" stroke="rgba(148,163,184,0.18)" strokeWidth="1" />
            <line x1="0" y1="-42" x2="0" y2="42" stroke="rgba(148,163,184,0.18)" strokeWidth="1" />

            {pose !== null ? (
              <>
                <line
                  x1="0"
                  y1="0"
                  x2={dotX}
                  y2={dotY}
                  stroke={isDeviated ? '#f59e0b' : '#2dd4bf'}
                  strokeWidth="2"
                  strokeLinecap="round"
                />
                <circle
                  cx={dotX}
                  cy={dotY}
                  r="10"
                  fill={isDeviated ? 'rgba(245,158,11,0.22)' : 'rgba(45,212,191,0.22)'}
                />
                <circle
                  cx={dotX}
                  cy={dotY}
                  r="5.5"
                  fill={isDeviated ? '#f59e0b' : '#2dd4bf'}
                />
              </>
            ) : (
              <circle cx="0" cy="0" r="4" fill="#475569" />
            )}
          </svg>
        </div>

        <div className="flex-1 w-full grid grid-cols-3 gap-2 text-center">
          <div
            className={`p-2.5 rounded-xl ring-1 transition-colors ${
              isPitchAlert ? 'bg-amber-500/12 ring-amber-500/35' : 'bg-[#070b15]/85 ring-white/[0.05]'
            }`}
          >
            <span className="text-[11px] text-slate-400 block">Pitch</span>
            <div className="text-base font-bold tabular-nums text-white mt-0.5">
              {pose ? `${pitch > 0 ? '+' : ''}${pitch.toFixed(1)}°` : '--'}
            </div>
            <span className="text-[11px] text-slate-400 mt-0.5 block truncate">
              {pose ? getPitchLabel(pitch) : 'Standby'}
            </span>
          </div>

          <div
            className={`p-2.5 rounded-xl ring-1 transition-colors ${
              isYawAlert ? 'bg-amber-500/12 ring-amber-500/35' : 'bg-[#070b15]/85 ring-white/[0.05]'
            }`}
          >
            <span className="text-[11px] text-slate-400 block">Yaw</span>
            <div className="text-base font-bold tabular-nums text-white mt-0.5">
              {pose ? `${yaw > 0 ? '+' : ''}${yaw.toFixed(1)}°` : '--'}
            </div>
            <span className="text-[11px] text-slate-400 mt-0.5 block truncate">
              {pose ? getYawLabel(yaw) : 'Standby'}
            </span>
          </div>

          <div className="p-2.5 rounded-xl bg-[#070b15]/85 ring-1 ring-white/[0.05]">
            <span className="text-[11px] text-slate-400 block">Roll</span>
            <div className="text-base font-bold tabular-nums text-white mt-0.5">
              {pose ? `${roll > 0 ? '+' : ''}${roll.toFixed(1)}°` : '--'}
            </div>
            <span className="text-[11px] text-slate-400 mt-0.5 block truncate">Tilt</span>
          </div>
        </div>
      </div>
    </div>
  );
};
