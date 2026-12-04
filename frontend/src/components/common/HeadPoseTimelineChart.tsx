import React, { useState } from 'react';
import { TelemetryPoint } from '../../types';
import { formatElapsedDuration } from '../../utils/riskLabels';

interface HeadPoseTimelineChartProps {
  history: TelemetryPoint[];
  height?: number;
}

const SERIES_META = [
  { key: 'pitch', label: 'Pitch', color: '#38bdf8', limitLabel: '±25°' },
  { key: 'yaw', label: 'Yaw', color: '#2dd4bf', limitLabel: '±30°' },
  { key: 'roll', label: 'Roll', color: '#a78bfa', limitLabel: 'Tilt' },
] as const;

export const HeadPoseTimelineChart: React.FC<HeadPoseTimelineChartProps> = ({
  history,
  height = 108,
}) => {
  const [visible, setVisible] = useState<Record<'pitch' | 'yaw' | 'roll', boolean>>({
    pitch: true,
    yaw: true,
    roll: true,
  });
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 340;
  const padY = 8;
  const min = -45;
  const max = 45;
  const span = max - min;
  const plotH = height - padY * 2;

  const toY = (val: number) => {
    const clamped = Math.max(min, Math.min(max, val));
    return padY + plotH - ((clamped - min) / span) * plotH;
  };

  const total = Math.max(history.length, 2);

  const buildPath = (key: 'pitch' | 'yaw' | 'roll') => {
    const pts: string[] = [];
    history.forEach((pt, idx) => {
      const val = pt[key];
      if (val !== null && val !== undefined && !Number.isNaN(val)) {
        const x = (idx / (total - 1)) * width;
        const y = toY(val);
        pts.push(`${pts.length === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`);
      }
    });
    return pts.length >= 2 ? pts.join(' ') : '';
  };

  const validSamples = history.filter((h) => h.pitch !== null || h.yaw !== null || h.roll !== null).length;

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (history.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = Math.max(0, Math.min(1, (e.clientX - rect.left) / (rect.width || 1)));
    setHoverIdx(Math.min(history.length - 1, Math.max(0, Math.round(relX * (history.length - 1)))));
  };

  const hoveredPoint = hoverIdx !== null && history[hoverIdx] ? history[hoverIdx] : null;
  const hoverX = hoverIdx !== null ? (hoverIdx / (total - 1)) * width : 0;

  return (
    <div className="space-y-2.5 select-none">
      {/* Interactive Legend Toggles */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          {SERIES_META.map((s) => {
            const active = visible[s.key];
            return (
              <button
                key={s.key}
                type="button"
                onClick={() => setVisible((prev) => ({ ...prev, [s.key]: !prev[s.key] }))}
                className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md text-[11px] font-medium dg-focus cursor-pointer transition-opacity ${
                  active ? 'bg-white/[0.06] text-slate-200' : 'bg-white/[0.02] text-slate-500 opacity-55'
                }`}
              >
                <span className="w-2 h-2 rounded-full" style={{ backgroundColor: s.color }} />
                <span>{s.label}</span>
              </button>
            );
          })}
        </div>
        <span className="text-[10px] text-slate-500 tabular-nums">Yaw ±30° · Pitch ±25°</span>
      </div>

      <div className="flex items-stretch gap-2">
        <div className="flex flex-col justify-between text-[10px] text-slate-500 tabular-nums py-0.5 w-8 text-right shrink-0">
          <span>+45°</span>
          <span>0°</span>
          <span>-45°</span>
        </div>

        <div className="relative flex-1 min-w-0">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="w-full overflow-visible cursor-crosshair"
            style={{ height }}
            preserveAspectRatio="none"
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoverIdx(null)}
          >
            {/* Safe Band (+30 / -30) */}
            <rect
              x={0}
              y={toY(30)}
              width={width}
              height={Math.max(1, toY(-30) - toY(30))}
              fill="rgba(45, 212, 191, 0.04)"
            />
            <line x1={0} y1={toY(30)} x2={width} y2={toY(30)} stroke="rgba(245, 158, 11, 0.35)" strokeDasharray="4 4" strokeWidth={1} />
            <line x1={0} y1={toY(0)} x2={width} y2={toY(0)} stroke="rgba(148, 163, 184, 0.14)" strokeWidth={1} />
            <line x1={0} y1={toY(-30)} x2={width} y2={toY(-30)} stroke="rgba(245, 158, 11, 0.35)" strokeDasharray="4 4" strokeWidth={1} />

            {SERIES_META.map((s) => {
              if (!visible[s.key]) return null;
              const d = buildPath(s.key);
              return d ? (
                <path
                  key={s.key}
                  d={d}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={1.85}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              ) : null;
            })}

            {hoveredPoint && (
              <line
                x1={hoverX}
                y1={0}
                x2={hoverX}
                y2={height}
                stroke="rgba(226, 232, 240, 0.25)"
                strokeWidth={1}
              />
            )}
          </svg>

          {hoveredPoint && (
            <div
              className="pointer-events-none absolute -top-8 px-2.5 py-1 rounded-md bg-[#0f172a]/95 text-[10px] font-medium text-white ring-1 ring-white/15 shadow-lg tabular-nums whitespace-nowrap z-20"
              style={{ left: `${Math.min(62, Math.max(4, (hoverX / width) * 100))}%` }}
            >
              P: {hoveredPoint.pitch !== null ? `${hoveredPoint.pitch.toFixed(1)}°` : '--'} · Y:{' '}
              {hoveredPoint.yaw !== null ? `${hoveredPoint.yaw.toFixed(1)}°` : '--'} · R:{' '}
              {hoveredPoint.roll !== null ? `${hoveredPoint.roll.toFixed(1)}°` : '--'} (T+{' '}
              {formatElapsedDuration(hoveredPoint.t)})
            </div>
          )}

          {validSamples < 2 && (
            <div className="absolute inset-0 flex items-center justify-center">
              <span className="text-[11px] text-slate-500 bg-[#070b15]/80 px-2.5 py-1 rounded-full ring-1 ring-white/[0.05]">
                Start monitoring to stream 3D head pose
              </span>
            </div>
          )}
        </div>
      </div>

      <div className="flex items-center justify-between pl-10 text-[10px] text-slate-500 tabular-nums">
        <span>
          {history.length >= 2
            ? `T+ ${formatElapsedDuration(history[0].t)} → ${formatElapsedDuration(
                history[history.length - 1].t
              )}`
            : 'Window idle'}
        </span>
        <span>3D solvePnP orientation</span>
      </div>
    </div>
  );
};
