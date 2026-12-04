import React, { useId, useState } from 'react';
import { formatElapsedDuration } from '../../utils/riskLabels';

export interface ChartThreshold {
  value: number;
  label: string;
  color: string;
}

interface SparklineChartProps {
  data: (number | null)[];
  timestamps?: number[];
  min: number;
  max: number;
  threshold?: number;
  thresholdLabel?: string;
  thresholdColor?: string;
  thresholds?: ChartThreshold[];
  unit?: string;
  decimals?: number;
  strokeColor?: string;
  fillColor?: string;
  height?: number;
  emptyLabel?: string;
}

export const SparklineChart: React.FC<SparklineChartProps> = ({
  data,
  timestamps,
  min,
  max,
  threshold,
  thresholdLabel,
  thresholdColor = 'rgba(245, 158, 11, 0.55)',
  thresholds,
  unit = '',
  decimals = 3,
  strokeColor = '#2dd4bf',
  fillColor = 'rgba(45, 212, 191, 0.20)',
  height = 88,
  emptyLabel = 'Start monitoring to stream live telemetry',
}) => {
  const gradId = useId();
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 280;
  const padY = 8;
  const plotH = height - padY * 2;
  const span = max - min || 1;

  const clampY = (val: number) => {
    const norm = Math.max(0, Math.min(1, (val - min) / span));
    return padY + plotH - norm * plotH;
  };

  const total = Math.max(data.length, 2);
  const plotted: { idx: number; x: number; y: number; val: number }[] = [];
  data.forEach((val, idx) => {
    if (val !== null && val !== undefined && !Number.isNaN(val)) {
      const x = (idx / (total - 1)) * width;
      plotted.push({ idx, x, y: clampY(val), val });
    }
  });

  const linePath =
    plotted.length >= 2
      ? plotted.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ')
      : '';

  const areaPath =
    plotted.length >= 2
      ? `${linePath} L ${plotted[plotted.length - 1].x.toFixed(1)} ${height} L ${plotted[0].x.toFixed(1)} ${height} Z`
      : '';

  const resolvedThresholds: ChartThreshold[] =
    thresholds && thresholds.length > 0
      ? thresholds
      : threshold !== undefined
      ? [{ value: threshold, label: thresholdLabel || `${threshold}${unit}`, color: thresholdColor }]
      : [];

  const midY = padY + plotH / 2;
  const midVal = (min + max) / 2;

  const hoveredPoint =
    hoverIdx !== null && plotted.length > 0
      ? plotted.reduce((best, cur) =>
          Math.abs(cur.idx - hoverIdx) < Math.abs(best.idx - hoverIdx) ? cur : best
        )
      : null;

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (plotted.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = Math.max(0, Math.min(1, (e.clientX - rect.left) / (rect.width || 1)));
    setHoverIdx(Math.round(relX * (total - 1)));
  };

  const startTs = timestamps && timestamps.length > 0 ? timestamps[0] : undefined;
  const endTs = timestamps && timestamps.length > 1 ? timestamps[timestamps.length - 1] : undefined;

  return (
    <div className="relative w-full select-none space-y-1.5">
      <div className="flex items-stretch gap-2">
        {/* Y-Axis Scale Labels */}
        <div className="flex flex-col justify-between text-[10px] text-slate-500 tabular-nums py-0.5 w-8 text-right shrink-0">
          <span>{max.toFixed(decimals === 0 ? 0 : 2)}</span>
          <span>{midVal.toFixed(decimals === 0 ? 0 : 2)}</span>
          <span>{min.toFixed(decimals === 0 ? 0 : 2)}</span>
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
            <defs>
              <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={fillColor} stopOpacity="1" />
                <stop offset="100%" stopColor={fillColor} stopOpacity="0" />
              </linearGradient>
            </defs>

            {/* Top / Mid / Bottom Subtle Gridlines */}
            <line x1={0} y1={padY} x2={width} y2={padY} stroke="rgba(148, 163, 184, 0.06)" strokeWidth={1} />
            <line x1={0} y1={midY} x2={width} y2={midY} stroke="rgba(148, 163, 184, 0.08)" strokeWidth={1} />
            <line
              x1={0}
              y1={height - padY}
              x2={width}
              y2={height - padY}
              stroke="rgba(148, 163, 184, 0.06)"
              strokeWidth={1}
            />

            {/* Threshold Guidelines */}
            {resolvedThresholds.map((th) => {
              const ty = clampY(th.value);
              return (
                <line
                  key={`${th.label}-${th.value}`}
                  x1={0}
                  y1={ty}
                  x2={width}
                  y2={ty}
                  stroke={th.color}
                  strokeWidth={1.1}
                  strokeDasharray="4 4"
                />
              );
            })}

            {/* Area & Line */}
            {areaPath && <path d={areaPath} fill={`url(#${gradId})`} />}
            {linePath && (
              <path
                d={linePath}
                fill="none"
                stroke={strokeColor}
                strokeWidth={2}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            )}

            {/* Hover Crosshair & Active Dot */}
            {hoveredPoint && (
              <>
                <line
                  x1={hoveredPoint.x}
                  y1={0}
                  x2={hoveredPoint.x}
                  y2={height}
                  stroke="rgba(226, 232, 240, 0.25)"
                  strokeWidth={1}
                />
                <circle
                  cx={hoveredPoint.x}
                  cy={hoveredPoint.y}
                  r={4}
                  fill={strokeColor}
                  stroke="#040712"
                  strokeWidth={1.5}
                />
              </>
            )}

            {!hoveredPoint && plotted.length > 0 && (
              <circle
                cx={plotted[plotted.length - 1].x}
                cy={plotted[plotted.length - 1].y}
                r={3}
                fill={strokeColor}
              />
            )}
          </svg>

          {/* Interactive Hover Tooltip */}
          {hoveredPoint && (
            <div
              className="pointer-events-none absolute -top-7 px-2 py-0.5 rounded-md bg-[#0f172a]/95 text-[10px] font-medium text-white ring-1 ring-white/15 shadow-lg tabular-nums whitespace-nowrap z-20"
              style={{
                left: `${Math.min(72, Math.max(4, (hoveredPoint.x / width) * 100))}%`,
              }}
            >
              {hoveredPoint.val.toFixed(decimals)}
              {unit}
              {timestamps && timestamps[hoveredPoint.idx] !== undefined
                ? ` · T+ ${formatElapsedDuration(timestamps[hoveredPoint.idx])}`
                : ''}
            </div>
          )}

          {plotted.length < 2 && (
            <div className="absolute inset-0 flex items-center justify-center">
              <span className="text-[11px] text-slate-500 bg-[#070b15]/80 px-2.5 py-1 rounded-full ring-1 ring-white/[0.05]">
                {emptyLabel}
              </span>
            </div>
          )}
        </div>
      </div>

      {/* X-Axis Timestamps + Threshold Legend */}
      <div className="flex flex-wrap items-center justify-between gap-2 pl-10 text-[10px] text-slate-500 tabular-nums">
        <span>
          {startTs !== undefined && endTs !== undefined
            ? `T+ ${formatElapsedDuration(startTs)} → ${formatElapsedDuration(endTs)}`
            : 'Window idle'}
        </span>
        {resolvedThresholds.length > 0 && (
          <div className="flex flex-wrap items-center gap-2.5">
            {resolvedThresholds.map((th) => (
              <span key={th.label} className="inline-flex items-center gap-1">
                <span
                  className="inline-block w-2.5 h-0.5 rounded-full"
                  style={{ backgroundColor: th.color }}
                />
                <span>{th.label}</span>
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
