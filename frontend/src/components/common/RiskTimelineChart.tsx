import React, { useId, useState } from 'react';
import { RiskLevel, TelemetryPoint } from '../../types';
import { formatElapsedDuration } from '../../utils/riskLabels';

interface RiskTimelineChartProps {
  history: TelemetryPoint[];
  height?: number;
}

const RISK_VALUE: Record<RiskLevel, number> = {
  NORMAL: 0,
  WARNING: 1,
  HIGH_RISK: 2,
};

const RISK_COLOR: Record<RiskLevel, string> = {
  NORMAL: '#10b981',
  WARNING: '#f59e0b',
  HIGH_RISK: '#f43f5e',
};

const RISK_LABEL: Record<RiskLevel, string> = {
  NORMAL: 'Normal',
  WARNING: 'Warning',
  HIGH_RISK: 'High Risk',
};

export const RiskTimelineChart: React.FC<RiskTimelineChartProps> = ({
  history,
  height = 108,
}) => {
  const gradId = useId();
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 340;
  const padY = 10;
  const plotH = height - padY * 2;

  const toY = (risk: RiskLevel) => {
    const val = RISK_VALUE[risk] ?? 0;
    return padY + plotH - (val / 2) * plotH;
  };

  const total = Math.max(history.length, 2);

  // Step path for categorical risk level transitions
  const stepPoints = history.map((pt, idx) => ({
    idx,
    x: (idx / (total - 1)) * width,
    y: toY(pt.risk),
    pt,
  }));

  const stepLinePath = (() => {
    if (stepPoints.length < 2) return '';
    let d = `M ${stepPoints[0].x.toFixed(1)} ${stepPoints[0].y.toFixed(1)}`;
    for (let i = 1; i < stepPoints.length; i += 1) {
      const prev = stepPoints[i - 1];
      const cur = stepPoints[i];
      d += ` L ${cur.x.toFixed(1)} ${prev.y.toFixed(1)} L ${cur.x.toFixed(1)} ${cur.y.toFixed(1)}`;
    }
    return d;
  })();

  const stepAreaPath =
    stepPoints.length >= 2
      ? `${stepLinePath} L ${stepPoints[stepPoints.length - 1].x.toFixed(1)} ${height - padY} L ${stepPoints[0].x.toFixed(1)} ${height - padY} Z`
      : '';

  const transitionNodes = stepPoints.filter(
    (sp, i) => i > 0 && sp.pt.risk !== stepPoints[i - 1].pt.risk
  );

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (stepPoints.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = Math.max(0, Math.min(1, (e.clientX - rect.left) / (rect.width || 1)));
    setHoverIdx(Math.min(stepPoints.length - 1, Math.max(0, Math.round(relX * (stepPoints.length - 1)))));
  };

  const hovered = hoverIdx !== null && stepPoints[hoverIdx] ? stepPoints[hoverIdx] : null;
  const latestRisk = history.length > 0 ? history[history.length - 1].risk : 'NORMAL';

  return (
    <div className="space-y-2.5 select-none">
      <div className="flex items-stretch gap-2">
        <div className="flex flex-col justify-between text-[10px] font-medium py-0.5 w-11 text-right shrink-0">
          <span className="text-rose-400">High</span>
          <span className="text-amber-400">Warn</span>
          <span className="text-emerald-400">Normal</span>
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
                <stop offset="0%" stopColor="#f43f5e" stopOpacity="0.32" />
                <stop offset="50%" stopColor="#f59e0b" stopOpacity="0.22" />
                <stop offset="100%" stopColor="#10b981" stopOpacity="0.06" />
              </linearGradient>
            </defs>

            <line x1={0} y1={toY('HIGH_RISK')} x2={width} y2={toY('HIGH_RISK')} stroke="rgba(244, 63, 94, 0.2)" strokeDasharray="3 4" strokeWidth={1} />
            <line x1={0} y1={toY('WARNING')} x2={width} y2={toY('WARNING')} stroke="rgba(245, 158, 11, 0.2)" strokeDasharray="3 4" strokeWidth={1} />
            <line x1={0} y1={toY('NORMAL')} x2={width} y2={toY('NORMAL')} stroke="rgba(16, 185, 129, 0.2)" strokeWidth={1} />

            {stepAreaPath && <path d={stepAreaPath} fill={`url(#${gradId})`} />}
            {stepLinePath && (
              <path
                d={stepLinePath}
                fill="none"
                stroke={RISK_COLOR[latestRisk]}
                strokeWidth={2}
                strokeLinejoin="round"
              />
            )}

            {transitionNodes.map((node) => (
              <circle
                key={`${node.idx}-${node.pt.t}`}
                cx={node.x}
                cy={node.y}
                r={3.5}
                fill={RISK_COLOR[node.pt.risk]}
                stroke="#040712"
                strokeWidth={1.2}
              />
            ))}

            {hovered && (
              <>
                <line
                  x1={hovered.x}
                  y1={0}
                  x2={hovered.x}
                  y2={height}
                  stroke="rgba(226, 232, 240, 0.25)"
                  strokeWidth={1}
                />
                <circle
                  cx={hovered.x}
                  cy={hovered.y}
                  r={4.2}
                  fill={RISK_COLOR[hovered.pt.risk]}
                  stroke="#040712"
                  strokeWidth={1.5}
                />
              </>
            )}
          </svg>

          {hovered && (
            <div
              className="pointer-events-none absolute -top-7 px-2 py-0.5 rounded-md bg-[#0f172a]/95 text-[10px] font-medium text-white ring-1 ring-white/15 shadow-lg tabular-nums whitespace-nowrap z-20"
              style={{ left: `${Math.min(68, Math.max(4, (hovered.x / width) * 100))}%` }}
            >
              {RISK_LABEL[hovered.pt.risk]} · T+ {formatElapsedDuration(hovered.pt.t)}
            </div>
          )}

          {stepPoints.length < 2 && (
            <div className="absolute inset-0 flex items-center justify-center">
              <span className="text-[11px] text-slate-500 bg-[#070b15]/80 px-2.5 py-1 rounded-full ring-1 ring-white/[0.05]">
                Start monitoring to track state transitions
              </span>
            </div>
          )}
        </div>
      </div>

      <div className="flex items-center justify-between pl-13 text-[10px] text-slate-500 tabular-nums">
        <span className="pl-12">
          {history.length >= 2
            ? `T+ ${formatElapsedDuration(history[0].t)} → ${formatElapsedDuration(
                history[history.length - 1].t
              )}`
            : 'Window idle'}
        </span>
        <span>{transitionNodes.length} transitions in window</span>
      </div>
    </div>
  );
};
