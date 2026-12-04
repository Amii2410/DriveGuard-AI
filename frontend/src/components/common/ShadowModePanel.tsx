import React, { useState } from 'react';
import { ChevronDown, Cpu, Shield } from 'lucide-react';
import { LiveTelemetryPayload } from '../../types';

interface ShadowModePanelProps {
  isActive: boolean;
  isTelemetryFresh: boolean;
  telemetry: LiveTelemetryPayload | null;
}

export const ShadowModePanel: React.FC<ShadowModePanelProps> = ({
  isActive,
  isTelemetryFresh,
  telemetry,
}) => {
  const [expanded, setExpanded] = useState(false);

  const cnn = isTelemetryFresh ? telemetry?.cnn_shadow ?? null : null;
  const earLeft = isTelemetryFresh ? telemetry?.ear?.left ?? null : null;
  const earRight = isTelemetryFresh ? telemetry?.ear?.right ?? null : null;

  return (
    <div className="rounded-2xl dg-glass ring-1 ring-white/[0.06] overflow-hidden">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
        className="w-full px-5 py-4 flex items-center justify-between text-left hover:bg-white/[0.03] dg-focus transition-colors cursor-pointer"
      >
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="p-2 rounded-xl bg-teal-500/10 text-teal-400 shrink-0">
            <Cpu className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm font-semibold text-white truncate">
                Advanced Diagnostics & Shadow CNN
              </span>
              <span className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-white/[0.06] text-slate-300">
                Passive
              </span>
            </div>
            <p className="text-xs text-slate-400 truncate">
              DriveEyeNet eye-state audit, per-eye EAR, and latency
            </p>
          </div>
        </div>

        <ChevronDown
          className={`w-4 h-4 text-slate-400 shrink-0 transition-transform duration-200 ${
            expanded ? 'rotate-180' : ''
          }`}
        />
      </button>

      {/* Smooth CSS Grid Accordion */}
      <div
        className={`grid transition-[grid-template-rows,opacity] duration-220 ease-out ${
          expanded ? 'grid-rows-[1fr] opacity-100' : 'grid-rows-[0fr] opacity-0'
        }`}
      >
        <div className="overflow-hidden">
          <div className="px-5 pb-5 pt-2 border-t border-white/[0.05] space-y-3 text-xs">
            <div className="flex items-start gap-2 p-3 rounded-xl bg-[#070b15]/90 text-slate-400 leading-relaxed">
              <Shield className="w-4 h-4 text-teal-400 shrink-0 mt-0.5" />
              <span>
                DriveEyeNet (trained on RT-BENE) runs passively in Shadow Mode for concordance auditing only. Alerts are governed strictly by TemporalRiskEngine (no CNN fusion active).
              </span>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 tabular-nums">
              <div className="p-3 rounded-xl bg-[#070b15]/90">
                <span className="text-[11px] text-slate-400 block">Left / Right EAR</span>
                <span className="text-sm font-semibold text-white mt-0.5 block">
                  {earLeft !== null && earRight !== null
                    ? `${earLeft.toFixed(3)} / ${earRight.toFixed(3)}`
                    : '-- / --'}
                </span>
              </div>

              <div className="p-3 rounded-xl bg-[#070b15]/90">
                <span className="text-[11px] text-slate-400 block">CNN Closed Prob</span>
                <span className="text-sm font-semibold text-white mt-0.5 block">
                  {cnn?.prediction !== undefined && cnn.prediction !== null
                    ? `${(cnn.prediction * 100).toFixed(1)}%`
                    : '--'}
                </span>
              </div>

              <div className="p-3 rounded-xl bg-[#070b15]/90">
                <span className="text-[11px] text-slate-400 block">Smoothed CNN</span>
                <span className="text-sm font-semibold text-white mt-0.5 block">
                  {cnn?.smooth_mean !== undefined && cnn.smooth_mean !== null
                    ? `${(cnn.smooth_mean * 100).toFixed(1)}%`
                    : '--'}
                </span>
              </div>

              <div className="p-3 rounded-xl bg-[#070b15]/90">
                <span className="text-[11px] text-slate-400 block">Confidence</span>
                <span className="text-sm font-semibold text-white mt-0.5 block">
                  {cnn?.confidence !== undefined && cnn.confidence !== null
                    ? `${(cnn.confidence * 100).toFixed(0)}%`
                    : '--'}
                </span>
              </div>

              <div className="p-3 rounded-xl bg-[#070b15]/90">
                <span className="text-[11px] text-slate-400 block">EAR vs CNN</span>
                <span
                  className={`text-xs font-semibold mt-0.5 block truncate ${
                    cnn?.is_disagreement ? 'text-amber-300' : 'text-emerald-300'
                  }`}
                >
                  {cnn?.agreement ?? (isActive ? 'Evaluating...' : 'Standby')}
                </span>
              </div>

              <div className="p-3 rounded-xl bg-[#070b15]/90">
                <span className="text-[11px] text-slate-400 block">CNN Latency</span>
                <span className="text-sm font-semibold text-white mt-0.5 block">
                  {cnn?.latency_ms ? `${cnn.latency_ms.toFixed(2)} ms` : '--'}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
