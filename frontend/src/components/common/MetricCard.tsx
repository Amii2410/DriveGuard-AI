import React from 'react';
import { LucideIcon } from 'lucide-react';

interface MetricCardProps {
  title: string;
  value: string | number | null;
  unit?: string;
  icon: LucideIcon;
  threshold?: string;
  status?: 'normal' | 'warning' | 'danger' | 'neutral';
  progress?: number; // 0 to 100
  secondaryLabel?: string;
  subtext?: string;
}

export const MetricCard: React.FC<MetricCardProps> = ({
  title,
  value,
  unit,
  icon: Icon,
  threshold,
  status = 'neutral',
  progress,
  secondaryLabel,
  subtext,
}) => {
  const statusStyles = {
    normal: {
      border: 'border-slate-800 hover:border-cyan-500/40',
      iconBg: 'bg-cyan-950/40 text-cyan-400 border-cyan-500/30',
      progressBg: 'bg-cyan-500',
      badge: 'text-cyan-400 bg-cyan-950/30 border-cyan-500/20',
    },
    warning: {
      border: 'border-amber-500/40 shadow-[0_0_15px_rgba(245,158,11,0.15)]',
      iconBg: 'bg-amber-950/40 text-amber-400 border-amber-500/30',
      progressBg: 'bg-amber-500',
      badge: 'text-amber-400 bg-amber-950/30 border-amber-500/20',
    },
    danger: {
      border: 'border-rose-500/50 shadow-[0_0_15px_rgba(244,63,94,0.2)]',
      iconBg: 'bg-rose-950/40 text-rose-400 border-rose-500/30',
      progressBg: 'bg-rose-500',
      badge: 'text-rose-400 bg-rose-950/30 border-rose-500/20',
    },
    neutral: {
      border: 'border-slate-800 hover:border-slate-700',
      iconBg: 'bg-slate-900 text-slate-400 border-slate-700',
      progressBg: 'bg-slate-600',
      badge: 'text-slate-400 bg-slate-900 border-slate-800',
    },
  }[status];

  return (
    <div
      className={`rounded-xl bg-slate-900/80 p-5 border backdrop-blur-md transition-all duration-300 relative overflow-hidden group ${statusStyles.border}`}
    >
      <div className="flex items-start justify-between">
        <div className="flex items-center gap-3">
          <div className={`p-2.5 rounded-lg border ${statusStyles.iconBg}`}>
            <Icon className="w-5 h-5" />
          </div>
          <div>
            <span className="text-xs font-semibold tracking-wider text-slate-400 uppercase">
              {title}
            </span>
            {secondaryLabel && (
              <span className={`ml-2 text-[10px] px-1.5 py-0.5 rounded border font-medium ${statusStyles.badge}`}>
                {secondaryLabel}
              </span>
            )}
          </div>
        </div>
        {threshold && (
          <span className="text-[11px] font-mono text-slate-400 bg-slate-950/60 px-2 py-0.5 rounded border border-slate-800">
            {threshold}
          </span>
        )}
      </div>

      <div className="mt-4 flex items-baseline gap-2">
        <span className="text-3xl font-bold font-mono text-white tracking-tight">
          {value !== null && value !== undefined ? value : '--'}
        </span>
        {unit && <span className="text-sm font-medium text-slate-400">{unit}</span>}
      </div>

      {progress !== undefined && (
        <div className="mt-3">
          <div className="w-full bg-slate-950/80 h-1.5 rounded-full overflow-hidden border border-slate-800">
            <div
              className={`h-full rounded-full transition-all duration-300 ${statusStyles.progressBg}`}
              style={{ width: `${Math.min(100, Math.max(0, progress))}%` }}
            />
          </div>
        </div>
      )}

      {subtext && (
        <p className="mt-2.5 text-xs text-slate-400 leading-relaxed font-sans line-clamp-1">
          {subtext}
        </p>
      )}
    </div>
  );
};
