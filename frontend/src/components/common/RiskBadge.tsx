import React from 'react';
import { RiskLevel } from '../../types';
import { ShieldCheck, AlertTriangle, AlertOctagon, Power } from 'lucide-react';

interface RiskBadgeProps {
  level: RiskLevel | 'UNAVAILABLE' | null;
  size?: 'sm' | 'md' | 'lg';
  showIcon?: boolean;
}

export const RiskBadge: React.FC<RiskBadgeProps> = ({
  level,
  size = 'md',
  showIcon = true,
}) => {
  const getStyles = () => {
    switch (level) {
      case 'NORMAL':
        return {
          bg: 'bg-emerald-500/15 ring-1 ring-emerald-400/35 text-emerald-300',
          dot: 'bg-emerald-400',
          label: 'Normal Vigilance',
          icon: ShieldCheck,
        };
      case 'WARNING':
        return {
          bg: 'bg-amber-500/15 ring-1 ring-amber-400/45 text-amber-300',
          dot: 'bg-amber-400 animate-ping',
          label: 'Drowsiness Warning',
          icon: AlertTriangle,
        };
      case 'HIGH_RISK':
        return {
          bg: 'bg-rose-500/20 ring-1 ring-rose-500/60 text-rose-300 shadow-lg shadow-rose-500/20',
          dot: 'bg-rose-500 animate-ping',
          label: 'High Risk Alert',
          icon: AlertOctagon,
        };
      case 'UNAVAILABLE':
        return {
          bg: 'bg-amber-500/10 ring-1 ring-amber-500/35 text-amber-300',
          dot: 'bg-amber-400 animate-pulse',
          label: 'Telemetry Unavailable',
          icon: AlertTriangle,
        };
      default:
        return {
          bg: 'bg-slate-800/70 ring-1 ring-white/10 text-slate-300',
          dot: 'bg-slate-500',
          label: 'Standby',
          icon: Power,
        };
    }
  };

  const style = getStyles();
  const Icon = style.icon;

  const sizeClasses = {
    sm: 'px-2.5 py-1 text-xs gap-1.5',
    md: 'px-3.5 py-1.5 text-xs gap-2',
    lg: 'px-4 py-2 text-sm gap-2.5 font-semibold',
  };

  return (
    <div
      className={`inline-flex items-center rounded-full backdrop-blur-md transition-all duration-200 font-semibold ${style.bg} ${sizeClasses[size]}`}
    >
      <span className="relative flex h-2 w-2 shrink-0">
        <span className={`absolute inline-flex h-full w-full rounded-full opacity-75 ${style.dot}`} />
        <span className={`relative inline-flex rounded-full h-2 w-2 ${style.dot.split(' ')[0]}`} />
      </span>
      {showIcon && <Icon className={size === 'lg' ? 'w-4 h-4' : 'w-3.5 h-3.5'} />}
      <span>{style.label}</span>
    </div>
  );
};
