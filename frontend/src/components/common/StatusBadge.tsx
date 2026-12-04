import React from 'react';

interface StatusBadgeProps {
  status: 'online' | 'offline' | 'calibrating' | 'starting' | 'stopped';
  label?: string;
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ status, label }) => {
  const config = {
    online: {
      color: 'bg-emerald-400',
      text: 'text-emerald-400',
      bg: 'bg-emerald-950/30 border-emerald-500/30',
      defaultLabel: 'SYSTEM HEALTHY',
    },
    offline: {
      color: 'bg-rose-500',
      text: 'text-rose-400',
      bg: 'bg-rose-950/30 border-rose-500/30',
      defaultLabel: 'BACKEND OFFLINE',
    },
    calibrating: {
      color: 'bg-cyan-400',
      text: 'text-cyan-400',
      bg: 'bg-cyan-950/30 border-cyan-500/30',
      defaultLabel: 'CALIBRATING (3s)',
    },
    starting: {
      color: 'bg-amber-400',
      text: 'text-amber-400',
      bg: 'bg-amber-950/30 border-amber-500/30',
      defaultLabel: 'STARTING',
    },
    stopped: {
      color: 'bg-slate-500',
      text: 'text-slate-400',
      bg: 'bg-slate-900/50 border-slate-700/50',
      defaultLabel: 'SESSION IDLE',
    },
  }[status];

  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium border ${config.bg} ${config.text}`}
    >
      <span className="relative flex h-1.5 w-1.5">
        {status === 'online' || status === 'calibrating' ? (
          <span className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-75 ${config.color}`} />
        ) : null}
        <span className={`relative inline-flex rounded-full h-1.5 w-1.5 ${config.color}`} />
      </span>
      {label || config.defaultLabel}
    </span>
  );
};
