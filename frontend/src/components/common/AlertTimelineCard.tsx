import React from 'react';
import {
  Bell,
  Clock,
  EyeOff,
  Smile,
  Compass,
  ShieldCheck,
  AlertOctagon,
  UserX,
} from 'lucide-react';
import { AlertTransitionEvent } from '../../types';
import {
  formatElapsedDuration,
  formatReasonMeta,
  formatWallClock,
} from '../../utils/riskLabels';

interface AlertTimelineCardProps {
  isActive: boolean;
  alertEvents: AlertTransitionEvent[];
}

function pickEventIcon(reasons: string[] | undefined, currentState: string) {
  if (currentState === 'NORMAL') return ShieldCheck;
  const joined = (reasons || []).join(' ').toLowerCase();
  if (joined.includes('eye') || joined.includes('perclos')) return EyeOff;
  if (joined.includes('yawn')) return Smile;
  if (joined.includes('head')) return Compass;
  if (joined.includes('face')) return UserX;
  return AlertOctagon;
}

export const AlertTimelineCard: React.FC<AlertTimelineCardProps> = ({
  isActive,
  alertEvents,
}) => {
  return (
    <div className="rounded-2xl dg-glass p-5 ring-1 ring-white/[0.06] space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <div className="p-2 rounded-xl bg-teal-500/10 text-teal-400">
            <Bell className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-white">Safety Event Timeline</h3>
            <p className="text-xs text-slate-400">
              Verified risk transitions with elapsed session time
            </p>
          </div>
        </div>
        <span className="text-xs font-medium text-slate-400 tabular-nums px-2.5 py-1 rounded-full bg-white/[0.04]">
          {alertEvents.length} {alertEvents.length === 1 ? 'event' : 'events'}
        </span>
      </div>

      {alertEvents.length === 0 ? (
        <div className="p-5 rounded-xl bg-[#070b15]/80 text-center text-xs text-slate-400">
          {isActive
            ? 'No risk escalations recorded in this session.'
            : 'Start monitoring to view live risk state transitions.'}
        </div>
      ) : (
        <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
          {alertEvents.map((evt, idx) => {
            const isHigh = evt.current_state === 'HIGH_RISK';
            const isWarn = evt.current_state === 'WARNING';
            const wall = formatWallClock(evt.received_at);
            const reasonItems = (evt.reasons || []).map(formatReasonMeta);
            const EventIcon = pickEventIcon(evt.reasons, evt.current_state);

            return (
              <div
                key={`${evt.session_id}-${evt.frame_idx}-${evt.current_state}-${idx}`}
                className={`animate-dg-alert p-3.5 rounded-xl ring-1 flex items-start justify-between gap-4 transition-colors ${
                  isHigh
                    ? 'bg-rose-500/10 ring-rose-500/35'
                    : isWarn
                    ? 'bg-amber-500/10 ring-amber-500/35'
                    : 'bg-emerald-500/10 ring-emerald-500/25'
                }`}
              >
                <div className="flex items-start gap-3 min-w-0">
                  <div
                    className={`p-2 rounded-lg shrink-0 ${
                      isHigh
                        ? 'bg-rose-500/15 text-rose-300'
                        : isWarn
                        ? 'bg-amber-500/15 text-amber-300'
                        : 'bg-emerald-500/15 text-emerald-300'
                    }`}
                  >
                    <EventIcon className="w-4 h-4" />
                  </div>
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-white">
                        {isHigh
                          ? 'High Risk Triggered'
                          : isWarn
                          ? 'Drowsiness / Distraction Warning'
                          : 'Returned to Normal Vigilance'}
                      </span>
                      <span className="text-[11px] text-slate-400 tabular-nums">
                        {evt.previous_state} → {evt.current_state}
                      </span>
                    </div>

                    {reasonItems.length > 0 ? (
                      <div className="mt-1 space-y-0.5">
                        {reasonItems.map((r) => (
                          <p key={r.title} className="text-xs text-slate-300">
                            <span className="font-medium text-white">{r.title}:</span> {r.detail}
                          </p>
                        ))}
                      </div>
                    ) : (
                      <p className="text-xs text-emerald-300/90 mt-1">
                        Driver metrics returned within safe operating bounds.
                      </p>
                    )}
                  </div>
                </div>

                <div className="text-right shrink-0 tabular-nums">
                  <span className="text-xs font-semibold text-slate-200 inline-flex items-center gap-1">
                    <Clock className="w-3 h-3 text-slate-400" />
                    T+ {formatElapsedDuration(evt.timestamp)}
                  </span>
                  <span className="text-[11px] text-slate-400 block mt-0.5">
                    {wall ? `${wall} · ` : ''}#{evt.frame_idx}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
