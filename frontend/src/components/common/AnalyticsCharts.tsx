import React, { useState } from 'react';
import {
  BarChart3,
  Clock,
  ShieldAlert,
  PieChart,
  Activity,
  Camera,
  Film,
  ListChecks,
  Info,
} from 'lucide-react';
import { AnalyticsSummaryData } from '../../types';
import { formatReasonMeta } from '../../utils/riskLabels';

interface AnalyticsChartsProps {
  summary: AnalyticsSummaryData;
}

const formatShortDuration = (sec: number) => {
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${m}m ${s}s`;
};

const formatShortDate = (epochSec: number) =>
  new Date(epochSec * 1000).toLocaleDateString([], { month: 'short', day: 'numeric' });

export const AnalyticsCharts: React.FC<AnalyticsChartsProps> = ({ summary }) => {
  const [hoveredActivityIdx, setHoveredActivityIdx] = useState<number | null>(null);
  const [hoveredDurationIdx, setHoveredDurationIdx] = useState<number | null>(null);
  const [hoveredAlertIdx, setHoveredAlertIdx] = useState<number | null>(null);
  const [hoveredPerclosIdx, setHoveredPerclosIdx] = useState<number | null>(null);

  const daily = summary.daily_activity || [];
  const trends = summary.session_trends || [];
  const reasons = summary.reason_breakdown || [];
  const sourceStats = summary.source_breakdown;
  const stateDur = summary.state_duration_summary;

  // 1. Monitoring Activity by Day
  const maxDailyDur = Math.max(1, ...daily.map((d) => d.duration_seconds));

  // 2. Session Duration Trends
  const maxSessDur = Math.max(1, ...trends.map((t) => t.duration_seconds));

  // 3. Warning vs High-Risk Alert Trend
  const maxSessAlerts = Math.max(1, ...trends.map((t) => t.warning_count + t.high_risk_count));

  // 4. Risk State Duration Donut
  const hasStateDuration =
    stateDur.sessions_with_data > 0 &&
    stateDur.normal_seconds !== null &&
    stateDur.warning_seconds !== null &&
    stateDur.high_risk_seconds !== null;
  const totalStateSec = hasStateDuration
    ? Math.max(
        0.01,
        (stateDur.normal_seconds || 0) +
          (stateDur.warning_seconds || 0) +
          (stateDur.high_risk_seconds || 0)
      )
    : 0;

  // 5. Webcam vs Recorded Video Breakdown Donut
  const totalSrcSessions = Math.max(
    0,
    sourceStats.webcam_sessions + sourceStats.video_sessions
  );
  const webcamPct = totalSrcSessions > 0 ? (sourceStats.webcam_sessions / totalSrcSessions) * 100 : 0;

  // 6. PERCLOS Trends (valid non-null samples only)
  const perclosSessions = trends.filter(
    (s) => s.max_perclos !== null || s.avg_perclos !== null
  );
  const maxPerclosPct = Math.max(
    35,
    ...perclosSessions.map((s) => Math.max((s.max_perclos ?? 0) * 100, (s.avg_perclos ?? 0) * 100))
  );

  const maxReasonCount = Math.max(1, ...reasons.map((r) => r.count));

  const ringRadius = 42;
  const ringCirc = 2 * Math.PI * ringRadius;

  return (
    <div className="space-y-5">
      {/* Row 1: Activity by Day + Session Duration Trend + Warning vs High-Risk Alerts */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* 1. Monitoring Activity Bar Chart */}
        <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-xl bg-teal-500/12 text-teal-400">
                <BarChart3 className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">Monitoring Activity</h3>
                <p className="text-xs text-slate-400">Daily duration & session volume</p>
              </div>
            </div>
            <span className="text-xs text-slate-400 tabular-nums">{daily.length} active days</span>
          </div>

          {daily.length === 0 ? (
            <div className="h-36 flex items-center justify-center text-xs text-slate-500 rounded-xl bg-[#070b15]/75">
              No monitoring activity for selected filters
            </div>
          ) : (
            <div className="relative pt-5">
              {hoveredActivityIdx !== null && daily[hoveredActivityIdx] && (
                <div className="absolute top-0 right-0 px-2.5 py-1 rounded-md bg-[#0f172a]/95 text-[11px] text-white ring-1 ring-white/15 tabular-nums z-10">
                  {daily[hoveredActivityIdx].date}:{' '}
                  {formatShortDuration(daily[hoveredActivityIdx].duration_seconds)} ·{' '}
                  {daily[hoveredActivityIdx].sessions} sessions
                </div>
              )}
              <div className="h-32 flex items-end gap-1.5 pt-2">
                {daily.map((d, i) => {
                  const pct = Math.max(8, (d.duration_seconds / maxDailyDur) * 100);
                  return (
                    <div
                      key={d.date}
                      className="flex-1 h-full flex flex-col justify-end items-center group cursor-pointer"
                      onMouseEnter={() => setHoveredActivityIdx(i)}
                      onMouseLeave={() => setHoveredActivityIdx(null)}
                    >
                      <div
                        className="animate-dg-bar w-full max-w-[26px] rounded-t-md bg-gradient-to-t from-teal-500/75 to-cyan-400/95 group-hover:from-teal-400 group-hover:to-cyan-300 transition-colors"
                        style={{ height: `${pct}%`, animationDelay: `${Math.min(i * 25, 250)}ms` }}
                      />
                    </div>
                  );
                })}
              </div>
              <div className="flex justify-between text-[10px] text-slate-500 mt-2 tabular-nums">
                <span>{daily[0]?.date}</span>
                <span>{daily[daily.length - 1]?.date}</span>
              </div>
            </div>
          )}
        </div>

        {/* 2. Session Duration Trends */}
        <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-xl bg-cyan-500/12 text-cyan-400">
                <Clock className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">Session Duration Trend</h3>
                <p className="text-xs text-slate-400">Chronological session lengths</p>
              </div>
            </div>
            <span className="text-xs text-slate-400 tabular-nums">Last {trends.length}</span>
          </div>

          {trends.length === 0 ? (
            <div className="h-36 flex items-center justify-center text-xs text-slate-500 rounded-xl bg-[#070b15]/75">
              No session duration records available
            </div>
          ) : (
            <div className="relative pt-5">
              {hoveredDurationIdx !== null && trends[hoveredDurationIdx] && (
                <div className="absolute top-0 right-0 px-2.5 py-1 rounded-md bg-[#0f172a]/95 text-[11px] text-white ring-1 ring-white/15 tabular-nums z-10">
                  {trends[hoveredDurationIdx].is_webcam ? 'Webcam' : 'Video'} ·{' '}
                  {formatShortDuration(trends[hoveredDurationIdx].duration_seconds)} ·{' '}
                  {trends[hoveredDurationIdx].frames_processed}f
                </div>
              )}
              <div className="h-32 flex items-end gap-1 pt-2">
                {trends.map((s, i) => {
                  const pct = Math.max(6, (s.duration_seconds / maxSessDur) * 100);
                  return (
                    <div
                      key={s.session_id}
                      className="flex-1 h-full flex flex-col justify-end items-center group cursor-pointer"
                      onMouseEnter={() => setHoveredDurationIdx(i)}
                      onMouseLeave={() => setHoveredDurationIdx(null)}
                    >
                      <div
                        className={`animate-dg-bar w-full max-w-[18px] rounded-t-sm transition-colors ${
                          s.is_webcam
                            ? 'bg-gradient-to-t from-teal-500/70 to-emerald-400/90 group-hover:to-emerald-300'
                            : 'bg-gradient-to-t from-violet-500/70 to-cyan-400/90 group-hover:to-cyan-300'
                        }`}
                        style={{ height: `${pct}%`, animationDelay: `${Math.min(i * 15, 220)}ms` }}
                      />
                    </div>
                  );
                })}
              </div>
              <div className="flex justify-between items-center text-[10px] text-slate-500 mt-2 tabular-nums">
                <span>{formatShortDate(trends[0].start_time)}</span>
                <div className="flex items-center gap-3">
                  <span className="inline-flex items-center gap-1">
                    <span className="w-2 h-2 rounded-full bg-emerald-400" /> Webcam
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="w-2 h-2 rounded-full bg-cyan-400" /> Video
                  </span>
                </div>
                <span>{formatShortDate(trends[trends.length - 1].start_time)}</span>
              </div>
            </div>
          )}
        </div>

        {/* 3. Warning vs High-Risk Alert Trend */}
        <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-xl bg-amber-500/12 text-amber-400">
                <ShieldAlert className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">Warning vs High-Risk Trend</h3>
                <p className="text-xs text-slate-400">Alert escalations per session</p>
              </div>
            </div>
            <span className="text-xs text-slate-400 tabular-nums">
              {summary.total_warnings}W / {summary.total_high_risks}H
            </span>
          </div>

          {trends.length === 0 ? (
            <div className="h-36 flex items-center justify-center text-xs text-slate-500 rounded-xl bg-[#070b15]/75">
              No alert history for selected filters
            </div>
          ) : (
            <div className="relative pt-5">
              {hoveredAlertIdx !== null && trends[hoveredAlertIdx] && (
                <div className="absolute top-0 right-0 px-2.5 py-1 rounded-md bg-[#0f172a]/95 text-[11px] text-white ring-1 ring-white/15 tabular-nums z-10">
                  {trends[hoveredAlertIdx].warning_count} Warn ·{' '}
                  {trends[hoveredAlertIdx].high_risk_count} High Risk
                </div>
              )}
              <div className="h-32 flex items-end gap-1 pt-2">
                {trends.map((s, i) => {
                  const totalA = s.warning_count + s.high_risk_count;
                  const hPct = totalA === 0 ? 4 : Math.max(10, (totalA / maxSessAlerts) * 100);
                  const highShare = totalA > 0 ? (s.high_risk_count / totalA) * 100 : 0;
                  const warnShare = totalA > 0 ? (s.warning_count / totalA) * 100 : 0;
                  return (
                    <div
                      key={s.session_id}
                      className="flex-1 h-full flex flex-col justify-end items-center cursor-pointer"
                      onMouseEnter={() => setHoveredAlertIdx(i)}
                      onMouseLeave={() => setHoveredAlertIdx(null)}
                    >
                      <div
                        className="animate-dg-bar w-full max-w-[18px] rounded-t-sm overflow-hidden flex flex-col justify-end bg-slate-800/70"
                        style={{ height: `${hPct}%`, animationDelay: `${Math.min(i * 15, 220)}ms` }}
                      >
                        {highShare > 0 && (
                          <div className="w-full bg-rose-500/90" style={{ height: `${highShare}%` }} />
                        )}
                        {warnShare > 0 && (
                          <div className="w-full bg-amber-400/90" style={{ height: `${warnShare}%` }} />
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="flex justify-between items-center text-[10px] text-slate-500 mt-2">
                <span className="inline-flex items-center gap-1">
                  <span className="w-2 h-2 rounded-full bg-amber-400" /> Warning
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="w-2 h-2 rounded-full bg-rose-500" /> High Risk
                </span>
                <span className="tabular-nums">{summary.alert_free_sessions} alert-free</span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Row 2: State Duration Donut + Webcam vs Video Breakdown + Alert Breakdown by Trigger Reason */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* 4. Risk State Distribution Donut (Only when genuine duration data exists) */}
        <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-xl bg-emerald-500/12 text-emerald-400">
                <PieChart className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">Risk State Distribution</h3>
                <p className="text-xs text-slate-400">Time spent per vigilance state</p>
              </div>
            </div>
          </div>

          {!hasStateDuration ? (
            <div className="p-4 rounded-xl bg-[#070b15]/85 ring-1 ring-white/[0.05] space-y-2 text-xs">
              <div className="flex items-center gap-2 text-amber-300 font-medium">
                <Info className="w-4 h-4 shrink-0" />
                <span>State-Duration Telemetry Unavailable</span>
              </div>
              <p className="text-slate-400 leading-relaxed">
                {stateDur.legacy_sessions_without_data} historic sessions in this filter only stored aggregate alert counts without per-state dwell times. New monitoring sessions automatically record exact Normal / Warning / High-Risk durations.
              </p>
            </div>
          ) : (
            <div className="flex items-center gap-5">
              <svg width="108" height="108" viewBox="0 0 108 108" className="shrink-0 -rotate-90">
                <circle
                  cx="54"
                  cy="54"
                  r={ringRadius}
                  fill="none"
                  stroke="rgba(148,163,184,0.12)"
                  strokeWidth="12"
                />
                {(() => {
                  const segments = [
                    { val: stateDur.normal_seconds || 0, color: '#10b981' },
                    { val: stateDur.warning_seconds || 0, color: '#f59e0b' },
                    { val: stateDur.high_risk_seconds || 0, color: '#f43f5e' },
                  ];
                  let offsetAcc = 0;
                  return segments.map((seg, idx) => {
                    const frac = seg.val / totalStateSec;
                    const len = frac * ringCirc;
                    const dashOffset = -offsetAcc;
                    offsetAcc += len;
                    return len > 0 ? (
                      <circle
                        key={idx}
                        cx="54"
                        cy="54"
                        r={ringRadius}
                        fill="none"
                        stroke={seg.color}
                        strokeWidth="12"
                        strokeDasharray={`${len} ${ringCirc - len}`}
                        strokeDashoffset={dashOffset}
                        style={{ transition: 'stroke-dasharray 350ms ease, stroke-dashoffset 350ms ease' }}
                      />
                    ) : null;
                  });
                })()}
              </svg>

              <div className="flex-1 space-y-2 text-xs tabular-nums">
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-slate-300">
                    <span className="w-2.5 h-2.5 rounded-full bg-emerald-400" /> Normal
                  </span>
                  <span className="font-semibold text-white">
                    {formatShortDuration(stateDur.normal_seconds || 0)}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-slate-300">
                    <span className="w-2.5 h-2.5 rounded-full bg-amber-400" /> Warning
                  </span>
                  <span className="font-semibold text-white">
                    {formatShortDuration(stateDur.warning_seconds || 0)}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-slate-300">
                    <span className="w-2.5 h-2.5 rounded-full bg-rose-500" /> High Risk
                  </span>
                  <span className="font-semibold text-white">
                    {formatShortDuration(stateDur.high_risk_seconds || 0)}
                  </span>
                </div>
                <p className="text-[11px] text-slate-500 pt-1">
                  Based on {stateDur.sessions_with_data} session(s) with state-duration tracking
                  {stateDur.legacy_sessions_without_data > 0
                    ? ` · ${stateDur.legacy_sessions_without_data} legacy omitted`
                    : ''}
                </p>
              </div>
            </div>
          )}
        </div>

        {/* 5. Webcam vs Recorded Video Breakdown */}
        <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-xl bg-violet-500/15 text-violet-300">
                <Camera className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">Source Mix</h3>
                <p className="text-xs text-slate-400">Webcam vs recorded benchmark feeds</p>
              </div>
            </div>
          </div>

          {totalSrcSessions === 0 ? (
            <div className="h-28 flex items-center justify-center text-xs text-slate-500 rounded-xl bg-[#070b15]/75">
              No source records available
            </div>
          ) : (
            <div className="flex items-center gap-5">
              <div className="relative shrink-0">
                <svg width="108" height="108" viewBox="0 0 108 108" className="-rotate-90">
                  <circle
                    cx="54"
                    cy="54"
                    r={ringRadius}
                    fill="none"
                    stroke="#8b5cf6"
                    strokeOpacity="0.45"
                    strokeWidth="12"
                  />
                  <circle
                    cx="54"
                    cy="54"
                    r={ringRadius}
                    fill="none"
                    stroke="#2dd4bf"
                    strokeWidth="12"
                    strokeDasharray={`${(webcamPct / 100) * ringCirc} ${ringCirc}`}
                    style={{ transition: 'stroke-dasharray 350ms ease' }}
                  />
                </svg>
                <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
                  <span className="text-sm font-bold text-white tabular-nums">
                    {webcamPct.toFixed(0)}%
                  </span>
                  <span className="text-[10px] text-slate-400">Webcam</span>
                </div>
              </div>

              <div className="flex-1 space-y-2.5 text-xs tabular-nums">
                <div className="p-2.5 rounded-xl bg-[#070b15]/85 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-teal-300 font-medium">
                    <Camera className="w-3.5 h-3.5" /> Webcam
                  </span>
                  <span className="text-slate-200 font-semibold">
                    {sourceStats.webcam_sessions} · {formatShortDuration(sourceStats.webcam_duration_sec)}
                  </span>
                </div>
                <div className="p-2.5 rounded-xl bg-[#070b15]/85 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-violet-300 font-medium">
                    <Film className="w-3.5 h-3.5" /> Recorded Video
                  </span>
                  <span className="text-slate-200 font-semibold">
                    {sourceStats.video_sessions} · {formatShortDuration(sourceStats.video_duration_sec)}
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* 6. Alert Breakdown by Actual Trigger Reason */}
        <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-xl bg-rose-500/12 text-rose-400">
                <ListChecks className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">Alert Trigger Breakdown</h3>
                <p className="text-xs text-slate-400">Recorded transition causes</p>
              </div>
            </div>
            <span className="text-xs text-slate-400 tabular-nums">{reasons.length} types</span>
          </div>

          {reasons.length === 0 ? (
            <div className="h-28 flex items-center justify-center text-xs text-slate-500 rounded-xl bg-[#070b15]/75">
              No escalated trigger reasons recorded in scope
            </div>
          ) : (
            <div className="space-y-2.5 max-h-40 overflow-y-auto pr-1">
              {reasons.slice(0, 6).map((item) => {
                const meta = formatReasonMeta(item.reason);
                const barPct = Math.max(8, (item.count / maxReasonCount) * 100);
                return (
                  <div key={item.reason} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="text-slate-200 font-medium truncate pr-2">{meta.title}</span>
                      <span className="text-slate-400 tabular-nums font-semibold shrink-0">
                        {item.count}
                      </span>
                    </div>
                    <div className="h-1.5 w-full rounded-full bg-slate-800/80 overflow-hidden">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-amber-400 to-rose-400"
                        style={{ width: `${barPct}%`, transition: 'width 320ms ease' }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Row 3: Average & Maximum PERCLOS Trends Across Sessions */}
      <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-xl bg-teal-500/12 text-teal-400">
              <Activity className="w-4 h-4" />
            </div>
            <div>
              <h3 className="text-sm font-semibold text-white">
                Average & Peak PERCLOS Across Sessions
              </h3>
              <p className="text-xs text-slate-400">
                Genuine recorded eye-closure percentages (sessions without valid PERCLOS are omitted, not plotted as zero)
              </p>
            </div>
          </div>
          <div className="flex items-center gap-4 text-xs text-slate-400">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-rose-400" /> Peak PERCLOS
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-teal-400" /> Avg PERCLOS
            </span>
          </div>
        </div>

        {perclosSessions.length < 1 ? (
          <div className="h-28 flex items-center justify-center text-xs text-slate-500 rounded-xl bg-[#070b15]/75">
            Insufficient valid PERCLOS session aggregates in selected filter
          </div>
        ) : (
          <div className="relative pt-5">
            {hoveredPerclosIdx !== null && perclosSessions[hoveredPerclosIdx] && (
              <div className="absolute top-0 right-0 px-2.5 py-1 rounded-md bg-[#0f172a]/95 text-[11px] text-white ring-1 ring-white/15 tabular-nums z-10">
                {formatShortDate(perclosSessions[hoveredPerclosIdx].start_time)} · Peak:{' '}
                {perclosSessions[hoveredPerclosIdx].max_perclos !== null
                  ? `${((perclosSessions[hoveredPerclosIdx].max_perclos || 0) * 100).toFixed(1)}%`
                  : 'N/A'}{' '}
                · Avg:{' '}
                {perclosSessions[hoveredPerclosIdx].avg_perclos !== null
                  ? `${((perclosSessions[hoveredPerclosIdx].avg_perclos || 0) * 100).toFixed(1)}%`
                  : 'Unavailable (legacy)'}
              </div>
            )}

            <div className="relative h-32 flex items-end gap-2 pt-2 border-b border-white/[0.06]">
              {/* 15% Warning & 30% High Risk Horizontal Lines */}
              <div
                className="pointer-events-none absolute inset-x-0 border-t border-dashed border-amber-400/45"
                style={{ bottom: `${(15 / maxPerclosPct) * 100}%` }}
              >
                <span className="text-[10px] text-amber-400/80 pl-1">15% Warn</span>
              </div>
              <div
                className="pointer-events-none absolute inset-x-0 border-t border-dashed border-rose-400/50"
                style={{ bottom: `${(30 / maxPerclosPct) * 100}%` }}
              >
                <span className="text-[10px] text-rose-400/85 pl-1">30% High</span>
              </div>

              {perclosSessions.map((s, idx) => {
                const maxPct = s.max_perclos !== null ? (s.max_perclos * 100) / maxPerclosPct * 100 : 0;
                const avgPct = s.avg_perclos !== null ? (s.avg_perclos * 100) / maxPerclosPct * 100 : 0;
                return (
                  <div
                    key={s.session_id}
                    className="flex-1 h-full flex items-end justify-center gap-0.5 cursor-pointer z-10"
                    onMouseEnter={() => setHoveredPerclosIdx(idx)}
                    onMouseLeave={() => setHoveredPerclosIdx(null)}
                  >
                    {s.max_perclos !== null && (
                      <div
                        className="animate-dg-bar w-2.5 rounded-t bg-rose-400/85 hover:bg-rose-300 transition-colors"
                        style={{ height: `${Math.max(4, maxPct)}%` }}
                      />
                    )}
                    {s.avg_perclos !== null && (
                      <div
                        className="animate-dg-bar w-2.5 rounded-t bg-teal-400/85 hover:bg-teal-300 transition-colors"
                        style={{ height: `${Math.max(4, avgPct)}%` }}
                      />
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
