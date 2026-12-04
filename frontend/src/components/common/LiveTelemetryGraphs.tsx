import React, { useMemo, useState } from 'react';
import { Eye, Smile, Activity, Compass, Gauge, ShieldAlert, Clock } from 'lucide-react';
import { TelemetryPoint, RiskLevel, AppRuntimeMode } from '../../types';
import { SparklineChart } from './SparklineChart';
import { HeadPoseTimelineChart } from './HeadPoseTimelineChart';
import { RiskTimelineChart } from './RiskTimelineChart';

interface LiveTelemetryGraphsProps {
  runtimeMode?: AppRuntimeMode;
  history: TelemetryPoint[];
  isActive: boolean;
  isTelemetryFresh: boolean;
  perclosWindowSec: number;
  currentEar: number | null;
  currentMar: number | null;
  currentPerclosPct: number | null;
  perclosValid: boolean;
  currentFps: number | null;
  currentRisk: RiskLevel | 'UNAVAILABLE' | null;
}

const TIME_RANGES: { id: number | null; label: string }[] = [
  { id: 15, label: '15s' },
  { id: 30, label: '30s' },
  { id: 60, label: '60s' },
  { id: null, label: 'All' },
];

export const LiveTelemetryGraphs: React.FC<LiveTelemetryGraphsProps> = ({
  runtimeMode = 'local_backend',
  history,
  isActive,
  isTelemetryFresh,
  perclosWindowSec,
  currentEar,
  currentMar,
  currentPerclosPct,
  perclosValid,
  currentFps,
  currentRisk,
}) => {
  const [rangeSec, setRangeSec] = useState<number | null>(30);

  const windowedHistory = useMemo(() => {
    if (rangeSec === null || history.length === 0) return history;
    const latestT = history[history.length - 1].t;
    const cutoff = latestT - rangeSec;
    return history.filter((pt) => pt.t >= cutoff);
  }, [history, rangeSec]);

  const timestamps = useMemo(() => windowedHistory.map((pt) => pt.t), [windowedHistory]);
  const earSeries = useMemo(() => windowedHistory.map((pt) => pt.ear), [windowedHistory]);
  const marSeries = useMemo(() => windowedHistory.map((pt) => pt.mar), [windowedHistory]);
  const perclosSeries = useMemo(() => windowedHistory.map((pt) => pt.perclos), [windowedHistory]);
  const fpsSeries = useMemo(() => windowedHistory.map((pt) => pt.fps), [windowedHistory]);

  return (
    <section className="space-y-4">
      {/* Graphs Section Header + Time-Range Pills */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-base sm:text-lg font-semibold text-white tracking-tight">
            Real-Time Biometric & Risk Telemetry
          </h2>
          <p className="text-xs text-slate-400">
            {runtimeMode === 'browser' ? 'Interactive on-device telemetry with vigilance thresholds' : 'Interactive WebSocket telemetry with vigilance thresholds'}
          </p>
        </div>

        <div
          role="group"
          aria-label="Live telemetry window"
          className="inline-flex items-center gap-1 bg-[#070c17]/90 p-1 rounded-xl ring-1 ring-white/[0.07] self-start sm:self-auto"
        >
          <Clock className="w-3.5 h-3.5 text-slate-400 ml-2 mr-1" />
          {TIME_RANGES.map((opt) => {
            const active = rangeSec === opt.id;
            return (
              <button
                key={opt.label}
                type="button"
                onClick={() => setRangeSec(opt.id)}
                className={`px-2.5 py-1 rounded-lg text-xs font-medium dg-focus cursor-pointer transition-colors ${
                  active
                    ? 'bg-teal-500/20 text-teal-200 ring-1 ring-teal-400/40'
                    : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* 6 Interactive Live Charts Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {/* 1. EAR */}
        <div className="rounded-2xl dg-glass dg-card-hover p-4 ring-1 ring-white/[0.06] space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="p-1.5 rounded-lg bg-teal-500/12 text-teal-400">
                <Eye className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-xs font-semibold text-white">Eye Aspect Ratio (EAR)</h3>
                <span className="text-[11px] text-slate-400">Bilateral mean openness</span>
              </div>
            </div>
            <span className="text-lg font-bold tabular-nums text-white">
              {currentEar !== null ? currentEar.toFixed(3) : '--'}
            </span>
          </div>

          <SparklineChart
            data={earSeries}
            timestamps={timestamps}
            min={0.05}
            max={0.48}
            decimals={3}
            threshold={0.25}
            thresholdLabel="Closure threshold: 0.250"
            thresholdColor="rgba(245, 158, 11, 0.7)"
            strokeColor={currentEar !== null && currentEar < 0.25 ? '#f59e0b' : '#2dd4bf'}
            fillColor={
              currentEar !== null && currentEar < 0.25
                ? 'rgba(245, 158, 11, 0.22)'
                : 'rgba(45, 212, 191, 0.20)'
            }
          />
        </div>

        {/* 2. MAR */}
        <div className="rounded-2xl dg-glass dg-card-hover p-4 ring-1 ring-white/[0.06] space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="p-1.5 rounded-lg bg-cyan-500/12 text-cyan-400">
                <Smile className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-xs font-semibold text-white">Mouth Aspect Ratio (MAR)</h3>
                <span className="text-[11px] text-slate-400">Yawn aperture index</span>
              </div>
            </div>
            <span className="text-lg font-bold tabular-nums text-white">
              {currentMar !== null ? currentMar.toFixed(3) : '--'}
            </span>
          </div>

          <SparklineChart
            data={marSeries}
            timestamps={timestamps}
            min={0}
            max={1.4}
            decimals={3}
            threshold={0.6}
            thresholdLabel="Yawn threshold: 0.600"
            thresholdColor="rgba(245, 158, 11, 0.7)"
            strokeColor={currentMar !== null && currentMar >= 0.6 ? '#f59e0b' : '#38bdf8'}
            fillColor={
              currentMar !== null && currentMar >= 0.6
                ? 'rgba(245, 158, 11, 0.22)'
                : 'rgba(56, 189, 248, 0.20)'
            }
          />
        </div>

        {/* 3. PERCLOS */}
        <div className="rounded-2xl dg-glass dg-card-hover p-4 ring-1 ring-white/[0.06] space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="p-1.5 rounded-lg bg-emerald-500/12 text-emerald-400">
                <Activity className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-xs font-semibold text-white">
                  PERCLOS ({perclosWindowSec.toFixed(0)}s Window)
                </h3>
                <span className="text-[11px] text-slate-400">Percentage eye closure</span>
              </div>
            </div>
            <span className="text-lg font-bold tabular-nums text-white">
              {currentPerclosPct !== null
                ? `${currentPerclosPct.toFixed(1)}%`
                : isActive && isTelemetryFresh && !perclosValid
                ? 'Warming'
                : '--'}
            </span>
          </div>

          <SparklineChart
            data={perclosSeries}
            timestamps={timestamps}
            min={0}
            max={50}
            decimals={1}
            unit="%"
            thresholds={[
              { value: 15, label: 'Warn 15%', color: 'rgba(245, 158, 11, 0.75)' },
              { value: 30, label: 'High 30%', color: 'rgba(244, 63, 94, 0.8)' },
            ]}
            strokeColor={
              currentPerclosPct !== null && currentPerclosPct >= 30
                ? '#f43f5e'
                : currentPerclosPct !== null && currentPerclosPct >= 15
                ? '#f59e0b'
                : '#10b981'
            }
            fillColor={
              currentPerclosPct !== null && currentPerclosPct >= 30
                ? 'rgba(244, 63, 94, 0.22)'
                : currentPerclosPct !== null && currentPerclosPct >= 15
                ? 'rgba(245, 158, 11, 0.20)'
                : 'rgba(16, 185, 129, 0.18)'
            }
          />
        </div>

        {/* 4. Head Pitch / Yaw / Roll */}
        <div className="rounded-2xl dg-glass dg-card-hover p-4 ring-1 ring-white/[0.06] space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="p-1.5 rounded-lg bg-violet-500/15 text-violet-300">
                <Compass className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-xs font-semibold text-white">Head Orientation Angles</h3>
                <span className="text-[11px] text-slate-400">Pitch, yaw & roll trajectory</span>
              </div>
            </div>
          </div>

          <HeadPoseTimelineChart history={windowedHistory} height={88} />
        </div>

        {/* 5. Processing FPS */}
        <div className="rounded-2xl dg-glass dg-card-hover p-4 ring-1 ring-white/[0.06] space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="p-1.5 rounded-lg bg-violet-500/15 text-violet-300">
                <Gauge className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-xs font-semibold text-white">Pipeline Throughput (FPS)</h3>
                <span className="text-[11px] text-slate-400">Edge inference rate</span>
              </div>
            </div>
            <span className="text-lg font-bold tabular-nums text-white">
              {currentFps !== null && currentFps > 0 ? `${currentFps.toFixed(1)}` : '--'}
            </span>
          </div>

          <SparklineChart
            data={fpsSeries}
            timestamps={timestamps}
            min={0}
            max={35}
            decimals={1}
            unit=" FPS"
            threshold={30}
            thresholdLabel="Target 30 FPS"
            thresholdColor="rgba(167, 139, 250, 0.6)"
            strokeColor="#a78bfa"
            fillColor="rgba(139, 92, 246, 0.22)"
          />
        </div>

        {/* 6. Risk State Transitions */}
        <div className="rounded-2xl dg-glass dg-card-hover p-4 ring-1 ring-white/[0.06] space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="p-1.5 rounded-lg bg-amber-500/12 text-amber-400">
                <ShieldAlert className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-xs font-semibold text-white">Risk State Timeline</h3>
                <span className="text-[11px] text-slate-400">Temporal state progression</span>
              </div>
            </div>
            <span
              className={`text-xs font-semibold px-2 py-0.5 rounded-full ${
                currentRisk === 'HIGH_RISK'
                  ? 'bg-rose-500/15 text-rose-300'
                  : currentRisk === 'WARNING'
                  ? 'bg-amber-500/15 text-amber-300'
                  : currentRisk === 'NORMAL'
                  ? 'bg-emerald-500/15 text-emerald-300'
                  : 'bg-slate-800 text-slate-400'
              }`}
            >
              {currentRisk || 'STANDBY'}
            </span>
          </div>

          <RiskTimelineChart history={windowedHistory} height={88} />
        </div>
      </div>
    </section>
  );
};
