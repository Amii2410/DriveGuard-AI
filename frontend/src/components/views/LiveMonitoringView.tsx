import React from 'react';
import { AppRuntimeMode, SessionStatus, RiskLevel } from '../../types';
import { UseLiveTelemetryReturn } from '../../hooks/useLiveTelemetry';
import { CameraViewport } from '../common/CameraViewport';
import { DriverStatusPanel } from '../common/DriverStatusPanel';
import { HeadPoseGauge } from '../common/HeadPoseGauge';
import { RiskBadge } from '../common/RiskBadge';
import { RiskStatusVisualizer } from '../common/RiskStatusVisualizer';
import { AlertTimelineCard } from '../common/AlertTimelineCard';
import { ShadowModePanel } from '../common/ShadowModePanel';
import { LiveTelemetryGraphs } from '../common/LiveTelemetryGraphs';
import { formatReasonMeta, INGESTION_SOURCES } from '../../utils/riskLabels';
import { RotateCcw, Volume2, VolumeX, Camera, Film, Play, Square } from 'lucide-react';

interface LiveMonitoringViewProps {
  runtimeMode: AppRuntimeMode;
  session: SessionStatus | null;
  onStartSession: (sourceOverride?: string | number) => void;
  onStopSession: () => void;
  actionLoading: boolean;
  telemetryHook: UseLiveTelemetryReturn;
  selectedSource: string | number;
  onSelectSource: (src: string | number) => void;
  onSwitchToDemo?: () => void;
  browserStream?: MediaStream | null;
  browserVideoUrl?: string | null;
  browserPlaybackTimeRef?: React.MutableRefObject<number>;
  onBrowserVideoError?: () => void;
  browserDemoAvailable?: boolean;
  browserVideoRef?: React.RefObject<HTMLVideoElement>;
  browserCanvasRef?: React.RefObject<HTMLCanvasElement>;
  browserOverlay?: boolean;
  onToggleBrowserOverlay?: () => void;
  browserModelLoading?: boolean;
  browserDelegate?: 'GPU' | 'CPU' | null;
  browserLatencyMs?: number | null;
}

export const LiveMonitoringView: React.FC<LiveMonitoringViewProps> = ({
  runtimeMode,
  session,
  onStartSession,
  onStopSession,
  actionLoading,
  telemetryHook,
  selectedSource,
  onSelectSource,
  onSwitchToDemo,
  browserStream,
  browserVideoUrl,
  browserPlaybackTimeRef,
  onBrowserVideoError,
  browserDemoAvailable,
  browserVideoRef,
  browserCanvasRef,
  browserOverlay,
  onToggleBrowserOverlay,
  browserModelLoading,
  browserDelegate,
  browserLatencyMs,
}) => {
  const isBrowserMode = runtimeMode === 'browser';
  const isDemoMode = runtimeMode === 'recorded_demo';
  const isActive = session?.is_active ?? false;
  const {
    wsState,
    telemetry,
    history,
    alertEvents,
    faceLost,
    isCalibrating,
    isStale,
    audioEnabled,
    setAudioEnabled,
    reconnect,
  } = telemetryHook;

  const isTelemetryFresh =
    isActive &&
    (isBrowserMode || wsState === 'CONNECTED') &&
    telemetry !== null &&
    !isStale;

  const authoritativeRisk: RiskLevel | 'UNAVAILABLE' | null = !isActive
    ? null
    : isTelemetryFresh
    ? telemetry.risk_level
    : 'UNAVAILABLE';

  const earMean = isTelemetryFresh ? (telemetry?.ear?.mean ?? null) : null;
  const marValue = isTelemetryFresh ? (telemetry?.mar ?? null) : null;
  const perclosValue = isTelemetryFresh ? (telemetry?.perclos?.value ?? null) : null;
  const perclosPct = perclosValue !== null ? perclosValue * 100 : null;
  const perclosWindowSec = isTelemetryFresh
    ? telemetry?.perclos?.window_duration_sec ?? 10
    : 10;
  const perclosValid = isTelemetryFresh ? Boolean(telemetry?.perclos?.is_valid) : false;
  const headPose = isTelemetryFresh ? (telemetry?.head_pose ?? null) : null;
  const rawFps = isTelemetryFresh && telemetry?.fps ? telemetry.fps : null;
  const fpsDisplay = rawFps !== null ? rawFps.toFixed(1) : '--';
  const activeReasons = isTelemetryFresh ? telemetry?.active_reasons ?? [] : [];

  return (
    <div className="space-y-5">
      {/* Focused Stream Control Header */}
      <div className="animate-dg-enter rounded-2xl dg-surface-elevated px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex items-center gap-2.5">
          <span
            className={`w-2.5 h-2.5 rounded-full ${
              isBrowserMode
                ? isActive
                  ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)]'
                  : 'bg-teal-400'
                : wsState === 'CONNECTED' && !isStale
                ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)]'
                : wsState === 'CONNECTING' || (wsState === 'CONNECTED' && isStale)
                ? 'bg-amber-400 animate-pulse'
                : wsState === 'ERROR'
                ? 'bg-rose-500'
                : 'bg-slate-500'
            }`}
          />
          <span className="text-slate-300 font-medium">
            {isBrowserMode ? (
              <>
                On-Device Vision:{' '}
                <strong className="text-white">
                  {isActive ? `RUNNING (${browserDelegate || 'WASM'})` : 'STANDBY'}
                </strong>
              </>
            ) : isDemoMode ? (
              <>
                Archive Mode: <strong className="text-violet-200">STATIC EVALUATION</strong>
              </>
            ) : (
              <>
                Telemetry Stream:{' '}
                <strong className="text-white">
                  {wsState === 'CONNECTED' && isStale ? 'Stale (>2s)' : wsState}
                </strong>
              </>
            )}
          </span>
          {!isBrowserMode &&
            (wsState === 'ERROR' || wsState === 'DISCONNECTED' || isStale) &&
            isActive && (
              <button
                type="button"
                onClick={reconnect}
                className="inline-flex items-center gap-1 text-teal-400 hover:text-teal-300 underline dg-focus cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" /> Reconnect
              </button>
            )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {!isDemoMode && (
            <div
              role="group"
              aria-label="Stream source"
              className="flex items-center bg-[#060a14]/90 p-1 rounded-xl ring-1 ring-white/[0.07]"
            >
              {INGESTION_SOURCES.map((src) => {
                const selected = selectedSource === src.id;
                return (
                  <button
                    key={String(src.id)}
                    type="button"
                    disabled={isActive || actionLoading}
                    onClick={() => onSelectSource(src.id)}
                    title={isBrowserMode && !src.isWebcam ? `${src.shortLabel} · Run private video analysis` : src.label}
                    className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-medium dg-focus cursor-pointer disabled:cursor-not-allowed ${
                      selected
                        ? 'bg-teal-500/20 text-teal-200 ring-1 ring-teal-400/45'
                        : 'text-slate-400 hover:text-white disabled:opacity-50'
                    }`}
                  >
                    {src.isWebcam ? <Camera className="w-3 h-3" /> : <Film className="w-3 h-3" />}
                    <span className="hidden sm:inline">{src.shortLabel}</span>
                  </button>
                );
              })}
            </div>
          )}

          <button
            type="button"
            onClick={() => setAudioEnabled(!audioEnabled)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl ring-1 dg-btn-press dg-focus cursor-pointer ${
              audioEnabled
                ? 'bg-teal-500/12 ring-teal-500/30 text-teal-300'
                : 'bg-slate-800/80 ring-white/[0.06] text-slate-400'
            }`}
          >
            {audioEnabled ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
            <span>{audioEnabled ? 'Chimes Active' : 'Muted'}</span>
          </button>

          {!isActive ? (
            <button
              type="button"
              onClick={() => onStartSession(selectedSource)}
              disabled={actionLoading || isDemoMode}
              className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-xl bg-gradient-to-r from-teal-400 to-emerald-400 text-slate-950 font-semibold dg-btn-press dg-focus disabled:opacity-45 disabled:cursor-not-allowed cursor-pointer"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>
                {isDemoMode
                  ? 'Archive Mode'
                  : actionLoading
                  ? 'Starting...'
                  : 'Start Monitoring'}
              </span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onStopSession}
              disabled={actionLoading}
              className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-xl bg-rose-600 hover:bg-rose-500 text-white font-semibold dg-btn-press dg-focus disabled:opacity-50 cursor-pointer"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
              <span>{actionLoading ? 'Stopping...' : 'Stop Session'}</span>
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-7 xl:col-span-8 space-y-5">
          <CameraViewport
            runtimeMode={runtimeMode}
            session={session}
            selectedSource={selectedSource}
            onSelectSource={onSelectSource}
            onStartSession={onStartSession}
            onStopSession={onStopSession}
            onSwitchToDemo={onSwitchToDemo}
            isCalibrating={isCalibrating}
            faceLost={faceLost}
            isTelemetryFresh={isTelemetryFresh}
            fpsDisplay={fpsDisplay}
            browserStream={browserStream}
              browserVideoUrl={browserVideoUrl}
              browserPlaybackTimeRef={browserPlaybackTimeRef}
              onBrowserVideoError={onBrowserVideoError}
              browserDemoAvailable={browserDemoAvailable}
            browserVideoRef={browserVideoRef}
            browserCanvasRef={browserCanvasRef}
            browserOverlay={browserOverlay}
            onToggleBrowserOverlay={onToggleBrowserOverlay}
            browserModelLoading={browserModelLoading}
            browserDelegate={browserDelegate}
          />
          <AlertTimelineCard isActive={isActive} alertEvents={alertEvents} />
        </div>

        <div className="lg:col-span-5 xl:col-span-4 space-y-5">
          <div
            className={`rounded-2xl dg-surface-elevated p-5 space-y-4 transition-all ${
              authoritativeRisk === 'HIGH_RISK'
                ? 'ring-2 ring-rose-500/60 animate-glow-red'
                : authoritativeRisk === 'WARNING'
                ? 'ring-2 ring-amber-500/50 animate-glow-amber'
                : ''
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="space-y-1.5">
                <span className="text-xs font-medium text-slate-400 block">Authoritative Risk</span>
                <RiskBadge level={authoritativeRisk} size="sm" />
              </div>
              <RiskStatusVisualizer riskLevel={authoritativeRisk} />
            </div>

            {activeReasons.length > 0 && (
              <div className="space-y-1.5">
                {activeReasons.map((r) => {
                  const meta = formatReasonMeta(r);
                  return (
                    <div key={r} className="p-2.5 rounded-xl bg-[#070b15]/85 text-xs">
                      <span className="font-semibold text-white block">{meta.title}</span>
                      <span className="text-slate-400">{meta.detail}</span>
                    </div>
                  );
                })}
              </div>
            )}

            <div className="grid grid-cols-3 gap-2 pt-1 tabular-nums">
              <div className="p-2.5 rounded-xl bg-[#070b15]/85">
                <span className="text-[11px] text-slate-400 block">EAR</span>
                <span className="text-base font-bold text-white">
                  {earMean !== null ? earMean.toFixed(3) : '--'}
                </span>
              </div>
              <div className="p-2.5 rounded-xl bg-[#070b15]/85">
                <span className="text-[11px] text-slate-400 block">MAR</span>
                <span className="text-base font-bold text-white">
                  {marValue !== null ? marValue.toFixed(3) : '--'}
                </span>
              </div>
              <div className="p-2.5 rounded-xl bg-[#070b15]/85">
                <span className="text-[11px] text-slate-400 block">
                  PERCLOS ({perclosWindowSec.toFixed(0)}s)
                </span>
                <span className="text-base font-bold text-white">
                  {perclosPct !== null ? `${perclosPct.toFixed(1)}%` : '--'}
                </span>
              </div>
            </div>
          </div>

          <DriverStatusPanel
            isActive={isActive}
            isTelemetryFresh={isTelemetryFresh}
            telemetry={telemetry}
          />
          <HeadPoseGauge pose={headPose} />
          <ShadowModePanel
            runtimeMode={runtimeMode}
            isActive={isActive}
            isTelemetryFresh={isTelemetryFresh}
            telemetry={telemetry}
            browserLatencyMs={browserLatencyMs}
          />
        </div>
      </div>

      <LiveTelemetryGraphs
        runtimeMode={runtimeMode}
        history={history}
        isActive={isActive}
        isTelemetryFresh={isTelemetryFresh}
        perclosWindowSec={perclosWindowSec}
        currentEar={earMean}
        currentMar={marValue}
        currentPerclosPct={perclosPct}
        perclosValid={perclosValid}
        currentFps={rawFps}
        currentRisk={authoritativeRisk}
      />
    </div>
  );
};
