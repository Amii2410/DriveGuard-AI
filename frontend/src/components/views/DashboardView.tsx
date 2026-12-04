import React from 'react';
import {
  Camera,
  Film,
  Play,
  Square,
  Volume2,
  VolumeX,
  RotateCcw,
  Clock,
  Layers,
  Gauge,
  ShieldAlert,
  Radio,
  Cpu,
} from 'lucide-react';
import { AppRuntimeMode, SessionStatus, RiskLevel } from '../../types';
import { UseLiveTelemetryReturn } from '../../hooks/useLiveTelemetry';
import { RiskBadge } from '../common/RiskBadge';
import { RiskStatusVisualizer } from '../common/RiskStatusVisualizer';
import { CameraViewport } from '../common/CameraViewport';
import { DriverStatusPanel } from '../common/DriverStatusPanel';
import { HeadPoseGauge } from '../common/HeadPoseGauge';
import { AlertTimelineCard } from '../common/AlertTimelineCard';
import { ShadowModePanel } from '../common/ShadowModePanel';
import { LiveTelemetryGraphs } from '../common/LiveTelemetryGraphs';
import {
  INGESTION_SOURCES,
  formatElapsedDuration,
  formatReasonMeta,
} from '../../utils/riskLabels';

interface DashboardViewProps {
  runtimeMode: AppRuntimeMode;
  session: SessionStatus | null;
  onStartSession: (sourceOverride?: string | number) => void;
  onStopSession: () => void;
  actionLoading: boolean;
  onNavigateToLive: () => void;
  telemetryHook: UseLiveTelemetryReturn;
  selectedSource: string | number;
  onSelectSource: (src: string | number) => void;
  onSwitchToDemo?: () => void;
  browserStream?: MediaStream | null;
  browserVideoRef?: React.RefObject<HTMLVideoElement>;
  browserCanvasRef?: React.RefObject<HTMLCanvasElement>;
  browserOverlay?: boolean;
  onToggleBrowserOverlay?: () => void;
  browserModelLoading?: boolean;
  browserDelegate?: 'GPU' | 'CPU' | null;
  browserLatencyMs?: number | null;
}

export const DashboardView: React.FC<DashboardViewProps> = ({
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
  browserVideoRef,
  browserCanvasRef,
  browserOverlay,
  onToggleBrowserOverlay,
  browserModelLoading,
  browserDelegate,
  browserLatencyMs = null,
}) => {
  const isBrowserMode = runtimeMode === 'browser';
  const isDemoMode = runtimeMode === 'recorded_demo';
  const isActive = session?.is_active ?? false;
  const {
    wsState,
    telemetry,
    history,
    alertEvents,
    alertCounts,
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
  const marVal = isTelemetryFresh ? (telemetry?.mar ?? null) : null;
  const perclosRaw = isTelemetryFresh ? (telemetry?.perclos?.value ?? null) : null;
  const perclosPct = perclosRaw !== null ? perclosRaw * 100 : null;
  const perclosWindowSec = isTelemetryFresh
    ? telemetry?.perclos?.window_duration_sec ?? 10
    : 10;
  const perclosValid = isTelemetryFresh ? Boolean(telemetry?.perclos?.is_valid) : false;

  const headPose = isTelemetryFresh ? (telemetry?.head_pose ?? null) : null;
  const rawFps = isTelemetryFresh && telemetry?.fps ? telemetry.fps : null;
  const fpsVal = rawFps !== null ? rawFps.toFixed(1) : '--';
  const frameVal =
    isTelemetryFresh && telemetry?.frame_idx !== undefined
      ? telemetry.frame_idx
      : session?.frames_processed && isActive
      ? session.frames_processed
      : null;
  const elapsedDisplay = isTelemetryFresh
    ? formatElapsedDuration(telemetry?.timestamp)
    : session?.elapsed_seconds
    ? formatElapsedDuration(session.elapsed_seconds)
    : '00:00';

  const activeReasons = isTelemetryFresh ? telemetry?.active_reasons ?? [] : [];
  const reasonDescriptions = activeReasons.map(formatReasonMeta);

  const activeSourceLabel = isDemoMode
    ? 'YawDD Recorded Archive'
    : isBrowserMode
    ? `Browser Webcam${browserDelegate ? ` (${browserDelegate})` : ''}`
    : isActive
    ? session?.is_webcam
      ? 'Webcam · Device 0'
      : session?.source?.split('/').pop() || 'Recorded Clip'
    : INGESTION_SOURCES.find((s) => s.id === selectedSource)?.shortLabel || 'Webcam';

  return (
    <div className="space-y-5">
      {/* Top Cockpit Command Bar */}
      <div className="animate-dg-enter rounded-2xl dg-surface-elevated p-4 sm:p-5 flex flex-col xl:flex-row xl:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-xl sm:text-2xl font-bold tracking-tight text-white">
              DriveGuard Cockpit
            </h1>
            <RiskBadge level={authoritativeRisk} size="sm" />
            <span
              className={`text-[11px] font-medium px-2.5 py-0.5 rounded-full ring-1 ${
                isBrowserMode
                  ? 'bg-teal-500/12 text-teal-200 ring-teal-400/30'
                  : isDemoMode
                  ? 'bg-violet-500/12 text-violet-200 ring-violet-400/30'
                  : 'bg-cyan-500/12 text-cyan-200 ring-cyan-400/30'
              }`}
            >
              {isBrowserMode
                ? 'Browser AI · On-Device WASM'
                : isDemoMode
                ? 'Recorded Evaluation Archive'
                : 'Local Python Edge'}
            </span>
            {!isBrowserMode && isActive && (isStale || wsState === 'ERROR') && (
              <button
                type="button"
                onClick={reconnect}
                className="inline-flex items-center gap-1 text-xs font-medium text-teal-300 hover:text-teal-200 dg-focus cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Reconnect
              </button>
            )}
          </div>
          <p className="text-xs sm:text-sm text-slate-400">
            {isBrowserMode
              ? 'On-device MediaPipe Face Landmarker WASM + deterministic TemporalRiskEngine running privately inside your browser.'
              : 'Edge AI driver monitoring · MediaPipe FaceMesh landmarks, deterministic temporal safety rules & Shadow CNN audit.'}
          </p>
        </div>

        {/* Source Picker + Audio + Single Primary Monitoring Action */}
        <div className="flex flex-wrap items-center gap-2.5">
          {isBrowserMode ? (
            <div className="inline-flex items-center gap-2 px-3 py-2 rounded-xl bg-[#060a14]/90 ring-1 ring-white/[0.07] text-xs text-teal-200 font-medium">
              <Camera className="w-3.5 h-3.5 text-teal-400" />
              <span>Browser Webcam</span>
            </div>
          ) : (
            !isDemoMode && (
              <div
                role="group"
                aria-label="Video Source Selection"
                className="flex items-center bg-[#060a14]/90 p-1 rounded-xl ring-1 ring-white/[0.07] overflow-x-auto max-w-full"
              >
                {INGESTION_SOURCES.map((src) => {
                  const selected = selectedSource === src.id;
                  return (
                    <button
                      key={String(src.id)}
                      type="button"
                      disabled={isActive}
                      onClick={() => onSelectSource(src.id)}
                      title={src.label}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap dg-btn-press dg-focus cursor-pointer disabled:cursor-not-allowed ${
                        selected
                          ? 'bg-teal-500/20 text-teal-200 ring-1 ring-teal-400/45 shadow-sm'
                          : 'text-slate-400 hover:text-slate-100 disabled:opacity-50'
                      }`}
                    >
                      {src.isWebcam ? (
                        <Camera className="w-3.5 h-3.5" />
                      ) : (
                        <Film className="w-3.5 h-3.5" />
                      )}
                      <span>{src.shortLabel}</span>
                    </button>
                  );
                })}
              </div>
            )
          )}

          <button
            type="button"
            onClick={() => setAudioEnabled(!audioEnabled)}
            className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium ring-1 dg-btn-press dg-focus cursor-pointer ${
              audioEnabled
                ? 'bg-teal-500/12 text-teal-300 ring-teal-500/30 hover:bg-teal-500/20'
                : 'bg-slate-800/70 text-slate-400 ring-white/[0.06] hover:text-slate-200'
            }`}
            title="Toggle browser audio alert chimes"
          >
            {audioEnabled ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
            <span className="hidden sm:inline">{audioEnabled ? 'Audio On' : 'Muted'}</span>
          </button>

          {!isActive ? (
            <button
              type="button"
              onClick={() => onStartSession(selectedSource)}
              disabled={actionLoading || isDemoMode}
              title={
                isDemoMode
                  ? 'Switch to Browser AI or Local Python in the sidebar to start webcam monitoring'
                  : undefined
              }
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-teal-400 via-cyan-400 to-emerald-400 hover:from-teal-300 hover:to-emerald-300 text-slate-950 font-semibold text-sm shadow-lg shadow-teal-500/25 dg-btn-press dg-focus disabled:opacity-45 disabled:cursor-not-allowed cursor-pointer"
            >
              <Play className="w-4 h-4 fill-current" />
              <span>
                {isDemoMode
                  ? 'Archive Mode Active'
                  : actionLoading
                  ? 'Starting...'
                  : isBrowserMode
                  ? 'Start Webcam AI'
                  : 'Start Monitoring'}
              </span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onStopSession}
              disabled={actionLoading}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-rose-600 to-rose-500 hover:from-rose-500 hover:to-rose-400 text-white font-semibold text-sm shadow-lg shadow-rose-600/25 dg-btn-press dg-focus disabled:opacity-50 cursor-pointer"
            >
              <Square className="w-4 h-4 fill-current" />
              <span>{actionLoading ? 'Stopping...' : 'Stop Session'}</span>
            </button>
          )}
        </div>
      </div>

      {/* Asymmetric Bento Telemetry Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <div
          style={{ animationDelay: '0ms' }}
          className="animate-dg-enter rounded-2xl dg-glass dg-card-hover p-4 ring-1 ring-white/[0.06] flex items-center justify-between gap-3"
        >
          <div className="min-w-0">
            <span className="text-xs font-medium text-slate-400 block">Session Duration</span>
            <span className="text-xl sm:text-2xl font-bold tabular-nums text-white mt-0.5 block">
              {elapsedDisplay}
            </span>
            <span className="text-[11px] text-slate-400 block truncate mt-0.5">
              {activeSourceLabel}
            </span>
          </div>
          <div className="p-3 rounded-xl bg-cyan-500/12 text-cyan-400 shrink-0">
            <Clock className="w-5 h-5" />
          </div>
        </div>

        <div
          style={{ animationDelay: '45ms' }}
          className="animate-dg-enter rounded-2xl dg-glass dg-card-hover p-4 ring-1 ring-white/[0.06] flex items-center justify-between gap-3"
        >
          <div className="min-w-0">
            <span className="text-xs font-medium text-slate-400 block">Processing Speed</span>
            <span className="text-xl sm:text-2xl font-bold tabular-nums text-white mt-0.5 block">
              {fpsVal === '--' ? '--' : `${fpsVal} FPS`}
            </span>
            <span className="text-[11px] text-slate-400 block truncate mt-0.5">
              {frameVal !== null ? `${frameVal} frames analyzed` : 'On-device vision loop'}
            </span>
          </div>
          <div className="p-3 rounded-xl bg-violet-500/12 text-violet-300 shrink-0">
            <Gauge className="w-5 h-5" />
          </div>
        </div>

        <div
          style={{ animationDelay: '90ms' }}
          className="animate-dg-enter rounded-2xl dg-glass dg-card-hover p-4 ring-1 ring-white/[0.06] flex items-center justify-between gap-3"
        >
          <div className="min-w-0">
            <span className="text-xs font-medium text-slate-400 block">Session Alerts</span>
            <span
              className={`text-xl sm:text-2xl font-bold tabular-nums mt-0.5 block ${
                alertCounts.highRisks > 0
                  ? 'text-rose-400'
                  : alertCounts.warnings > 0
                  ? 'text-amber-300'
                  : 'text-white'
              }`}
            >
              {isActive ? alertCounts.total : '--'}
            </span>
            <span className="text-[11px] text-slate-400 block truncate mt-0.5 tabular-nums">
              {isActive
                ? `${alertCounts.warnings} Warn · ${alertCounts.highRisks} High Risk`
                : 'No active session'}
            </span>
          </div>
          <div
            className={`p-3 rounded-xl shrink-0 ${
              alertCounts.highRisks > 0
                ? 'bg-rose-500/15 text-rose-400'
                : alertCounts.warnings > 0
                ? 'bg-amber-500/15 text-amber-400'
                : 'bg-teal-500/12 text-teal-400'
            }`}
          >
            <ShieldAlert className="w-5 h-5" />
          </div>
        </div>

        <div
          style={{ animationDelay: '135ms' }}
          className="animate-dg-enter rounded-2xl dg-glass dg-card-hover p-4 ring-1 ring-white/[0.06] flex items-center justify-between gap-3"
        >
          <div className="min-w-0">
            <span className="text-xs font-medium text-slate-400 block">
              {isBrowserMode ? 'Inference Engine' : 'Telemetry Stream'}
            </span>
            <span
              className={`text-xl sm:text-2xl font-bold mt-0.5 block ${
                isTelemetryFresh
                  ? 'text-emerald-400'
                  : isStale
                  ? 'text-amber-300'
                  : 'text-slate-200'
              }`}
            >
              {!isActive
                ? 'Standby'
                : isTelemetryFresh
                ? 'Live'
                : isStale
                ? 'Stale'
                : 'Syncing'}
            </span>
            <span className="text-[11px] text-slate-400 block truncate mt-0.5 flex items-center gap-1.5">
              {isBrowserMode ? (
                <>
                  <Cpu className="w-3 h-3 text-teal-400 shrink-0" />
                  <span>
                    {browserLatencyMs !== null
                      ? `${browserLatencyMs.toFixed(1)} ms / frame`
                      : 'Local WASM ready'}
                  </span>
                </>
              ) : (
                <>
                  <Layers className="w-3 h-3 text-teal-400 shrink-0" />
                  <span>{isActive ? `WS ${wsState.toLowerCase()}` : 'Ready to stream'}</span>
                </>
              )}
            </span>
          </div>
          <div className="p-3 rounded-xl bg-emerald-500/12 text-emerald-400 shrink-0 relative">
            {isTelemetryFresh && (
              <span className="absolute top-1.5 right-1.5 h-2 w-2 rounded-full bg-emerald-400 animate-ping" />
            )}
            <Radio className="w-5 h-5" />
          </div>
        </div>
      </div>

      {/* Main Hero Cockpit */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-7 xl:col-span-8 space-y-5">
          <div className="animate-dg-enter" style={{ animationDelay: '60ms' }}>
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
              fpsDisplay={fpsVal}
              browserStream={browserStream}
              browserVideoRef={browserVideoRef}
              browserCanvasRef={browserCanvasRef}
              browserOverlay={browserOverlay}
              onToggleBrowserOverlay={onToggleBrowserOverlay}
              browserModelLoading={browserModelLoading}
              browserDelegate={browserDelegate}
            />
          </div>

          <div className="animate-dg-enter" style={{ animationDelay: '120ms' }}>
            <AlertTimelineCard isActive={isActive} alertEvents={alertEvents} />
          </div>
        </div>

        <div className="lg:col-span-5 xl:col-span-4 space-y-5">
          <div
            style={{ animationDelay: '90ms' }}
            className={`animate-dg-enter rounded-2xl dg-surface-elevated p-5 transition-all duration-250 space-y-4 ${
              authoritativeRisk === 'HIGH_RISK'
                ? 'ring-2 ring-rose-500/60 animate-glow-red'
                : authoritativeRisk === 'WARNING'
                ? 'ring-2 ring-amber-500/50 animate-glow-amber'
                : authoritativeRisk === 'NORMAL'
                ? 'ring-1 ring-emerald-500/30'
                : ''
            }`}
          >
            <div className="flex items-center justify-between gap-3">
              <div className="space-y-1.5">
                <span className="text-xs font-medium text-slate-400 block">
                  Temporal Risk Assessment
                </span>
                <RiskBadge level={authoritativeRisk} size="md" />
              </div>

              <RiskStatusVisualizer riskLevel={authoritativeRisk} />
            </div>

            {!isActive ? (
              <p className="text-xs text-slate-400 leading-relaxed">
                {isBrowserMode
                  ? 'Browser AI is in standby. Click Start Webcam AI to launch private on-device drowsiness & distraction monitoring.'
                  : 'Session is in standby. Start webcam or recorded-video monitoring to evaluate continuous risk transitions.'}
              </p>
            ) : !isTelemetryFresh ? (
              <p className="text-xs text-amber-300 leading-relaxed">
                Telemetry stream unavailable or syncing. Live readings stay cleared until fresh frames arrive.
              </p>
            ) : reasonDescriptions.length > 0 ? (
              <div className="space-y-1.5">
                {reasonDescriptions.map((r) => (
                  <div key={r.title} className="p-2.5 rounded-xl bg-[#070b15]/90 text-xs">
                    <span className="font-semibold text-white block">{r.title}</span>
                    <span className="text-slate-300">{r.detail}</span>
                  </div>
                ))}
              </div>
            ) : isCalibrating ? (
              <p className="text-xs text-teal-300 leading-relaxed">
                Calibrating neutral head orientation baseline (3s). Look forward naturally.
              </p>
            ) : (
              <p className="text-xs text-emerald-300/90 leading-relaxed">
                All vigilance indicators are operating within safe thresholds.
              </p>
            )}
          </div>

          <div className="animate-dg-enter" style={{ animationDelay: '130ms' }}>
            <DriverStatusPanel
              isActive={isActive}
              isTelemetryFresh={isTelemetryFresh}
              telemetry={telemetry}
            />
          </div>

          <div className="animate-dg-enter" style={{ animationDelay: '170ms' }}>
            <HeadPoseGauge pose={headPose} />
          </div>

          <div className="animate-dg-enter" style={{ animationDelay: '210ms' }}>
            <ShadowModePanel
              runtimeMode={runtimeMode}
              isActive={isActive}
              isTelemetryFresh={isTelemetryFresh}
              telemetry={telemetry}
              browserLatencyMs={browserLatencyMs}
            />
          </div>
        </div>
      </div>

      {/* Prominent 6 Real-Time Interactive Telemetry Graphs */}
      <div className="animate-dg-enter pt-1" style={{ animationDelay: '220ms' }}>
        <LiveTelemetryGraphs
          history={history}
          isActive={isActive}
          isTelemetryFresh={isTelemetryFresh}
          perclosWindowSec={perclosWindowSec}
          currentEar={earMean}
          currentMar={marVal}
          currentPerclosPct={perclosPct}
          perclosValid={perclosValid}
          currentFps={rawFps}
          currentRisk={authoritativeRisk}
        />
      </div>
    </div>
  );
};
