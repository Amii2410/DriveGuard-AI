import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  AppRuntimeMode,
  BrowserDetectorSettings,
  DEFAULT_BROWSER_SETTINGS,
  NavTab,
  HealthResponse,
  SessionStatus,
} from './types';
import { apiService } from './services/api';
import { Sidebar } from './components/layout/Sidebar';
import { DashboardView } from './components/views/DashboardView';
import { LiveMonitoringView } from './components/views/LiveMonitoringView';
import { AnalyticsView } from './components/views/AnalyticsView';
import { SettingsView } from './components/views/SettingsView';
import { useLiveTelemetry } from './hooks/useLiveTelemetry';
import { useBrowserVisionSession } from './hooks/useBrowserVisionSession';
import { AlertTriangle, ShieldAlert, X, Info, Cpu } from 'lucide-react';
import { formatReasonMeta, INGESTION_SOURCES } from './utils/riskLabels';
import { alertAudio } from './utils/alertAudio';
import localDemoUrls from 'virtual:driveguard-local-demos';
import { DEMO_ARCHIVE_NOTICE } from './data/recordedEvaluationDemo';

// Optional original/permission-cleared demonstration clips, bundled at build time.
const bundledClips = import.meta.glob<string>('./assets/demos/*.mp4', { eager: true, query: '?url', import: 'default' });
function clipLabel(source: string | number) {
  return INGESTION_SOURCES.find((item) => item.id === source)?.shortLabel ?? 'Recorded Clip';
}
function demoUrl(source: string | number) {
  const stem = ({ 'Normal Clip': 'normal', 'Yawning Clip': 'yawning', 'Talking Clip': 'talking' } as Record<string, string>)[clipLabel(source)];
  return localDemoUrls[stem] ?? bundledClips[`./assets/demos/${stem}.mp4`] ?? bundledClips[`./assets/demos/synthetic-${stem}.mp4`];
}

const SETTINGS_STORAGE_KEY = 'driveguard_browser_settings_v1';

function loadSavedSettings(): BrowserDetectorSettings {
  if (typeof window === 'undefined') return DEFAULT_BROWSER_SETTINGS;
  try {
    const raw = window.localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return DEFAULT_BROWSER_SETTINGS;
    return { ...DEFAULT_BROWSER_SETTINGS, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_BROWSER_SETTINGS;
  }
}

const localPythonAllowed = ['localhost', '127.0.0.1', '[::1]', '::1'].includes(window.location.hostname);

function getInitialRuntimeMode(): AppRuntimeMode {
  if (!localPythonAllowed) return 'browser';
  const explicitMode = import.meta.env.VITE_RUNTIME_MODE as AppRuntimeMode | undefined;
  if (explicitMode === 'browser' || explicitMode === 'local_backend' || explicitMode === 'recorded_demo') {
    return explicitMode;
  }
  // Browser AI works even without a local Python process.
  return 'browser';
}

export const App: React.FC = () => {
  const [runtimeMode, setRuntimeMode] = useState<AppRuntimeMode>(getInitialRuntimeMode);
  const [activeTab, setActiveTab] = useState<NavTab>('dashboard');
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(false);
  const [browserSettings, setBrowserSettings] = useState<BrowserDetectorSettings>(loadSavedSettings);

  // Local Python Backend states
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(runtimeMode === 'local_backend');
  const [healthError, setHealthError] = useState<boolean>(false);
  const [localSession, setLocalSession] = useState<SessionStatus | null>(null);
  const [localActionLoading, setLocalActionLoading] = useState<boolean>(false);
  const [localErrorMessage, setLocalErrorMessage] = useState<string | null>(null);
  const [selectedSource, setSelectedSource] = useState<string | number>(0);
  const filePickerRef = useRef<HTMLInputElement>(null);
  const pendingClipRef = useRef<string | number>(0);
  const [archiveSource, setArchiveSource] = useState<string | null>(null);

  const checkHealth = useCallback(async () => {
    if (runtimeMode !== 'local_backend') {
      setHealthLoading(false);
      setHealthError(false);
      return;
    }
    try {
      const data = await apiService.getHealth();
      setHealth(data);
      setHealthError(false);
    } catch {
      setHealthError(true);
    } finally {
      setHealthLoading(false);
    }
  }, [runtimeMode]);

  const checkSession = useCallback(async () => {
    if (runtimeMode !== 'local_backend') return;
    try {
      const data = await apiService.getSessionStatus();
      setLocalSession(data);
    } catch {
      // Backend unreachable or session unavailable
    }
  }, [runtimeMode]);

  const localTelemetryHook = useLiveTelemetry(
    runtimeMode === 'local_backend' ? localSession : null,
    checkSession
  );

  const browserVision = useBrowserVisionSession(browserSettings);

  useEffect(() => {
    if (runtimeMode !== 'local_backend') return;
    checkHealth();
    checkSession();
    const interval = setInterval(() => {
      checkHealth();
      checkSession();
    }, 8000);
    return () => clearInterval(interval);
  }, [runtimeMode, checkHealth, checkSession]);

  useEffect(() => {
    if (runtimeMode !== 'local_backend') return;
    if (!localSession?.is_active || localTelemetryHook.wsState === 'CONNECTED') return;
    const fastPoll = setInterval(() => {
      checkSession();
    }, 1000);
    return () => clearInterval(fastPoll);
  }, [runtimeMode, localSession?.is_active, localTelemetryHook.wsState, checkSession]);

  const handleSaveSettings = useCallback((next: BrowserDetectorSettings) => {
    setBrowserSettings(next);
    try {
      window.localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage write restriction
    }
  }, []);

  const handleLocalStartSession = useCallback(
    async (sourceOverride?: string | number) => {
      setLocalActionLoading(true);
      setLocalErrorMessage(null);
      localTelemetryHook.clearAlert();
      const src = sourceOverride !== undefined ? sourceOverride : selectedSource;
      try {
        const result = await apiService.startSession({ source: src });
        setLocalSession(result);
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : 'Failed to start session';
        setLocalErrorMessage(msg);
      } finally {
        setLocalActionLoading(false);
      }
    },
    [selectedSource, localTelemetryHook]
  );

  const handleLocalStopSession = useCallback(async () => {
    setLocalActionLoading(true);
    setLocalErrorMessage(null);
    localTelemetryHook.clearAlert();
    try {
      const result = await apiService.stopSession(localSession?.session_id || undefined);
      setLocalSession(result);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to stop session';
      setLocalErrorMessage(msg);
    } finally {
      setLocalActionLoading(false);
    }
  }, [localSession?.session_id, localTelemetryHook]);

  const activeSession =
    runtimeMode === 'browser'
      ? browserVision.session
      : runtimeMode === 'local_backend'
      ? localSession
      : null;

  const activeTelemetryHook =
    runtimeMode === 'browser' ? browserVision.telemetryHook : localTelemetryHook;

  const activeActionLoading =
    runtimeMode === 'browser' ? browserVision.actionLoading : localActionLoading;

  const activeErrorMessage =
    runtimeMode === 'browser' ? browserVision.errorMessage : localErrorMessage;

  const handleStartSession = useCallback(
    async (sourceOverride?: string | number) => {
      if (activeTelemetryHook.audioEnabled) alertAudio.unlock();
      if (runtimeMode === 'browser') {
        const source = sourceOverride ?? selectedSource;
        if (source === 0) {
          await browserVision.startBrowserSession();
        } else {
          const url = demoUrl(source);
          if (url) {
            await browserVision.startBrowserSession({ label: clipLabel(source) + (url.includes('synthetic-') ? ' · Synthetic demo' : ' · Demo video'), media: url });
          } else {
            pendingClipRef.current = source;
            filePickerRef.current?.click();
          }
        }
      } else if (runtimeMode === 'local_backend') {
        await handleLocalStartSession(sourceOverride);
      }
    },
    [runtimeMode, browserVision, handleLocalStartSession, activeTelemetryHook.audioEnabled, selectedSource]
  );

  const handleStopSession = useCallback(async () => {
    if (runtimeMode === 'browser') {
      await browserVision.stopBrowserSession();
    } else if (runtimeMode === 'local_backend') {
      await handleLocalStopSession();
    }
  }, [runtimeMode, browserVision, handleLocalStopSession]);

  const handleRuntimeModeChange = useCallback(
    async (nextMode: AppRuntimeMode) => {
      if (nextMode === runtimeMode || (nextMode === 'local_backend' && !localPythonAllowed)) return;
      if (runtimeMode === 'browser' && browserVision.session?.is_active) {
        await browserVision.stopBrowserSession();
      } else if (runtimeMode === 'local_backend' && localSession?.is_active) {
        await handleLocalStopSession();
      }
      setRuntimeMode(nextMode);
    },
    [runtimeMode, browserVision, localSession?.is_active, handleLocalStopSession]
  );

  // All four sources use the same cockpit; benchmark analytics remain separate.
  const navigateTo = (tab: NavTab) => {
    setArchiveSource(null);
    setActiveTab(tab);
  };
  const selectSource = (source: string | number) => {
    if (activeSession?.is_active || activeActionLoading) return;
    setSelectedSource(source);
  };
  const openArchive = () => {
    setArchiveSource('');
    setActiveTab('analytics');
  };
  const cockpitSource = selectedSource;

  const activeTransition =
    activeSession?.is_active &&
    !activeTelemetryHook.isStale &&
    activeTelemetryHook.latestAlert &&
    activeTelemetryHook.latestAlert.current_state !== 'NORMAL'
      ? activeTelemetryHook.latestAlert
      : null;

  return (
    <div className="relative min-h-screen bg-[#040712] text-slate-100 flex flex-col md:flex-row font-sans selection:bg-teal-500/30 selection:text-teal-200 overflow-x-hidden">
      <input
        ref={filePickerRef}
        type="file"
        accept="video/mp4,video/webm,video/quicktime"
        hidden
        aria-label="Choose a private demo video"
        onChange={(event) => {
          const file = event.currentTarget.files?.[0];
          event.currentTarget.value = '';
          if (!file || runtimeMode !== 'browser') return;
          if (activeTelemetryHook.audioEnabled) alertAudio.unlock();
          void browserVision.startBrowserSession({ label: clipLabel(pendingClipRef.current) + ' · Private video', media: file });
        }}
      />
      {/* Subtle Ambient Background Gradients */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 overflow-hidden z-0"
      >
        <div className="absolute -top-40 left-1/4 w-[560px] h-[560px] rounded-full bg-teal-500/[0.065] blur-[130px]" />
        <div className="absolute top-1/4 -right-24 w-[440px] h-[440px] rounded-full bg-violet-500/[0.055] blur-[120px]" />
        <div className="absolute -bottom-36 left-1/3 w-[500px] h-[500px] rounded-full bg-cyan-500/[0.055] blur-[125px]" />
      </div>

      <Sidebar
        activeTab={activeTab}
        onTabChange={navigateTo}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        runtimeMode={runtimeMode}
        onRuntimeModeChange={handleRuntimeModeChange}
        localPythonAllowed={localPythonAllowed}
        health={health}
        healthLoading={healthLoading}
        healthError={healthError}
        isSessionActive={Boolean(activeSession?.is_active || activeActionLoading)}
        wsState={activeTelemetryHook.wsState}
      />

      <div className="relative z-10 flex-1 min-w-0 flex flex-col">
        {/* Mode Context Strip when in Recorded Evaluation or Offline Local Backend */}
        {runtimeMode === 'recorded_demo' && (
          <div
            role="status"
            className="bg-violet-950/85 border-b border-violet-400/35 text-violet-100 px-4 sm:px-6 py-2.5 text-xs flex flex-wrap items-center justify-between gap-2 backdrop-blur-xl"
          >
            <div className="flex items-center gap-2">
              <Info className="w-4 h-4 text-violet-300 shrink-0" />
              <span>{DEMO_ARCHIVE_NOTICE}</span>
            </div>
            <button
              type="button"
              onClick={() => handleRuntimeModeChange('browser')}
              className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-teal-500/20 hover:bg-teal-500/30 text-teal-200 ring-1 ring-teal-400/35 font-medium cursor-pointer"
            >
              <Cpu className="w-3.5 h-3.5" />
              <span>Switch to Browser AI Webcam</span>
            </button>
          </div>
        )}

        {runtimeMode === 'local_backend' && healthError && (
          <div
            role="status"
            className="bg-slate-900/90 border-b border-amber-400/30 text-amber-100 px-4 sm:px-6 py-2.5 text-xs flex flex-wrap items-center justify-between gap-2 backdrop-blur-xl"
          >
            <div className="flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-amber-300 shrink-0" />
              <span>
                Local Python backend (`127.0.0.1:8000`) is offline. Use Browser AI to run MediaPipe Face Landmarker directly in your browser without Python.
              </span>
            </div>
            <button
              type="button"
              onClick={() => handleRuntimeModeChange('browser')}
              className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg bg-teal-500 hover:bg-teal-400 text-slate-950 font-semibold cursor-pointer"
            >
              <Cpu className="w-3.5 h-3.5" />
              <span>Use Browser AI Instead</span>
            </button>
          </div>
        )}

        {/* Immediate Slide-In Safety Alert Banner */}
        {activeTransition && (
          <div
            role="alert"
            className={`animate-dg-alert border-b px-4 sm:px-6 py-2.5 text-xs flex items-center justify-between backdrop-blur-xl ${
              activeTransition.current_state === 'HIGH_RISK'
                ? 'bg-rose-950/90 border-rose-500/50 text-rose-100 shadow-[0_6px_24px_rgba(244,63,94,0.22)]'
                : 'bg-amber-950/90 border-amber-500/45 text-amber-100 shadow-[0_6px_20px_rgba(245,158,11,0.16)]'
            }`}
          >
            <div className="flex flex-wrap items-center gap-2.5">
              <ShieldAlert className="w-4 h-4 shrink-0" />
              <span className="font-semibold">
                {activeTransition.current_state === 'HIGH_RISK'
                  ? 'Critical Safety Alert:'
                  : 'Vigilance Warning:'}
              </span>
              {activeTransition.reasons && activeTransition.reasons.length > 0 ? (
                <span>
                  {activeTransition.reasons.map((r) => formatReasonMeta(r).title).join(' · ')}
                </span>
              ) : (
                <span>
                  {activeTransition.previous_state} → {activeTransition.current_state}
                </span>
              )}
            </div>
            <button
              type="button"
              onClick={activeTelemetryHook.clearAlert}
              aria-label="Dismiss Alert"
              className="p-1 hover:bg-black/25 rounded text-current opacity-80 hover:opacity-100 dg-focus cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* Global Error Banner */}
        {activeErrorMessage && (
          <div
            role="alert"
            className="animate-dg-alert bg-rose-950/85 border-b border-rose-500/40 text-rose-200 px-4 sm:px-6 py-2.5 text-xs flex items-center justify-between backdrop-blur-xl"
          >
            <div className="flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
              <span>{activeErrorMessage}</span>
            </div>
            <button
              type="button"
              onClick={() =>
                runtimeMode === 'browser'
                  ? browserVision.clearError()
                  : setLocalErrorMessage(null)
              }
              aria-label="Dismiss Error"
              className="p-1 hover:bg-rose-900/50 rounded text-rose-300 hover:text-white dg-focus cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* Main Content */}
        <main className="flex-1 w-full max-w-[1600px] mx-auto px-4 sm:px-6 py-4 lg:py-5">
          <div key={activeTab} className="animate-dg-page">
            {activeTab === 'dashboard' && (
              <DashboardView
                runtimeMode={runtimeMode}
                session={activeSession}
                onStartSession={handleStartSession}
                onStopSession={handleStopSession}
                actionLoading={activeActionLoading}
                onNavigateToLive={() => navigateTo('live')}
                telemetryHook={activeTelemetryHook}
                selectedSource={cockpitSource}
                onSelectSource={selectSource}
                onSwitchToDemo={openArchive}
                browserStream={browserVision.mediaStream}
                browserVideoUrl={browserVision.videoUrl}
                browserPlaybackTimeRef={browserVision.playbackTimeRef}
                onBrowserVideoError={browserVision.failVideo}
                browserDemoAvailable={Boolean(demoUrl(cockpitSource))}
                browserVideoRef={browserVision.videoRef}
                browserCanvasRef={browserVision.canvasRef}
                browserOverlay={browserVision.showOverlay}
                onToggleBrowserOverlay={() => browserVision.setShowOverlay((v) => !v)}
                browserModelLoading={browserVision.modelLoading}
                browserDelegate={browserVision.delegateType}
                browserLatencyMs={browserVision.measuredLatencyMs}
              />
            )}

            {activeTab === 'live' && (
              <LiveMonitoringView
                runtimeMode={runtimeMode}
                session={activeSession}
                onStartSession={handleStartSession}
                onStopSession={handleStopSession}
                actionLoading={activeActionLoading}
                telemetryHook={activeTelemetryHook}
                selectedSource={cockpitSource}
                onSelectSource={selectSource}
                onSwitchToDemo={openArchive}
                browserStream={browserVision.mediaStream}
                browserVideoUrl={browserVision.videoUrl}
                browserPlaybackTimeRef={browserVision.playbackTimeRef}
                onBrowserVideoError={browserVision.failVideo}
                browserDemoAvailable={Boolean(demoUrl(cockpitSource))}
                browserVideoRef={browserVision.videoRef}
                browserCanvasRef={browserVision.canvasRef}
                browserOverlay={browserVision.showOverlay}
                onToggleBrowserOverlay={() => browserVision.setShowOverlay((v) => !v)}
                browserModelLoading={browserVision.modelLoading}
                browserDelegate={browserVision.delegateType}
                browserLatencyMs={browserVision.measuredLatencyMs}
              />
            )}

            {activeTab === 'analytics' && <AnalyticsView runtimeMode={runtimeMode} archiveSource={archiveSource} />}

            {activeTab === 'settings' && (
              <SettingsView
                runtimeMode={runtimeMode}
                settings={browserSettings}
                onSaveSettings={handleSaveSettings}
              />
            )}
          </div>
        </main>

        <footer className="border-t border-white/[0.05] px-4 sm:px-6 py-3 text-xs text-slate-500 flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>DriveGuard AI · Privacy-First Edge Driver Safety Monitor</span>
          <span className="tabular-nums">
            {runtimeMode === 'browser'
              ? `Browser AI (MediaPipe WASM${browserVision.delegateType ? ` · ${browserVision.delegateType}` : ''})`
              : runtimeMode === 'recorded_demo'
              ? 'Recorded Evaluation Archive'
              : health
              ? `${health.engine || health.service} · WS ${localTelemetryHook.wsState}`
              : 'Local Python Backend'}
          </span>
        </footer>
      </div>
    </div>
  );
};

export default App;
