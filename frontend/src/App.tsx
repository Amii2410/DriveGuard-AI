import React, { useState, useEffect, useCallback } from 'react';
import { NavTab, HealthResponse, SessionStatus } from './types';
import { apiService } from './services/api';
import { Sidebar } from './components/layout/Sidebar';
import { DashboardView } from './components/views/DashboardView';
import { LiveMonitoringView } from './components/views/LiveMonitoringView';
import { AnalyticsView } from './components/views/AnalyticsView';
import { SettingsView } from './components/views/SettingsView';
import { useLiveTelemetry } from './hooks/useLiveTelemetry';
import { AlertTriangle, ShieldAlert, X, Info } from 'lucide-react';
import { formatReasonMeta } from './utils/riskLabels';
import { DEMO_ARCHIVE_NOTICE } from './data/recordedEvaluationDemo';

export const App: React.FC = () => {
  const isEnvDemo = import.meta.env.VITE_DEMO_MODE === 'true';
  const isHostedWithoutRemoteApi =
    typeof window !== 'undefined' &&
    !['localhost', '127.0.0.1'].includes(window.location.hostname) &&
    !import.meta.env.VITE_API_BASE_URL;

  const [demoMode, setDemoMode] = useState<boolean>(isEnvDemo || isHostedWithoutRemoteApi);
  const [activeTab, setActiveTab] = useState<NavTab>('dashboard');
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(true);
  const [healthError, setHealthError] = useState<boolean>(false);

  const [session, setSession] = useState<SessionStatus | null>(null);
  const [actionLoading, setActionLoading] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Default to Live Webcam (Device 0)
  const [selectedSource, setSelectedSource] = useState<string | number>(0);

  const checkHealth = useCallback(async () => {
    if (demoMode) {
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
  }, [demoMode]);

  const checkSession = useCallback(async () => {
    if (demoMode) return;
    try {
      const data = await apiService.getSessionStatus();
      setSession(data);
    } catch {
      // Backend unreachable or session unavailable
    }
  }, [demoMode]);

  const telemetryHook = useLiveTelemetry(session, checkSession);

  useEffect(() => {
    checkHealth();
    checkSession();

    const interval = setInterval(() => {
      checkHealth();
      checkSession();
    }, 8000);

    return () => clearInterval(interval);
  }, [checkHealth, checkSession]);

  useEffect(() => {
    if (!session?.is_active || telemetryHook.wsState === 'CONNECTED') return;
    const fastPoll = setInterval(() => {
      checkSession();
    }, 1000);
    return () => clearInterval(fastPoll);
  }, [session?.is_active, telemetryHook.wsState, checkSession]);

  const handleStartSession = useCallback(
    async (sourceOverride?: string | number) => {
      setActionLoading(true);
      setErrorMessage(null);
      telemetryHook.clearAlert();
      const src = sourceOverride !== undefined ? sourceOverride : selectedSource;
      try {
        const result = await apiService.startSession({ source: src });
        setSession(result);
      } catch (err: unknown) {
        const msg = err instanceof Error ? err.message : 'Failed to start session';
        setErrorMessage(msg);
      } finally {
        setActionLoading(false);
      }
    },
    [selectedSource, telemetryHook]
  );

  const handleStopSession = useCallback(async () => {
    setActionLoading(true);
    setErrorMessage(null);
    telemetryHook.clearAlert();
    try {
      const result = await apiService.stopSession(session?.session_id || undefined);
      setSession(result);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to stop session';
      setErrorMessage(msg);
    } finally {
      setActionLoading(false);
    }
  }, [session?.session_id, telemetryHook]);

  const activeTransition =
    session?.is_active &&
    !telemetryHook.isStale &&
    telemetryHook.latestAlert &&
    telemetryHook.latestAlert.current_state !== 'NORMAL'
      ? telemetryHook.latestAlert
      : null;

  return (
    <div className="relative min-h-screen bg-[#050811] text-slate-100 flex flex-col md:flex-row font-sans selection:bg-teal-500/30 selection:text-teal-200 overflow-x-hidden">
      {/* Subtle Ambient Background Gradients (GPU-composited, pointer-events-none) */}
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
        onTabChange={setActiveTab}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        health={health}
        healthLoading={healthLoading}
        healthError={healthError}
        isSessionActive={session?.is_active ?? false}
        wsState={telemetryHook.wsState}
      />

      <div className="relative z-10 flex-1 min-w-0 flex flex-col">
        {/* Public Evaluation Demo Mode Banner */}
        {demoMode && (
          <div
            role="status"
            className="bg-violet-950/85 border-b border-violet-400/35 text-violet-100 px-4 sm:px-6 py-2.5 text-xs flex flex-wrap items-center justify-between gap-2 backdrop-blur-xl"
          >
            <div className="flex items-center gap-2">
              <Info className="w-4 h-4 text-violet-300 shrink-0" />
              <span>{DEMO_ARCHIVE_NOTICE}</span>
            </div>
            {!isEnvDemo && !isHostedWithoutRemoteApi && (
              <button
                type="button"
                onClick={() => setDemoMode(false)}
                className="px-2.5 py-1 rounded-lg bg-white/10 hover:bg-white/20 text-white font-medium cursor-pointer"
              >
                Return to Local Edge Backend
              </button>
            )}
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
              onClick={telemetryHook.clearAlert}
              aria-label="Dismiss Alert"
              className="p-1 hover:bg-black/25 rounded text-current opacity-80 hover:opacity-100 dg-focus cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* Global Error Banner */}
        {errorMessage && (
          <div
            role="alert"
            className="animate-dg-alert bg-rose-950/85 border-b border-rose-500/40 text-rose-200 px-4 sm:px-6 py-2.5 text-xs flex items-center justify-between backdrop-blur-xl"
          >
            <div className="flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
              <span>{errorMessage}</span>
            </div>
            <button
              type="button"
              onClick={() => setErrorMessage(null)}
              aria-label="Dismiss Error"
              className="p-1 hover:bg-rose-900/50 rounded text-rose-300 hover:text-white dg-focus cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* Smooth Page Transition Container */}
        <main className="flex-1 w-full max-w-[1600px] mx-auto px-4 sm:px-6 py-4 lg:py-5">
          <div key={activeTab} className="animate-dg-page">
            {activeTab === 'dashboard' && (
              <DashboardView
                session={session}
                onStartSession={handleStartSession}
                onStopSession={handleStopSession}
                actionLoading={actionLoading}
                onNavigateToLive={() => setActiveTab('live')}
                telemetryHook={telemetryHook}
                selectedSource={selectedSource}
                onSelectSource={setSelectedSource}
                demoMode={demoMode}
                onEnableDemoMode={() => setDemoMode(true)}
              />
            )}

            {activeTab === 'live' && (
              <LiveMonitoringView
                session={session}
                onStartSession={handleStartSession}
                onStopSession={handleStopSession}
                actionLoading={actionLoading}
                telemetryHook={telemetryHook}
                selectedSource={selectedSource}
                onSelectSource={setSelectedSource}
                demoMode={demoMode}
              />
            )}

            {activeTab === 'analytics' && <AnalyticsView demoMode={demoMode} />}

            {activeTab === 'settings' && <SettingsView />}
          </div>
        </main>

        <footer className="border-t border-white/[0.05] px-4 sm:px-6 py-3 text-xs text-slate-500 flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>DriveGuard AI · Autonomous Edge Driver Safety Monitor</span>
          <span className="tabular-nums">
            {health ? health.engine || health.service : 'Connecting to backend...'} · WS{' '}
            {telemetryHook.wsState}
          </span>
        </footer>
      </div>
    </div>
  );
};

export default App;
