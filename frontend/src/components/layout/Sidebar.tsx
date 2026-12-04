import React from 'react';
import {
  LayoutDashboard,
  Video,
  BarChart3,
  Settings,
  PanelLeftClose,
  PanelLeftOpen,
  Radio,
  Cpu,
  Server,
  Archive,
} from 'lucide-react';
import { AppRuntimeMode, NavTab, HealthResponse, WsConnectionState } from '../../types';
import { DriveGuardLogo } from '../common/Logo';

interface SidebarProps {
  activeTab: NavTab;
  onTabChange: (tab: NavTab) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  runtimeMode: AppRuntimeMode;
  onRuntimeModeChange: (mode: AppRuntimeMode) => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: boolean;
  isSessionActive: boolean;
  wsState: WsConnectionState;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeTab,
  onTabChange,
  collapsed,
  onToggleCollapse,
  runtimeMode,
  onRuntimeModeChange,
  health,
  healthLoading,
  healthError,
  isSessionActive,
  wsState,
}) => {
  const navItems: {
    id: NavTab;
    label: string;
    icon: React.FC<{ className?: string }>;
    hint: string;
  }[] = [
    { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard, hint: 'Live cockpit overview' },
    { id: 'live', label: 'Live Monitoring', icon: Video, hint: 'Focused stream & telemetry' },
    { id: 'analytics', label: 'Analytics', icon: BarChart3, hint: 'Session history & charts' },
    { id: 'settings', label: 'Settings', icon: Settings, hint: 'Thresholds & engine config' },
  ];

  const modeOptions: {
    id: AppRuntimeMode;
    label: string;
    short: string;
    icon: React.FC<{ className?: string }>;
  }[] = [
    { id: 'browser', label: 'Browser AI', short: 'WASM', icon: Cpu },
    { id: 'local_backend', label: 'Local Python', short: 'API', icon: Server },
    { id: 'recorded_demo', label: 'Eval Archive', short: 'Demo', icon: Archive },
  ];

  const statusDotColor =
    runtimeMode === 'browser'
      ? 'bg-emerald-400'
      : runtimeMode === 'recorded_demo'
      ? 'bg-violet-400'
      : healthError
      ? 'bg-rose-500'
      : healthLoading
      ? 'bg-amber-400'
      : 'bg-emerald-400';

  const statusTitle =
    runtimeMode === 'browser'
      ? 'Browser AI Ready'
      : runtimeMode === 'recorded_demo'
      ? 'Archive Mode'
      : healthError
      ? 'Local API Offline'
      : healthLoading
      ? 'Connecting...'
      : 'Python Engine Online';

  const statusSubtitle =
    runtimeMode === 'browser'
      ? isSessionActive
        ? 'On-device WASM active'
        : 'MediaPipe WASM · Local'
      : runtimeMode === 'recorded_demo'
      ? 'YawDD static archive'
      : isSessionActive
      ? `WS ${wsState.toLowerCase()}`
      : health?.engine || 'FastAPI · 127.0.0.1:8000';

  return (
    <>
      {/* Desktop Collapsible Sidebar */}
      <aside
        aria-label="Primary Navigation"
        className={`hidden md:flex flex-col shrink-0 bg-[#070b15]/95 backdrop-blur-xl border-r border-white/[0.06] transition-[width] duration-250 ease-out ${
          collapsed ? 'w-[76px]' : 'w-60'
        }`}
      >
        {/* Brand Header */}
        <div className="h-16 px-4 flex items-center justify-between border-b border-white/[0.06]">
          <div className="flex items-center gap-2.5 overflow-hidden">
            <DriveGuardLogo size={34} className="shrink-0 drop-shadow-[0_0_12px_rgba(45,212,191,0.28)]" />
            <div
              className={`min-w-0 transition-all duration-200 ${
                collapsed ? 'opacity-0 w-0 pointer-events-none' : 'opacity-100 w-auto'
              }`}
            >
              <span className="font-bold text-sm tracking-tight text-white block truncate">
                DriveGuard AI
              </span>
              <span className="text-[11px] text-teal-400/90 font-medium block truncate">
                Vigilance OS
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-white/[0.06] dg-btn-press dg-focus cursor-pointer"
          >
            {collapsed ? (
              <PanelLeftOpen className="w-4 h-4" />
            ) : (
              <PanelLeftClose className="w-4 h-4" />
            )}
          </button>
        </div>

        {/* Navigation Links */}
        <nav className="flex-1 p-3 space-y-1.5">
          {navItems.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onTabChange(item.id)}
                title={collapsed ? item.label : item.hint}
                aria-current={isActive ? 'page' : undefined}
                className={`group relative w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium dg-btn-press dg-focus cursor-pointer transition-all duration-200 ${
                  isActive
                    ? 'bg-gradient-to-r from-teal-500/18 via-cyan-500/10 to-transparent text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-white/[0.04]'
                } ${collapsed ? 'justify-center px-0' : ''}`}
              >
                <span
                  className={`absolute left-0 top-2 bottom-2 w-[3px] rounded-r-full bg-teal-400 transition-opacity duration-200 ${
                    isActive ? 'opacity-100 shadow-[0_0_10px_rgba(45,212,191,0.8)]' : 'opacity-0'
                  }`}
                />
                <Icon
                  className={`w-[18px] h-[18px] shrink-0 transition-transform duration-200 group-hover:scale-105 ${
                    isActive ? 'text-teal-400' : 'text-slate-400 group-hover:text-slate-200'
                  }`}
                />
                {!collapsed && <span className="truncate">{item.label}</span>}
                {!collapsed && item.id === 'live' && isSessionActive && (
                  <span className="ml-auto relative flex h-2 w-2">
                    <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
                    <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-400" />
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Runtime Mode Switcher */}
        <div className="px-3 pb-2 space-y-1.5">
          {!collapsed && (
            <span className="text-[10px] uppercase tracking-wider font-semibold text-slate-500 px-1 block">
              Execution Engine
            </span>
          )}
          <div className="space-y-1">
            {modeOptions.map((m) => {
              const Icon = m.icon;
              const selected = runtimeMode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  disabled={isSessionActive && !selected}
                  onClick={() => onRuntimeModeChange(m.id)}
                  title={
                    isSessionActive && !selected
                      ? 'Stop active session before switching engine mode'
                      : m.label
                  }
                  className={`w-full flex items-center gap-2.5 px-2.5 py-2 rounded-xl text-xs font-medium dg-focus transition-colors cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed ${
                    selected
                      ? m.id === 'recorded_demo'
                        ? 'bg-violet-500/18 text-violet-200 ring-1 ring-violet-400/40'
                        : 'bg-teal-500/16 text-teal-200 ring-1 ring-teal-400/40'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.04]'
                  } ${collapsed ? 'justify-center px-0' : ''}`}
                >
                  <Icon className="w-3.5 h-3.5 shrink-0" />
                  {!collapsed && (
                    <>
                      <span className="truncate">{m.label}</span>
                      <span className="ml-auto text-[10px] opacity-70">{m.short}</span>
                    </>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* System Status Footer */}
        <div className="p-3 border-t border-white/[0.06]">
          <div
            className={`rounded-xl bg-[#0c1322]/90 p-3 flex items-center gap-2.5 ring-1 ring-white/[0.05] transition-all ${
              collapsed ? 'justify-center p-2.5' : ''
            }`}
          >
            <span className="relative flex h-2.5 w-2.5 shrink-0">
              {(runtimeMode === 'browser' || (!healthError && !healthLoading)) && (
                <span className={`animate-ping absolute inline-flex h-full w-full rounded-full opacity-60 ${statusDotColor}`} />
              )}
              <span className={`relative inline-flex rounded-full h-2.5 w-2.5 ${statusDotColor}`} />
            </span>
            {!collapsed && (
              <div className="min-w-0 flex-1">
                <div className="text-xs font-semibold text-slate-200 truncate">
                  {statusTitle}
                </div>
                <div className="text-[11px] text-slate-400 truncate flex items-center gap-1 mt-0.5">
                  <Radio className="w-3 h-3 text-teal-400 shrink-0" />
                  <span className="truncate">{statusSubtitle}</span>
                </div>
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Mobile Top Bar Navigation */}
      <div className="md:hidden sticky top-0 z-40 bg-[#070b15]/95 backdrop-blur-xl border-b border-white/[0.06] px-3 py-2.5 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <DriveGuardLogo size={30} />
          <span className="font-bold text-sm text-white">DriveGuard</span>
        </div>

        <div className="flex items-center gap-1.5">
          <select
            aria-label="Execution Engine Mode"
            disabled={isSessionActive}
            value={runtimeMode}
            onChange={(e) => onRuntimeModeChange(e.target.value as AppRuntimeMode)}
            className="px-2 py-1 rounded-lg bg-[#0c1322] text-[11px] text-teal-200 ring-1 ring-white/10"
          >
            <option value="browser">Browser AI</option>
            <option value="local_backend">Local Python</option>
            <option value="recorded_demo">Eval Archive</option>
          </select>

          <nav className="flex items-center gap-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onTabChange(item.id)}
                  className={`p-2 rounded-lg transition-colors dg-focus ${
                    isActive ? 'bg-teal-500/20 text-teal-300' : 'text-slate-400 hover:text-white'
                  }`}
                  title={item.label}
                  aria-label={item.label}
                >
                  <Icon className="w-4 h-4" />
                </button>
              );
            })}
          </nav>
        </div>
      </div>
    </>
  );
};
