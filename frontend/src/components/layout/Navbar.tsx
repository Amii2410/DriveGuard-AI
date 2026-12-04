import React from 'react';
import { NavTab, HealthResponse } from '../../types';
import {
  Shield,
  LayoutDashboard,
  Video,
  BarChart3,
  Settings,
  Activity,
  AlertCircle,
} from 'lucide-react';

interface NavbarProps {
  activeTab: NavTab;
  onTabChange: (tab: NavTab) => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: boolean;
}

export const Navbar: React.FC<NavbarProps> = ({
  activeTab,
  onTabChange,
  health,
  healthLoading,
  healthError,
}) => {
  const tabs: { id: NavTab; label: string; icon: React.FC<{ className?: string }> }[] = [
    { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
    { id: 'live', label: 'Live Monitoring', icon: Video },
    { id: 'analytics', label: 'Analytics', icon: BarChart3 },
    { id: 'settings', label: 'Settings', icon: Settings },
  ];

  return (
    <header className="sticky top-0 z-50 border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-xl">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo & Brand */}
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-gradient-to-tr from-cyan-600 to-indigo-600 p-0.5 shadow-[0_0_20px_rgba(6,182,212,0.3)]">
              <div className="h-full w-full rounded-[10px] bg-slate-950 flex items-center justify-center">
                <Shield className="w-5 h-5 text-cyan-400" />
              </div>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-extrabold text-base tracking-tight bg-gradient-to-r from-white via-slate-200 to-slate-400 bg-clip-text text-transparent">
                  DRIVEGUARD AI
                </span>
                <span className="px-1.5 py-0.5 text-[10px] font-mono font-semibold rounded bg-cyan-950/60 border border-cyan-500/40 text-cyan-400">
                  EDGE v1.0
                </span>
              </div>
              <p className="text-[11px] text-slate-400 hidden sm:block">
                Autonomous Driver Vigilance & Safety System
              </p>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="flex items-center gap-1 bg-slate-900/60 p-1 rounded-xl border border-slate-800">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => onTabChange(tab.id)}
                  className={`flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all duration-200 ${
                    isActive
                      ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-[0_0_12px_rgba(6,182,212,0.2)]'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-transparent'
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Backend Status Indicator */}
          <div className="flex items-center gap-3">
            <div
              className={`flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs font-medium backdrop-blur-md ${
                healthError
                  ? 'bg-rose-950/40 border-rose-500/40 text-rose-400'
                  : healthLoading
                  ? 'bg-slate-900/80 border-slate-800 text-slate-400'
                  : 'bg-emerald-950/30 border-emerald-500/30 text-emerald-400'
              }`}
              title={
                healthError
                  ? 'FastAPI Backend unreachable at http://127.0.0.1:8000'
                  : `FastAPI Online | Engine: ${health?.engine || 'TemporalRiskEngine'}`
              }
            >
              <span className="relative flex h-2 w-2">
                {!healthError && !healthLoading && (
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75" />
                )}
                <span
                  className={`relative inline-flex rounded-full h-2 w-2 ${
                    healthError ? 'bg-rose-500' : healthLoading ? 'bg-amber-400' : 'bg-emerald-400'
                  }`}
                />
              </span>
              <span className="hidden md:inline font-mono text-[11px]">
                {healthError
                  ? 'BACKEND OFFLINE'
                  : healthLoading
                  ? 'CONNECTING...'
                  : `API HEALTHY (${health?.engine || 'DriveGuard'})`}
              </span>
              {healthError && <AlertCircle className="w-3.5 h-3.5 text-rose-400 md:hidden" />}
              {!healthError && !healthLoading && <Activity className="w-3.5 h-3.5 text-emerald-400 md:hidden" />}
            </div>
          </div>
        </div>
      </div>
    </header>
  );
};
