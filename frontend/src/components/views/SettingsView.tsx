import React, { useState, useEffect } from 'react';
import { Shield, Camera, Cpu, Globe, RotateCcw, Save, CheckCircle2, Info } from 'lucide-react';
import {
  AppRuntimeMode,
  BrowserDetectorSettings,
  DEFAULT_BROWSER_SETTINGS,
} from '../../types';

interface SettingsViewProps {
  runtimeMode: AppRuntimeMode;
  settings: BrowserDetectorSettings;
  onSaveSettings: (next: BrowserDetectorSettings) => void;
}

export const SettingsView: React.FC<SettingsViewProps> = ({
  runtimeMode,
  settings,
  onSaveSettings,
}) => {
  const [savedNotification, setSavedNotification] = useState(false);

  const [earThreshold, setEarThreshold] = useState(settings.earThreshold);
  const [marThreshold, setMarThreshold] = useState(settings.marThreshold);
  const [perclosWarning, setPerclosWarning] = useState(settings.perclosWarningPct);
  const [perclosHighRisk, setPerclosHighRisk] = useState(settings.perclosHighRiskPct);
  const [pitchThreshold, setPitchThreshold] = useState(settings.pitchThresholdDeg);
  const [yawThreshold, setYawThreshold] = useState(settings.yawThresholdDeg);
  const [sustainedClosureSec, setSustainedClosureSec] = useState(settings.sustainedClosureSec);
  const [enableCalibration, setEnableCalibration] = useState(settings.enableCalibration);

  useEffect(() => {
    setEarThreshold(settings.earThreshold);
    setMarThreshold(settings.marThreshold);
    setPerclosWarning(settings.perclosWarningPct);
    setPerclosHighRisk(settings.perclosHighRiskPct);
    setPitchThreshold(settings.pitchThresholdDeg);
    setYawThreshold(settings.yawThresholdDeg);
    setSustainedClosureSec(settings.sustainedClosureSec);
    setEnableCalibration(settings.enableCalibration);
  }, [settings]);

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    onSaveSettings({
      earThreshold,
      marThreshold,
      perclosWarningPct: perclosWarning,
      perclosHighRiskPct: perclosHighRisk,
      yawThresholdDeg: yawThreshold,
      pitchThresholdDeg: pitchThreshold,
      sustainedClosureSec,
      enableCalibration,
    });
    setSavedNotification(true);
    setTimeout(() => setSavedNotification(false), 3000);
  };

  const handleResetDefaults = () => {
    setEarThreshold(DEFAULT_BROWSER_SETTINGS.earThreshold);
    setMarThreshold(DEFAULT_BROWSER_SETTINGS.marThreshold);
    setPerclosWarning(DEFAULT_BROWSER_SETTINGS.perclosWarningPct);
    setPerclosHighRisk(DEFAULT_BROWSER_SETTINGS.perclosHighRiskPct);
    setPitchThreshold(DEFAULT_BROWSER_SETTINGS.pitchThresholdDeg);
    setYawThreshold(DEFAULT_BROWSER_SETTINGS.yawThresholdDeg);
    setSustainedClosureSec(DEFAULT_BROWSER_SETTINGS.sustainedClosureSec);
    setEnableCalibration(DEFAULT_BROWSER_SETTINGS.enableCalibration);
    onSaveSettings(DEFAULT_BROWSER_SETTINGS);
    setSavedNotification(true);
    setTimeout(() => setSavedNotification(false), 2500);
  };

  const apiUrl = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';
  const wsUrl = import.meta.env.VITE_WS_BASE_URL || 'ws://127.0.0.1:8000';

  return (
    <div className="space-y-6 max-w-4xl mx-auto">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-2xl font-bold text-white tracking-tight">
              System Configuration
            </h1>
            <span className="text-xs px-2.5 py-0.5 rounded-full bg-teal-500/15 ring-1 ring-teal-400/35 text-teal-300 font-medium">
              {runtimeMode === 'browser' ? 'Live Browser AI Controls' : 'Engine Thresholds'}
            </span>
          </div>
          <p className="text-sm text-slate-400 mt-1">
            Configure TemporalRiskEngine thresholds applied directly in Browser AI mode, plus reference local-backend settings.
          </p>
        </div>

        {savedNotification && (
          <div className="animate-dg-alert flex items-center gap-2 px-3 py-1.5 rounded-xl bg-emerald-500/15 ring-1 ring-emerald-400/40 text-emerald-300 text-xs font-semibold">
            <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            <span>Applied to Browser AI</span>
          </div>
        )}
      </div>

      <form onSubmit={handleSave} className="space-y-6">
        {/* Functional Browser AI Safety Engine Thresholds Card */}
        <div className="p-6 rounded-2xl dg-glass ring-1 ring-white/[0.06] space-y-5">
          <div className="flex items-center justify-between border-b border-white/[0.06] pb-4">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-xl bg-teal-500/15 text-teal-400">
                <Shield className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">
                  TemporalRiskEngine Thresholds (Active in Browser AI)
                </h3>
                <p className="text-xs text-slate-400">
                  Initialized from canonical defaults (`configs/default_config.yaml`). Changes save locally and take effect immediately in Browser AI mode.
                </p>
              </div>
            </div>
            <span className="text-[11px] font-medium px-2.5 py-1 rounded-full bg-emerald-500/15 text-emerald-300">
              Functional
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Eye Aspect Ratio (EAR) Threshold:{' '}
                <span className="text-teal-300 font-bold tabular-nums">{earThreshold.toFixed(2)}</span>
              </label>
              <input
                type="range"
                min="0.15"
                max="0.35"
                step="0.01"
                value={earThreshold}
                onChange={(e) => setEarThreshold(parseFloat(e.target.value))}
                className="w-full accent-teal-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">Default 0.25. Below threshold counts as eye closure.</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Mouth Aspect Ratio (MAR) Yawn Threshold:{' '}
                <span className="text-amber-300 font-bold tabular-nums">{marThreshold.toFixed(2)}</span>
              </label>
              <input
                type="range"
                min="0.40"
                max="0.85"
                step="0.05"
                value={marThreshold}
                onChange={(e) => setMarThreshold(parseFloat(e.target.value))}
                className="w-full accent-amber-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">Default 0.60. Sustained aperture triggers yawning warning.</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                PERCLOS Warning Threshold:{' '}
                <span className="text-amber-300 font-bold tabular-nums">{perclosWarning}%</span>
              </label>
              <input
                type="range"
                min="10"
                max="25"
                step="1"
                value={perclosWarning}
                onChange={(e) => setPerclosWarning(parseInt(e.target.value, 10))}
                className="w-full accent-amber-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">10s sliding window percentage triggering WARNING (default 15%).</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                PERCLOS High-Risk Threshold:{' '}
                <span className="text-rose-400 font-bold tabular-nums">{perclosHighRisk}%</span>
              </label>
              <input
                type="range"
                min="20"
                max="50"
                step="1"
                value={perclosHighRisk}
                onChange={(e) => setPerclosHighRisk(parseInt(e.target.value, 10))}
                className="w-full accent-rose-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">10s sliding window percentage triggering HIGH_RISK (default 30%).</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Head Pose Yaw Limit (Left/Right):{' '}
                <span className="text-cyan-300 font-bold tabular-nums">±{yawThreshold}°</span>
              </label>
              <input
                type="range"
                min="15"
                max="45"
                step="1"
                value={yawThreshold}
                onChange={(e) => setYawThreshold(parseInt(e.target.value, 10))}
                className="w-full accent-cyan-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">Default ±30° lateral distraction threshold.</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Head Pose Pitch Limit:{' '}
                <span className="text-cyan-300 font-bold tabular-nums">±{pitchThreshold}°</span>
              </label>
              <input
                type="range"
                min="15"
                max="35"
                step="1"
                value={pitchThreshold}
                onChange={(e) => setPitchThreshold(parseInt(e.target.value, 10))}
                className="w-full accent-cyan-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">Default ±25° downward/upward pitch limit.</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Sustained Closure Alert:{' '}
                <span className="text-rose-400 font-bold tabular-nums">{sustainedClosureSec.toFixed(1)}s</span>
              </label>
              <input
                type="range"
                min="0.3"
                max="2.5"
                step="0.1"
                value={sustainedClosureSec}
                onChange={(e) => setSustainedClosureSec(parseFloat(e.target.value))}
                className="w-full accent-rose-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">Default 0.5s continuous closure before HIGH_RISK alert.</span>
            </div>

            <div className="flex items-center justify-between p-3.5 rounded-xl bg-[#070b15]/85 ring-1 ring-white/[0.06]">
              <div className="pr-3">
                <span className="text-xs font-semibold text-white block">3s Neutral Posture Calibration</span>
                <span className="text-[11px] text-slate-400">
                  Calibrate forward-facing head pose offset at session start
                </span>
              </div>
              <button
                type="button"
                onClick={() => setEnableCalibration((v) => !v)}
                className={`w-11 h-6 flex items-center rounded-full p-1 transition-colors cursor-pointer ${
                  enableCalibration ? 'bg-teal-500 justify-end' : 'bg-slate-700 justify-start'
                }`}
              >
                <span className="bg-white w-4 h-4 rounded-full shadow" />
              </button>
            </div>
          </div>
        </div>

        {/* Local Python Engine Read-Only Notice */}
        <div className="p-6 rounded-2xl dg-glass ring-1 ring-white/[0.06] space-y-4">
          <div className="flex items-center justify-between border-b border-white/[0.06] pb-4">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-xl bg-violet-500/15 text-violet-300">
                <Cpu className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">
                  Local Python Engine & Shadow CNN Parameters
                </h3>
                <p className="text-xs text-slate-400">
                  Governed server-side via `configs/default_config.yaml` and build environment variables when using Local Python mode.
                </p>
              </div>
            </div>
            <span className="px-2.5 py-1 rounded-full text-[11px] bg-slate-800 text-slate-300 font-medium">
              Server / YAML Controlled
            </span>
          </div>

          <div className="p-3.5 rounded-xl bg-[#070b15]/85 ring-1 ring-white/[0.05] flex items-start gap-2.5 text-xs text-slate-400">
            <Info className="w-4 h-4 text-violet-300 shrink-0 mt-0.5" />
            <span>
              Local Python uses the original DriveEyeNet checkpoint, OpenCV camera capture, and SQLite. Browser AI uses getUserMedia and IndexedDB; an optional compatible ONNX model can enable passive CNN diagnostics. No private model is automatically published.
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <div className="p-3 rounded-xl bg-[#070b15]/85 ring-1 ring-white/[0.05]">
              <span className="text-slate-400 flex items-center gap-1.5 mb-1">
                <Globe className="w-3.5 h-3.5 text-cyan-400" /> Local Python REST Gateway
              </span>
              <span className="text-slate-200 font-mono">{apiUrl}</span>
            </div>
            <div className="p-3 rounded-xl bg-[#070b15]/85 ring-1 ring-white/[0.05]">
              <span className="text-slate-400 flex items-center gap-1.5 mb-1">
                <Camera className="w-3.5 h-3.5 text-teal-400" /> Local WebSocket Endpoint
              </span>
              <span className="text-slate-200 font-mono">{wsUrl}</span>
            </div>
          </div>
        </div>

        {/* Form Action Buttons */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <button
            type="button"
            onClick={handleResetDefaults}
            className="flex items-center gap-2 px-4 py-2 rounded-xl bg-white/[0.05] hover:bg-white/[0.09] text-xs font-medium text-slate-200 ring-1 ring-white/[0.08] dg-btn-press dg-focus cursor-pointer"
          >
            <RotateCcw className="w-4 h-4" />
            <span>Reset to Canonical Defaults</span>
          </button>

          <button
            type="submit"
            className="flex items-center gap-2 px-6 py-2.5 rounded-xl bg-gradient-to-r from-teal-400 to-cyan-400 hover:from-teal-300 hover:to-cyan-300 text-slate-950 text-xs font-semibold shadow-lg shadow-teal-500/20 dg-btn-press dg-focus cursor-pointer"
          >
            <Save className="w-4 h-4" />
            <span>Apply Browser AI Settings</span>
          </button>
        </div>
      </form>
    </div>
  );
};
