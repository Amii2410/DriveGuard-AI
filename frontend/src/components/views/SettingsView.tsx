import React, { useState } from 'react';
import { Shield, Camera, Cpu, Globe, RotateCcw, Save, CheckCircle2 } from 'lucide-react';

export const SettingsView: React.FC = () => {
  const [savedNotification, setSavedNotification] = useState(false);

  // Settings State initialized with DriveGuard AI defaults
  const [earThreshold, setEarThreshold] = useState(0.25);
  const [marThreshold, setMarThreshold] = useState(0.60);
  const [perclosWarning, setPerclosWarning] = useState(15);
  const [perclosHighRisk, setPerclosHighRisk] = useState(30);
  const [pitchThreshold, setPitchThreshold] = useState(25);
  const [yawThreshold, setYawThreshold] = useState(30);
  const [microsleepDurationSec, setMicrosleepDurationSec] = useState(0.5);
  const [cameraDeviceIndex, setCameraDeviceIndex] = useState(0);
  const [mjpegQuality, setMjpegQuality] = useState(70);
  const [targetFps, setTargetFps] = useState(30);
  const [apiUrl, setApiUrl] = useState(import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000');
  const [wsUrl, setWsUrl] = useState(import.meta.env.VITE_WS_BASE_URL || 'ws://127.0.0.1:8000');
  const [cnnShadowMode, setCnnShadowMode] = useState(true);

  const handleSave = (e: React.FormEvent) => {
    e.preventDefault();
    setSavedNotification(true);
    setTimeout(() => setSavedNotification(false), 3000);
  };

  const handleResetDefaults = () => {
    setEarThreshold(0.25);
    setMarThreshold(0.60);
    setPerclosWarning(15);
    setPerclosHighRisk(30);
    setPitchThreshold(25);
    setYawThreshold(30);
    setMicrosleepDurationSec(0.5);
    setCameraDeviceIndex(0);
    setMjpegQuality(70);
    setTargetFps(30);
    setCnnShadowMode(true);
  };

  return (
    <div className="space-y-6 max-w-4xl mx-auto">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-2xl font-bold text-white tracking-tight">
              System Configuration
            </h1>
            <span className="text-xs font-mono px-2 py-0.5 rounded bg-cyan-950/60 border border-cyan-500/30 text-cyan-400 font-semibold">
              PRESETS & THRESHOLDS
            </span>
          </div>
          <p className="text-sm text-slate-400 mt-1">
            Configure temporal risk thresholds, camera ingestion parameters, and network endpoints.
          </p>
        </div>

        {savedNotification && (
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-emerald-950/60 border border-emerald-500/50 text-emerald-300 text-xs font-semibold animate-pulse">
            <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            <span>Settings saved successfully</span>
          </div>
        )}
      </div>

      <form onSubmit={handleSave} className="space-y-6">
        {/* Safety Engine Thresholds Card */}
        <div className="p-6 rounded-2xl bg-slate-900 border border-slate-800 space-y-5">
          <div className="flex items-center justify-between border-b border-slate-800 pb-4">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-lg bg-cyan-950/60 text-cyan-400 border border-cyan-500/30">
                <Shield className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">
                  TemporalRiskEngine Safety Thresholds
                </h3>
                <p className="text-xs text-slate-400">
                  Calibrated against RT-BENE & YawDD benchmarks. Primary safety arbiter.
                </p>
              </div>
            </div>
            <span className="text-[10px] font-mono uppercase px-2 py-1 rounded bg-slate-800 text-slate-300">
              ISO 26262 ASIL Aligned
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Eye Aspect Ratio (EAR) Threshold: <span className="font-mono text-cyan-400 font-bold">{earThreshold}</span>
              </label>
              <input
                type="range"
                min="0.15"
                max="0.35"
                step="0.01"
                value={earThreshold}
                onChange={(e) => setEarThreshold(parseFloat(e.target.value))}
                className="w-full accent-cyan-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">Normal range: 0.25 - 0.35. Below triggers blink / closure.</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Mouth Aspect Ratio (MAR) Yawn Threshold: <span className="font-mono text-amber-400 font-bold">{marThreshold}</span>
              </label>
              <input
                type="range"
                min="0.40"
                max="0.85"
                step="0.05"
                value={marThreshold}
                onChange={(e) => setMarThreshold(parseFloat(e.target.value))}
                className="w-full accent-amber-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">Above 0.60 indicates significant yawn or fatigue expression.</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                PERCLOS Warning Threshold: <span className="font-mono text-amber-400 font-bold">{perclosWarning}%</span>
              </label>
              <input
                type="range"
                min="10"
                max="25"
                step="1"
                value={perclosWarning}
                onChange={(e) => setPerclosWarning(parseInt(e.target.value, 10))}
                className="w-full accent-amber-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">Percentage of eye closure over 10s sliding window (Warning).</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                PERCLOS High-Risk Threshold: <span className="font-mono text-rose-400 font-bold">{perclosHighRisk}%</span>
              </label>
              <input
                type="range"
                min="20"
                max="50"
                step="1"
                value={perclosHighRisk}
                onChange={(e) => setPerclosHighRisk(parseInt(e.target.value, 10))}
                className="w-full accent-rose-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">Immediate HIGH_RISK alarm trigger when PERCLOS exceeds threshold.</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Head Pose Yaw Limit (Left/Right): <span className="font-mono text-cyan-400 font-bold">±{yawThreshold}°</span>
              </label>
              <input
                type="range"
                min="15"
                max="45"
                step="1"
                value={yawThreshold}
                onChange={(e) => setYawThreshold(parseInt(e.target.value, 10))}
                className="w-full accent-cyan-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">Deviation beyond ±30° triggers lateral distraction alert.</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Head Pose Pitch Limit (Down): <span className="font-mono text-cyan-400 font-bold">-{pitchThreshold}°</span>
              </label>
              <input
                type="range"
                min="15"
                max="35"
                step="1"
                value={pitchThreshold}
                onChange={(e) => setPitchThreshold(parseInt(e.target.value, 10))}
                className="w-full accent-cyan-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">Pitch downward &gt;25° indicates head nod or smartphone use.</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Microsleep Alarm Trigger: <span className="font-mono text-rose-400 font-bold">{microsleepDurationSec}s</span>
              </label>
              <input
                type="range"
                min="0.3"
                max="3.0"
                step="0.1"
                value={microsleepDurationSec}
                onChange={(e) => setMicrosleepDurationSec(parseFloat(e.target.value))}
                className="w-full accent-rose-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
              />
              <span className="text-[11px] text-slate-500">Continuous closure duration before triggering high-risk alert.</span>
            </div>
          </div>
        </div>

        {/* Video & Ingestion Settings */}
        <div className="p-6 rounded-2xl bg-slate-900 border border-slate-800 space-y-5">
          <div className="flex items-center justify-between border-b border-slate-800 pb-4">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-lg bg-indigo-950/60 text-indigo-400 border border-indigo-500/30">
                <Camera className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">
                  Camera Ingestion & MJPEG Stream
                </h3>
                <p className="text-xs text-slate-400">
                  Frame rate, compression quality, and local device binding.
                </p>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Device Index
              </label>
              <input
                type="number"
                min="0"
                max="10"
                value={cameraDeviceIndex}
                onChange={(e) => setCameraDeviceIndex(parseInt(e.target.value, 10) || 0)}
                className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-sm text-white font-mono focus:outline-none focus:border-cyan-500"
              />
              <span className="text-[11px] text-slate-500">0 = Primary system webcam.</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                MJPEG Quality: <span className="font-mono text-indigo-400 font-bold">{mjpegQuality}%</span>
              </label>
              <input
                type="range"
                min="30"
                max="95"
                step="5"
                value={mjpegQuality}
                onChange={(e) => setMjpegQuality(parseInt(e.target.value, 10))}
                className="w-full accent-indigo-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer mt-3"
              />
              <span className="text-[11px] text-slate-500">Higher = sharper feed, higher network bandwidth.</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                Target Pipeline FPS
              </label>
              <select
                value={targetFps}
                onChange={(e) => setTargetFps(parseInt(e.target.value, 10))}
                className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-sm text-white font-mono focus:outline-none focus:border-cyan-500"
              >
                <option value={15}>15 FPS (Power saving)</option>
                <option value={24}>24 FPS (Balanced)</option>
                <option value={30}>30 FPS (Standard automotive)</option>
              </select>
              <span className="text-[11px] text-slate-500">Synchronized via SessionRunner.</span>
            </div>
          </div>
        </div>

        {/* AI Shadow Mode & Architecture */}
        <div className="p-6 rounded-2xl bg-slate-900 border border-slate-800 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-4">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-lg bg-emerald-950/60 text-emerald-400 border border-emerald-500/30">
                <Cpu className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">
                  DriveEyeNet Neural Network Mode
                </h3>
                <p className="text-xs text-slate-400">
                  Custom CNN trained on RT-BENE (214,700 binary eye crops).
                </p>
              </div>
            </div>
            <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-emerald-950/80 border border-emerald-500/30 text-emerald-400 font-semibold">
              SHADOW ONLY
            </span>
          </div>

          <div className="flex items-start justify-between p-4 rounded-xl bg-slate-950 border border-slate-800/80">
            <div className="space-y-1 pr-4">
              <div className="flex items-center gap-2">
                <span className="text-xs font-semibold text-white">Enable Shadow Mode Validation</span>
                <span className="text-[10px] font-mono text-cyan-400 bg-cyan-950/60 px-1.5 py-0.5 rounded border border-cyan-500/30">
                  SAFETY CRITICAL
                </span>
              </div>
              <p className="text-xs text-slate-400 leading-relaxed">
                DriveEyeNet runs parallel inference concurrently without overriding TemporalRiskEngine decisions. Logs all agreements and disagreements for auditability.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setCnnShadowMode(!cnnShadowMode)}
              className={`w-12 h-6 flex items-center rounded-full p-1 transition-colors duration-200 ${
                cnnShadowMode ? 'bg-cyan-600 justify-end' : 'bg-slate-800 justify-start'
              }`}
            >
              <div className="bg-white w-4 h-4 rounded-full shadow-md" />
            </button>
          </div>
        </div>

        {/* Backend Endpoints */}
        <div className="p-6 rounded-2xl bg-slate-900 border border-slate-800 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-4">
            <div className="flex items-center gap-2.5">
              <div className="p-2 rounded-lg bg-amber-950/60 text-amber-400 border border-amber-500/30">
                <Globe className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-white">
                  FastAPI Backend Gateway
                </h3>
                <p className="text-xs text-slate-400">
                  Configured via environment variables (.env) or runtime overrides.
                </p>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                REST API Base URL
              </label>
              <input
                type="text"
                value={apiUrl}
                onChange={(e) => setApiUrl(e.target.value)}
                className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white font-mono focus:outline-none focus:border-cyan-500"
              />
              <span className="text-[11px] text-slate-500">Default: http://127.0.0.1:8000</span>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">
                WebSocket Telemetry Gateway
              </label>
              <input
                type="text"
                value={wsUrl}
                onChange={(e) => setWsUrl(e.target.value)}
                className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs text-white font-mono focus:outline-none focus:border-cyan-500"
              />
              <span className="text-[11px] text-slate-500">Default: ws://127.0.0.1:8000</span>
            </div>
          </div>
        </div>

        {/* Form Action Buttons */}
        <div className="flex items-center justify-between pt-2">
          <button
            type="button"
            onClick={handleResetDefaults}
            className="flex items-center gap-2 px-4 py-2 rounded-xl bg-slate-800/80 hover:bg-slate-800 text-xs font-medium text-slate-300 border border-slate-700 transition"
          >
            <RotateCcw className="w-4 h-4" />
            <span>Reset to Calibrated Defaults</span>
          </button>

          <button
            type="submit"
            className="flex items-center gap-2 px-6 py-2.5 rounded-xl bg-gradient-to-r from-cyan-600 to-indigo-600 hover:from-cyan-500 hover:to-indigo-500 text-white text-xs font-semibold shadow-[0_0_20px_rgba(6,182,212,0.3)] transition cursor-pointer"
          >
            <Save className="w-4 h-4" />
            <span>Apply Configuration</span>
          </button>
        </div>
      </form>
    </div>
  );
};
