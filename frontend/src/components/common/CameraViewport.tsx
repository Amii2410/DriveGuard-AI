import React, { useState, useEffect, useRef } from 'react';
import {
  Camera,
  Film,
  Maximize2,
  Minimize2,
  Eye,
  EyeOff,
  AlertTriangle,
  RefreshCw,
  Archive,
  Cpu,
} from 'lucide-react';
import { AppRuntimeMode, SessionStatus } from '../../types';
import { apiService } from '../../services/api';
import { INGESTION_SOURCES } from '../../utils/riskLabels';
import { DriveGuardLogo } from './Logo';

interface CameraViewportProps {
  runtimeMode: AppRuntimeMode;
  session: SessionStatus | null;
  selectedSource: string | number;
  onSelectSource: (source: string | number) => void;
  onStartSession: (sourceOverride?: string | number) => void;
  onStopSession: () => void;
  actionLoading?: boolean;
  onSwitchToDemo?: () => void;
  isCalibrating: boolean;
  faceLost: boolean;
  isTelemetryFresh: boolean;
  fpsDisplay: string;
  compact?: boolean;
  // Browser AI mode props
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
}

const CameraViewportInner: React.FC<CameraViewportProps> = ({
  runtimeMode,
  session,
  selectedSource,
  onSelectSource,
  onStartSession,
  onStopSession,
  actionLoading = false,
  onSwitchToDemo,
  isCalibrating,
  faceLost,
  isTelemetryFresh,
  fpsDisplay,
  compact = false,
  browserStream,
  browserVideoUrl,
  browserPlaybackTimeRef,
  onBrowserVideoError,
  browserDemoAvailable,
  browserVideoRef,
  browserCanvasRef,
  browserOverlay = true,
  onToggleBrowserOverlay,
  browserModelLoading = false,
  browserDelegate = null,
}) => {
  const [quality, setQuality] = useState<number>(75);
  const [localOverlay, setLocalOverlay] = useState<boolean>(true);
  const [streamLoaded, setStreamLoaded] = useState<boolean>(false);
  const [streamError, setStreamError] = useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);

  const containerRef = useRef<HTMLDivElement | null>(null);

  const isBrowserMode = runtimeMode === 'browser';
  const isDemoMode = runtimeMode === 'recorded_demo';
  const isActive = session?.is_active ?? false;
  const sessionId = session?.session_id ?? null;
  const isErrorStatus = session?.status === 'ERROR';
  const showOverlay = isBrowserMode ? browserOverlay : localOverlay;

  useEffect(() => {
    setStreamLoaded(false);
    setStreamError(false);
  }, [sessionId, isActive, localOverlay, runtimeMode]);

  // Bind either webcam or private/approved video across cockpit view mounts.
  useEffect(() => {
    if (!isBrowserMode || !isActive || !browserVideoRef?.current) return;
    const videoEl = browserVideoRef.current;
    let cancelled = false;
    const play = () => {
      if (cancelled) return;
      videoEl.play().then(() => {
        if (!cancelled) { setStreamLoaded(true); setStreamError(false); }
      }).catch(() => {
        if (!cancelled) { setStreamError(true); onBrowserVideoError?.(); }
      });
    };
    const onMetadata = () => {
      if (browserPlaybackTimeRef?.current) videoEl.currentTime = browserPlaybackTimeRef.current;
      play();
    };
    if (browserVideoUrl) {
      videoEl.srcObject = null;
      videoEl.addEventListener('loadedmetadata', onMetadata, { once: true });
      videoEl.src = browserVideoUrl;
    } else if (browserStream) {
      videoEl.srcObject = browserStream;
      play();
    }
    return () => {
      cancelled = true;
      videoEl.removeEventListener('loadedmetadata', onMetadata);
      videoEl.pause();
    };
  }, [isBrowserMode, isActive, browserStream, browserVideoUrl, browserVideoRef, browserPlaybackTimeRef, onBrowserVideoError]);

  useEffect(() => {
    const onFsChange = () => {
      setIsFullscreen(Boolean(document.fullscreenElement));
    };
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  const toggleFullscreen = async () => {
    try {
      if (!document.fullscreenElement && containerRef.current) {
        await containerRef.current.requestFullscreen();
      } else if (document.fullscreenElement) {
        await document.exitFullscreen();
      }
    } catch {
      // Fullscreen API unavailable
    }
  };

  const handleToggleOverlay = () => {
    if (isBrowserMode && onToggleBrowserOverlay) {
      onToggleBrowserOverlay();
    } else {
      setLocalOverlay((v) => !v);
    }
  };

  const mjpegUrl =
    !isBrowserMode && !isDemoMode && sessionId && isActive
      ? apiService.getLiveStreamUrl(sessionId, quality, localOverlay)
      : null;

  const activeIsWebcam = isActive
    ? Boolean(session?.is_webcam)
    : selectedSource === 0;

  const activeSourceLabel = isDemoMode
    ? 'Recorded YawDD Evaluation Archive (Static)'
    : isBrowserMode
    ? `On-Device ${activeIsWebcam ? 'Webcam' : INGESTION_SOURCES.find((s) => s.id === selectedSource)?.shortLabel || 'Video'} · MediaPipe FaceLandmarker${browserDelegate ? ` (${browserDelegate})` : ''}`
    : isActive
    ? session?.is_webcam
      ? 'Local Python Webcam (Device 0)'
      : session?.source?.split('/').pop() || 'Recorded Video'
    : selectedSource === 0
    ? 'Local Python Webcam (Device 0)'
    : INGESTION_SOURCES.find((s) => s.id === selectedSource)?.label || String(selectedSource);

  return (
    <div
      ref={containerRef}
      className="rounded-2xl dg-glass overflow-hidden flex flex-col ring-1 ring-white/[0.07] transition-shadow duration-300"
    >
      {/* Viewport Header */}
      <div className="px-4 py-3 bg-[#070c17]/90 border-b border-white/[0.05] flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div
            className={`h-8 w-8 rounded-xl flex items-center justify-center transition-colors ${
              isDemoMode
                ? 'bg-violet-500/15 text-violet-300'
                : activeIsWebcam
                ? 'bg-teal-500/15 text-teal-400'
                : 'bg-cyan-500/15 text-cyan-400'
            }`}
          >
            {isDemoMode ? (
              <Archive className="w-4 h-4" />
            ) : activeIsWebcam ? (
              <Camera className="w-4 h-4" />
            ) : (
              <Film className="w-4 h-4" />
            )}
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-semibold text-white">Driver Vision Feed</h2>
              <span
                className={`inline-flex items-center gap-1.5 text-[11px] font-medium px-2 py-0.5 rounded-full transition-colors ${
                  isDemoMode
                    ? 'bg-violet-500/15 text-violet-300'
                    : isActive
                    ? 'bg-emerald-500/15 text-emerald-300'
                    : isErrorStatus
                    ? 'bg-rose-500/15 text-rose-300'
                    : 'bg-slate-800/90 text-slate-400'
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    isDemoMode
                      ? 'bg-violet-400'
                      : isActive
                      ? 'bg-emerald-400 animate-pulse'
                      : isErrorStatus
                      ? 'bg-rose-400'
                      : 'bg-slate-500'
                  }`}
                />
                {isDemoMode
                  ? 'Archive'
                  : isActive
                  ? isBrowserMode
                    ? (activeIsWebcam ? 'On-Device Live' : 'Video Analysis')
                    : 'Live'
                  : isErrorStatus
                  ? 'Camera Error'
                  : 'Standby'}
              </span>
            </div>
            <p className="text-xs text-slate-400 truncate max-w-[260px] sm:max-w-md">
              {activeSourceLabel}
            </p>
          </div>
        </div>

        {/* Viewport Quick Controls */}
        <div className="flex items-center gap-2">
          {!isDemoMode && (
            <button
              type="button"
              onClick={handleToggleOverlay}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium dg-btn-press dg-focus cursor-pointer ${
                showOverlay
                  ? 'bg-teal-500/15 text-teal-300 hover:bg-teal-500/25 ring-1 ring-teal-500/30'
                  : 'bg-slate-800/80 text-slate-400 hover:text-slate-200 ring-1 ring-white/[0.06]'
              }`}
              title="Toggle facial landmark & risk edge overlays"
            >
              {showOverlay ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
              <span className="hidden sm:inline">{showOverlay ? 'Landmarks On' : 'Landmarks Off'}</span>
            </button>
          )}

          <button
            type="button"
            onClick={toggleFullscreen}
            aria-label={isFullscreen ? 'Exit fullscreen preview' : 'Fullscreen preview'}
            title={isFullscreen ? 'Exit fullscreen' : 'Fullscreen preview'}
            className="p-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700/80 text-slate-300 hover:text-white ring-1 ring-white/[0.06] dg-btn-press dg-focus cursor-pointer"
          >
            {isFullscreen ? <Minimize2 className="w-4 h-4" /> : <Maximize2 className="w-4 h-4" />}
          </button>
        </div>
      </div>

      {/* Main Camera Stage */}
      <div
        className={`relative w-full bg-[#04070f] flex items-center justify-center overflow-hidden ${
          isFullscreen
            ? 'flex-1'
            : !isActive
            ? 'min-h-[360px] lg:min-h-[352px] lg:aspect-video'
            : compact
            ? 'aspect-video'
            : 'aspect-video max-h-[440px]'
        }`}
      >
        {isDemoMode ? (
          <div className="relative z-10 flex flex-col items-center justify-center text-center p-6 max-w-lg mx-auto space-y-3">
            <div className="h-14 w-14 rounded-2xl bg-violet-500/15 ring-1 ring-violet-400/35 flex items-center justify-center text-violet-300">
              <Archive className="w-7 h-7" />
            </div>
            <h3 className="text-base sm:text-lg font-semibold text-white">
              Recorded Evaluation Archive Mode
            </h3>
            <p className="text-xs sm:text-sm text-slate-400 leading-relaxed">
              Live webcam streaming is inactive in Recorded Evaluation mode. Switch to{' '}
              <strong className="text-teal-300">Browser AI</strong> in the sidebar to run real-time MediaPipe Face Landmarker detection on your webcam, or open <strong className="text-white">Analytics</strong> to inspect archived YawDD metrics.
            </p>
          </div>
        ) : isBrowserMode && isActive ? (
          <>
            <video
              ref={browserVideoRef}
              playsInline
              muted
              onError={() => { if (browserVideoUrl) onBrowserVideoError?.(); }}
              onLoadedData={() => setStreamLoaded(true)}
              className={`w-full h-full object-contain ${activeIsWebcam ? '-scale-x-100' : ''}`}
            />
            <canvas
              ref={browserCanvasRef}
              className={`pointer-events-none absolute inset-0 w-full h-full object-contain ${activeIsWebcam ? '-scale-x-100' : ''}`}
            />

            {(!streamLoaded || browserModelLoading) && !streamError && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#050914]/95 text-center p-6 overflow-hidden">
                <div
                  aria-hidden="true"
                  className="animate-dg-scan pointer-events-none absolute inset-x-0 top-0 h-20 bg-gradient-to-b from-transparent via-teal-400/20 to-transparent border-b border-teal-400/40"
                />
                <div className="relative z-10 flex flex-col items-center">
                  <div className="w-11 h-11 rounded-2xl bg-teal-500/15 ring-1 ring-teal-400/40 flex items-center justify-center mb-3">
                    <div className="w-5 h-5 border-2 border-teal-400 border-t-transparent rounded-full animate-spin" />
                  </div>
                  <p className="text-sm font-semibold text-white">
                    Loading Browser AI Face Landmarker...
                  </p>
                  <p className="text-xs text-slate-400 mt-1">
                    Initializing MediaPipe WASM & selected video source on your device
                  </p>
                </div>
              </div>
            )}

            {streamLoaded && (
              <div className="absolute inset-0 pointer-events-none p-3.5 flex flex-col justify-between">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    {isCalibrating && (
                      <span className="animate-dg-alert px-3 py-1 rounded-full bg-teal-950/90 backdrop-blur-md text-teal-200 text-xs font-medium ring-1 ring-teal-400/45 shadow-lg">
                        Calibrating neutral posture (3s) · Look forward
                      </span>
                    )}
                    {isTelemetryFresh && faceLost && (
                      <span className="animate-dg-alert px-3 py-1 rounded-full bg-amber-950/90 backdrop-blur-md text-amber-200 text-xs font-medium ring-1 ring-amber-400/50 animate-pulse shadow-lg">
                        Driver face not detected
                      </span>
                    )}
                  </div>

                  <span className="px-2.5 py-1 rounded-lg bg-black/65 backdrop-blur-md text-xs font-semibold tabular-nums text-slate-200 ring-1 ring-white/10">
                    {fpsDisplay} FPS
                  </span>
                </div>
              </div>
            )}
          </>
        ) : !isBrowserMode && isActive && mjpegUrl ? (
          <>
            <img
              key={mjpegUrl}
              src={mjpegUrl}
              alt="Live Driver Camera Feed"
              className={`w-full h-full object-contain transition-opacity duration-200 ${
                streamLoaded && !streamError ? 'opacity-100' : 'opacity-0'
              }`}
              onLoad={() => {
                setStreamLoaded(true);
                setStreamError(false);
              }}
              onError={() => {
                setStreamError(true);
              }}
            />

            {!streamLoaded && !streamError && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#050914]/95 text-center p-6 overflow-hidden">
                <div
                  aria-hidden="true"
                  className="animate-dg-scan pointer-events-none absolute inset-x-0 top-0 h-20 bg-gradient-to-b from-transparent via-teal-400/20 to-transparent border-b border-teal-400/40"
                />
                <div className="relative z-10 flex flex-col items-center">
                  <div className="w-11 h-11 rounded-2xl bg-teal-500/15 ring-1 ring-teal-400/40 flex items-center justify-center mb-3">
                    <div className="w-5 h-5 border-2 border-teal-400 border-t-transparent rounded-full animate-spin" />
                  </div>
                  <p className="text-sm font-semibold text-white">
                    {activeIsWebcam ? 'Initializing Webcam & AI Pipeline...' : 'Buffering Benchmark Video...'}
                  </p>
                  <p className="text-xs text-slate-400 mt-1">
                    Warming MediaPipe FaceMesh & DriveEyeNet Shadow Mode
                  </p>
                </div>
              </div>
            )}

            {streamError && (
              <div className="animate-dg-enter absolute inset-0 flex flex-col items-center justify-center bg-[#060a14]/95 text-center p-6 space-y-3">
                <div className="p-3 rounded-2xl bg-amber-500/15 text-amber-400 ring-1 ring-amber-500/30">
                  <AlertTriangle className="w-7 h-7" />
                </div>
                <h4 className="text-base font-semibold text-white">
                  {activeIsWebcam ? 'Webcam Unavailable or Busy' : 'Video Stream Interrupted'}
                </h4>
                <p className="text-xs text-slate-400 max-w-md leading-relaxed">
                  {session?.error_message ||
                    (activeIsWebcam
                      ? 'Unable to read from Physical Camera (Device 0). Ensure no other application is holding the camera or switch to a recorded benchmark video.'
                      : 'Waiting for frames from the backend worker.')}
                </p>
                <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
                  <button
                    type="button"
                    onClick={() => {
                      setStreamError(false);
                      setStreamLoaded(false);
                    }}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 dg-btn-press dg-focus cursor-pointer"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    Retry Stream
                  </button>
                  {activeIsWebcam && (
                    <button
                      type="button"
                      onClick={() => {
                        const fallbackClip = 'data/raw/yawdd/1-FemaleNoGlasses-Yawning.avi';
                        onStopSession();
                        onSelectSource(fallbackClip);
                        setTimeout(() => onStartSession(fallbackClip), 250);
                      }}
                      className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-gradient-to-r from-teal-500 to-emerald-500 hover:from-teal-400 hover:to-emerald-400 text-xs font-semibold text-slate-950 dg-btn-press dg-focus cursor-pointer"
                    >
                      <Film className="w-3.5 h-3.5" />
                      Switch to YawDD Benchmark Video
                    </button>
                  )}
                </div>
              </div>
            )}

            {streamLoaded && !streamError && (
              <div className="absolute inset-0 pointer-events-none p-3.5 flex flex-col justify-between">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    {isCalibrating && (
                      <span className="animate-dg-alert px-3 py-1 rounded-full bg-teal-950/90 backdrop-blur-md text-teal-200 text-xs font-medium ring-1 ring-teal-400/45 shadow-lg">
                        Calibrating neutral posture (3s) · Look forward
                      </span>
                    )}
                    {isTelemetryFresh && faceLost && (
                      <span className="animate-dg-alert px-3 py-1 rounded-full bg-amber-950/90 backdrop-blur-md text-amber-200 text-xs font-medium ring-1 ring-amber-400/50 animate-pulse shadow-lg">
                        Driver face not detected
                      </span>
                    )}
                  </div>

                  <span className="px-2.5 py-1 rounded-lg bg-black/65 backdrop-blur-md text-xs font-semibold tabular-nums text-slate-200 ring-1 ring-white/10">
                    {fpsDisplay} FPS
                  </span>
                </div>
              </div>
            )}
          </>
        ) : (
          /* Standby / Error Preview State */
          <div className="relative z-10 flex flex-col items-center justify-center text-center p-5 sm:p-7 max-w-xl mx-auto space-y-4">
            <div className="relative">
              {!isErrorStatus && (
                <div
                  aria-hidden="true"
                  className="absolute inset-0 rounded-2xl bg-teal-400/20 blur-xl"
                />
              )}
              <div
                className={`relative h-14 w-14 rounded-2xl flex items-center justify-center ring-1 ${
                  isErrorStatus
                    ? 'bg-rose-500/15 text-rose-400 ring-rose-500/30'
                    : 'bg-[#0c1424] ring-teal-400/30'
                }`}
              >
                {isErrorStatus ? (
                  <AlertTriangle className="w-7 h-7" />
                ) : (
                  <DriveGuardLogo size={36} />
                )}
              </div>
            </div>

            <div className="space-y-1.5">
              <h3 className="text-base sm:text-lg font-semibold text-white">
                {isErrorStatus
                  ? 'Vision Source Initialization Failed'
                  : actionLoading ? 'Starting Vision Engine…' : 'Cockpit Vision Ready'}
              </h3>
              <p className="text-xs sm:text-sm text-slate-400 leading-relaxed max-w-md mx-auto">
                {isErrorStatus
                  ? session?.error_message ||
                    'Could not open the selected source. Check camera permissions or choose a browser-compatible video.'
                  : actionLoading
                  ? 'Initializing the selected source. Please wait…'
                  : isBrowserMode
                  ? (selectedSource === 0 ? 'Choose a video source below, then Start Monitoring. Webcam and clips are analyzed privately in your browser.' : browserDemoAvailable ? 'Start Monitoring to play and analyze the demo clip.' : 'Start Monitoring to select a private MP4 or WebM video for this scenario. No upload or Python required.')
                  : 'Select your live webcam or recorded YawDD clip, then click Start Monitoring above to stream telemetry.'}
              </p>
            </div>

            {isErrorStatus && isBrowserMode && onSwitchToDemo && (
              <button
                type="button"
                onClick={onSwitchToDemo}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-violet-500/20 hover:bg-violet-500/30 text-violet-200 ring-1 ring-violet-400/40 text-xs font-medium dg-focus cursor-pointer"
              >
                <Archive className="w-3.5 h-3.5" />
                <span>View Recorded Evaluation Archive Instead</span>
              </button>
            )}

            {(!isDemoMode) && (
              <div className="w-full grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-left">
                {INGESTION_SOURCES.map((src) => {
                  const selected = selectedSource === src.id;
                  return (
                    <button
                      key={String(src.id)}
                      type="button"
                      onClick={() => onSelectSource(src.id)}
                      disabled={actionLoading}
                      className={`p-3 rounded-xl text-left dg-btn-press dg-focus cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed transition-all duration-150 ${
                        selected
                          ? 'bg-gradient-to-br from-teal-500/18 via-cyan-500/10 to-violet-500/10 ring-1 ring-teal-400/60 text-white shadow-[0_8px_24px_rgba(20,184,166,0.16)]'
                          : 'bg-[#090f1c]/90 ring-1 ring-white/[0.06] text-slate-300 hover:bg-[#10182b] hover:ring-white/[0.14]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold flex items-center gap-1.5">
                          {src.isWebcam ? (
                            <Camera className="w-3.5 h-3.5 text-teal-400" />
                          ) : (
                            <Film className="w-3.5 h-3.5 text-cyan-400" />
                          )}
                          {isBrowserMode && !src.isWebcam ? src.shortLabel : src.label}
                        </span>
                        <span
                          className={`text-[10px] font-medium px-1.5 py-0.5 rounded ${
                            src.isWebcam
                              ? 'bg-teal-500/15 text-teal-300'
                              : 'bg-cyan-500/15 text-cyan-300'
                          }`}
                        >
                          {src.isWebcam ? 'Webcam' : 'Video'}
                        </span>
                      </div>
                      <p className="text-[11px] text-slate-400 mt-1 line-clamp-1">
                        {isBrowserMode && !src.isWebcam ? 'Real video analysis · private on-device' : src.description}
                      </p>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Viewport Footer Controls */}
      <div className="px-4 py-2.5 bg-[#070c17]/90 border-t border-white/[0.05] flex flex-wrap items-center justify-between gap-3 text-xs">
        {isBrowserMode ? (
          <>
            <span className="inline-flex items-center gap-1.5 text-slate-400">
              <Cpu className="w-3.5 h-3.5 text-teal-400" />
              <span>
                MediaPipe Face Landmarker ({browserDelegate || 'WASM'}) · Private In-Browser Processing
              </span>
            </span>
            <span className="text-[11px] text-slate-400">
              {isActive
                ? `${activeIsWebcam ? 'Streaming Camera' : 'Analyzing Video'} · ${showOverlay ? 'Overlay Active' : 'Raw Feed'}`
                : 'Ready to monitor'}
            </span>
          </>
        ) : isDemoMode ? (
          <>
            <span className="text-slate-400">Static Evaluation Archive · Zero live capture</span>
            <span className="text-[11px] text-violet-300">YawDD Benchmark Summary</span>
          </>
        ) : (
          <>
            <label className="flex items-center gap-2.5 text-slate-400">
              <span>Stream Quality</span>
              <input
                type="range"
                min="40"
                max="95"
                step="5"
                value={quality}
                onChange={(e) => setQuality(Number(e.target.value))}
                className="w-24 accent-teal-400 dg-focus cursor-pointer"
              />
              <span className="tabular-nums text-slate-200 font-medium w-8">{quality}%</span>
            </label>

            <span className="text-[11px] text-slate-400">
              {isActive
                ? `Streaming JPEG @ ${quality}% · ${showOverlay ? 'Overlay Active' : 'Raw Feed'}`
                : `Source: ${activeSourceLabel}`}
            </span>
          </>
        )}
      </div>
    </div>
  );
};

export const CameraViewport = React.memo(CameraViewportInner);
