import { useCallback, useEffect, useRef, useState } from 'react';
import { FilesetResolver, FaceLandmarker, NormalizedLandmark } from '@mediapipe/tasks-vision';
import {
  AlertTransitionEvent,
  BrowserDetectorSettings,
  LiveTelemetryPayload,
  RiskLevel,
  SessionStatus,
  TelemetryPoint,
} from '../types';
import { SessionAlertCounts, UseLiveTelemetryReturn } from './useLiveTelemetry';
import {
  calculateEar,
  calculateMar,
  estimateHeadPose,
  HEAD_POSE_LANDMARKS_6,
  LEFT_EYE_LANDMARKS_6,
  MOUTH_INNER_LANDMARKS_8,
  Point2D,
  RIGHT_EYE_LANDMARKS_6,
} from '../cv/metrics';
import { HeadPoseCalibrator } from '../cv/calibration';
import { TemporalRiskEngine } from '../cv/temporalEngine';
import { BrowserEyeClassifier, browserEyeModelUrl } from '../cv/browserEyeClassifier';
import { alertAudio } from '../utils/alertAudio';
import {
  recordBrowserSessionEnd,
  recordBrowserSessionStart,
  recordBrowserTransition,
} from '../services/browserHistoryStore';

const HISTORY_MAX_POINTS = 480;
const GRAPH_SAMPLE_MIN_DT_SEC = 0.2;
const UI_UPDATE_MIN_INTERVAL_MS = 50;

let sharedLandmarkerPromise: Promise<{ landmarker: FaceLandmarker; delegate: 'GPU' | 'CPU' }> | null = null;

async function getOrCreateFaceLandmarker(): Promise<{
  landmarker: FaceLandmarker;
  delegate: 'GPU' | 'CPU';
}> {
  if (!sharedLandmarkerPromise) {
    sharedLandmarkerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
      try {
        const landmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: '/models/face_landmarker.task',
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numFaces: 1,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
        return { landmarker, delegate: 'GPU' as const };
      } catch {
        const landmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: '/models/face_landmarker.task',
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          numFaces: 1,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
        return { landmarker, delegate: 'CPU' as const };
      }
    })().catch((err) => {
      sharedLandmarkerPromise = null;
      throw err;
    });
  }
  return sharedLandmarkerPromise;
}

function drawPolyline(
  ctx: CanvasRenderingContext2D,
  pts: NormalizedLandmark[],
  indices: readonly number[],
  w: number,
  h: number,
  closed: boolean,
  color: string
): void {
  if (indices.length < 2) return;
  ctx.beginPath();
  for (let i = 0; i < indices.length; i += 1) {
    const lm = pts[indices[i]];
    if (!lm) continue;
    const x = lm.x * w;
    const y = lm.y * h;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  if (closed) ctx.closePath();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.75;
  ctx.stroke();
}

function formatCameraError(err: unknown): string {
  if (typeof window !== 'undefined' && !window.isSecureContext) {
    return 'Webcam capture requires HTTPS (or localhost). Open the deployed HTTPS URL to grant camera access.';
  }
  if (err instanceof DOMException) {
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      return 'Camera permission was denied. Allow webcam access in your browser site settings and retry.';
    }
    if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
      return 'No webcam hardware detected on this device.';
    }
    if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
      return 'Webcam is currently busy in another application or browser tab.';
    }
  }
  return err instanceof Error ? err.message : 'Unable to initialize browser webcam monitoring.';
}

export interface BrowserClip {
  label: string;
  media: File | string;
}

export interface BrowserVisionController {
  session: SessionStatus | null;
  telemetryHook: UseLiveTelemetryReturn;
  mediaStream: MediaStream | null;
  videoUrl: string | null;
  playbackTimeRef: React.MutableRefObject<number>;
  failVideo: () => void;
  videoRef: React.RefObject<HTMLVideoElement>;
  canvasRef: React.RefObject<HTMLCanvasElement>;
  showOverlay: boolean;
  setShowOverlay: React.Dispatch<React.SetStateAction<boolean>>;
  actionLoading: boolean;
  errorMessage: string | null;
  clearError: () => void;
  modelLoading: boolean;
  delegateType: 'GPU' | 'CPU' | null;
  measuredLatencyMs: number | null;
  startBrowserSession: (clip?: BrowserClip) => Promise<void>;
  stopBrowserSession: () => Promise<void>;
}

export function useBrowserVisionSession(
  settings: BrowserDetectorSettings,
  onSessionFinished?: () => void
): BrowserVisionController {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [session, setSession] = useState<SessionStatus | null>(null);
  const [mediaStreamState, setMediaStreamState] = useState<MediaStream | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const clipUrlRef = useRef<string | null>(null);
  const playbackTimeRef = useRef(0);
  const startingRef = useRef(false);
  const [telemetry, setTelemetry] = useState<LiveTelemetryPayload | null>(null);
  const [history, setHistory] = useState<TelemetryPoint[]>([]);
  const [alertEvents, setAlertEvents] = useState<AlertTransitionEvent[]>([]);
  const [alertCounts, setAlertCounts] = useState<SessionAlertCounts>({
    warnings: 0,
    highRisks: 0,
    total: 0,
  });
  const [latestAlert, setLatestAlert] = useState<AlertTransitionEvent | null>(null);
  const [faceLost, setFaceLost] = useState<boolean>(false);
  const [isCalibrating, setIsCalibrating] = useState<boolean>(false);
  const [audioEnabled, setAudioEnabled] = useState<boolean>(true);
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [actionLoading, setActionLoading] = useState<boolean>(false);
  const [modelLoading, setModelLoading] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [delegateType, setDelegateType] = useState<'GPU' | 'CPU' | null>(null);
  const [measuredLatencyMs, setMeasuredLatencyMs] = useState<number | null>(null);

  const audioEnabledRef = useRef(audioEnabled);
  audioEnabledRef.current = audioEnabled;
  const showOverlayRef = useRef(showOverlay);
  showOverlayRef.current = showOverlay;
  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const onFinishedRef = useRef(onSessionFinished);
  onFinishedRef.current = onSessionFinished;

  const activeSessionIdRef = useRef<string | null>(null);
  const isRunningRef = useRef<boolean>(false);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const landmarkerRef = useRef<FaceLandmarker | null>(null);
  const engineRef = useRef<TemporalRiskEngine | null>(null);
  const calibratorRef = useRef<HeadPoseCalibrator | null>(null);
  const cnnRef = useRef<BrowserEyeClassifier | null>(null);

  // Per-session metric accumulators for genuine IndexedDB analytics
  const statsRef = useRef({
    startEpochSec: 0,
    startMonoMs: 0,
    lastFrameMonoMs: 0,
    lastVideoTime: -1,
    frameIdx: 0,
    earSum: 0,
    earCount: 0,
    marSum: 0,
    marCount: 0,
    perclosSum: 0,
    perclosCount: 0,
    maxPerclos: null as number | null,
    warningCount: 0,
    highRiskCount: 0,
    normalSec: 0,
    warningSec: 0,
    highRiskSec: 0,
    frameTimestampsMono: [] as number[],
    lastUiFlushMs: 0,
    lastGraphSampleT: -1,
    lastGraphRisk: null as RiskLevel | null,
    latencyEmaMs: null as number | null,
  });

  // Live setting synchronization while running
  useEffect(() => {
    if (!engineRef.current) return;
    engineRef.current.config = {
      ...engineRef.current.config,
      earThreshold: settings.earThreshold,
      marThreshold: settings.marThreshold,
      perclosWarningThreshold: settings.perclosWarningPct / 100.0,
      perclosHighRiskThreshold: settings.perclosHighRiskPct / 100.0,
      yawThresholdDeg: settings.yawThresholdDeg,
      pitchThresholdDeg: settings.pitchThresholdDeg,
      sustainedClosureSec: settings.sustainedClosureSec,
    };
  }, [settings]);

  const releaseCamera = useCallback(() => {
    const cnn = cnnRef.current; cnnRef.current = null;
    if (cnn) void cnn.dispose().catch(() => {});
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => {
        try {
          track.stop();
        } catch {
          // Ignore track stop errors
        }
      });
      streamRef.current = null;
    }
    setMediaStreamState(null);
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
      videoRef.current.removeAttribute('src');
      videoRef.current.load();
    }
    if (clipUrlRef.current?.startsWith('blob:')) URL.revokeObjectURL(clipUrlRef.current);
    clipUrlRef.current = null;
    setVideoUrl(null);
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      if (ctx) {
        ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      }
    }
  }, []);

  const stopBrowserSession = useCallback(async (failureMessage?: string) => {
    if (!isRunningRef.current && !activeSessionIdRef.current) {
      releaseCamera();
      return;
    }
    isRunningRef.current = false;
    const endedId = activeSessionIdRef.current;
    activeSessionIdRef.current = null;

    const clipDuration = clipUrlRef.current ? playbackTimeRef.current : null;
    releaseCamera();

    const st = statsRef.current;
    const endEpochSec = Date.now() / 1000.0;
    const durationSec = Math.max(0, clipDuration ?? (endEpochSec - st.startEpochSec));
    const fps = durationSec > 0 ? st.frameIdx / durationSec : 0;

    if (endedId) {
      await recordBrowserSessionEnd(endedId, {
        end_time: endEpochSec,
        duration_seconds: Number(durationSec.toFixed(2)),
        frames_processed: st.frameIdx,
        effective_fps: Number(fps.toFixed(2)),
        status: failureMessage ? 'ERROR' : 'COMPLETED',
        warning_count: st.warningCount,
        high_risk_count: st.highRiskCount,
        avg_ear: st.earCount > 0 ? Number((st.earSum / st.earCount).toFixed(4)) : null,
        avg_mar: st.marCount > 0 ? Number((st.marSum / st.marCount).toFixed(4)) : null,
        avg_perclos:
          st.perclosCount > 0 ? Number((st.perclosSum / st.perclosCount).toFixed(4)) : null,
        max_perclos: st.maxPerclos !== null ? Number(st.maxPerclos.toFixed(4)) : null,
        normal_seconds: st.frameIdx > 0 ? Number(st.normalSec.toFixed(2)) : null,
        warning_seconds: st.frameIdx > 0 ? Number(st.warningSec.toFixed(2)) : null,
        high_risk_seconds: st.frameIdx > 0 ? Number(st.highRiskSec.toFixed(2)) : null,
      });
    }

    setSession((prev) =>
      prev
        ? {
            ...prev,
            status: failureMessage ? 'ERROR' : 'STOPPED',
            is_active: false,
            frames_processed: st.frameIdx,
            elapsed_seconds: Number(durationSec.toFixed(2)),
            error_message: failureMessage ?? null,
          }
        : null
    );
    setTelemetry(null);
    setLatestAlert(null);
    setFaceLost(false);
    setIsCalibrating(false);
    if (onFinishedRef.current) onFinishedRef.current();
  }, [releaseCamera]);

  const failVideo = useCallback(() => {
    if (!isRunningRef.current) return;
    const message = 'Unable to play this video. Choose a browser-compatible MP4 or WebM file.';
    setErrorMessage(message);
    void stopBrowserSession(message);
  }, [stopBrowserSession]);

  const processFrameLoop = useCallback(() => {
    if (!isRunningRef.current || !activeSessionIdRef.current) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const landmarker = landmarkerRef.current;
    const engine = engineRef.current;
    const calibrator = calibratorRef.current;

    if (
      video &&
      landmarker &&
      engine &&
      calibrator &&
      video.readyState >= 2 &&
      !video.seeking &&
      (!clipUrlRef.current || video.currentTime >= playbackTimeRef.current) &&
      video.videoWidth > 0 &&
      video.videoHeight > 0 &&
      video.currentTime !== statsRef.current.lastVideoTime
    ) {
      const st = statsRef.current;
      const previousVideoTime = st.lastVideoTime;
      st.lastVideoTime = video.currentTime;
      const tFrameStart = performance.now();
      const isClip = clipUrlRef.current !== null;
      if (isClip) playbackTimeRef.current = video.currentTime;
      const elapsedSec = isClip ? video.currentTime : (tFrameStart - st.startMonoMs) / 1000.0;
      const dtSec =
        isClip ? (previousVideoTime < 0 ? 0 : Math.max(0, Math.min(1, video.currentTime - previousVideoTime))) :
        st.lastFrameMonoMs > 0
          ? Math.max(0, Math.min(1.0, (tFrameStart - st.lastFrameMonoMs) / 1000.0))
          : 0;
      st.lastFrameMonoMs = tFrameStart;
      st.frameIdx += 1;

      // Rolling 25-frame FPS
      st.frameTimestampsMono.push(tFrameStart);
      if (st.frameTimestampsMono.length > 25) st.frameTimestampsMono.shift();
      let fps = 0;
      if (st.frameTimestampsMono.length >= 2) {
        const spanMs =
          st.frameTimestampsMono[st.frameTimestampsMono.length - 1] - st.frameTimestampsMono[0];
        fps = spanMs > 0 ? ((st.frameTimestampsMono.length - 1) * 1000.0) / spanMs : 0;
      }

      const w = video.videoWidth;
      const h = video.videoHeight;

      let detection;
      try {
        detection = landmarker.detectForVideo(video, tFrameStart);
      } catch {
        const message = 'Browser vision processing failed. Stop and start the session again.';
        setErrorMessage(message);
        void stopBrowserSession(message);
        return;
      }
      const faceLms = detection.faceLandmarks?.[0] ?? null;
      const faceDetected = Boolean(faceLms && faceLms.length >= 468);

      let earLeft: number | null = null;
      let earRight: number | null = null;
      let earMean: number | null = null;
      let marVal: number | null = null;
      let headPose: { pitch: number; yaw: number; roll: number } | null = null;
      let headPoseFull = null;

      if (faceDetected && faceLms) {
        const toPx = (idx: number): Point2D => [faceLms[idx].x * w, faceLms[idx].y * h];
        try {
          earLeft = calculateEar(LEFT_EYE_LANDMARKS_6.map(toPx));
        } catch {
          earLeft = null;
        }
        try {
          earRight = calculateEar(RIGHT_EYE_LANDMARKS_6.map(toPx));
        } catch {
          earRight = null;
        }
        if (earLeft !== null && earRight !== null) {
          earMean = (earLeft + earRight) / 2.0;
        }
        try {
          marVal = calculateMar(MOUTH_INNER_LANDMARKS_8.map(toPx));
        } catch {
          marVal = null;
        }

        const hpRes = estimateHeadPose(HEAD_POSE_LANDMARKS_6.map(toPx), [w, h]);
        if (hpRes.success) {
          headPoseFull = hpRes;
          headPose = {
            pitch: Number(hpRes.pitch.toFixed(2)),
            yaw: Number(hpRes.yaw.toFixed(2)),
            roll: Number(hpRes.roll.toFixed(2)),
          };
        }
      }

      const cnnShadow = cnnRef.current?.update(video, faceDetected ? faceLms : null, earMean, settingsRef.current.earThreshold, tFrameStart) ?? null;

      // Calibration update
      const calFinished = calibrator.update(elapsedSec, headPoseFull, faceDetected);
      if (calFinished !== null) {
        engine.config.baselineYawDeg = calFinished.baselineYawDeg;
        engine.config.baselinePitchDeg = calFinished.baselinePitchDeg;
      }

      const riskRes = engine.processMeasurement({
        frameIdx: st.frameIdx,
        timestamp: elapsedSec,
        faceDetected,
        earMean,
        mar: marVal,
        pitch: headPose?.pitch ?? null,
        yaw: headPose?.yaw ?? null,
        roll: headPose?.roll ?? null,
        evaluateHeadPose: !calibrator.isCalibrating,
      });

      const inferMs = performance.now() - tFrameStart;
      st.latencyEmaMs = st.latencyEmaMs === null ? inferMs : st.latencyEmaMs * 0.8 + inferMs * 0.2;

      // Accumulate session analytics
      if (earMean !== null) {
        st.earSum += earMean;
        st.earCount += 1;
      }
      if (marVal !== null) {
        st.marSum += marVal;
        st.marCount += 1;
      }
      if (riskRes.perclos.value !== null) {
        st.maxPerclos =
          st.maxPerclos === null
            ? riskRes.perclos.value
            : Math.max(st.maxPerclos, riskRes.perclos.value);
        if (riskRes.perclos.is_valid) {
          st.perclosSum += riskRes.perclos.value;
          st.perclosCount += 1;
        }
      }
      if (riskRes.riskLevel === 'HIGH_RISK') st.highRiskSec += dtSec;
      else if (riskRes.riskLevel === 'WARNING') st.warningSec += dtSec;
      else st.normalSec += dtSec;

      // Draw lightweight synchronized landmark overlay
      if (canvas) {
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.clearRect(0, 0, w, h);
          if (showOverlayRef.current) {
            if (riskRes.riskLevel === 'HIGH_RISK') {
              ctx.strokeStyle = 'rgba(244, 63, 94, 0.72)';
              ctx.lineWidth = 6;
              ctx.strokeRect(3, 3, w - 6, h - 6);
            } else if (riskRes.riskLevel === 'WARNING') {
              ctx.strokeStyle = 'rgba(245, 158, 11, 0.65)';
              ctx.lineWidth = 5;
              ctx.strokeRect(2.5, 2.5, w - 5, h - 5);
            }

            if (faceDetected && faceLms) {
              const eyeClosed = earMean !== null && earMean < settingsRef.current.earThreshold;
              const yawningMouth = marVal !== null && marVal >= settingsRef.current.marThreshold;
              const eyeColor = eyeClosed ? '#f59e0b' : '#2dd4bf';
              const mouthColor = yawningMouth ? '#f59e0b' : '#38bdf8';
              drawPolyline(ctx, faceLms, LEFT_EYE_LANDMARKS_6, w, h, true, eyeColor);
              drawPolyline(ctx, faceLms, RIGHT_EYE_LANDMARKS_6, w, h, true, eyeColor);
              drawPolyline(ctx, faceLms, MOUTH_INNER_LANDMARKS_8, w, h, true, mouthColor);

              ctx.fillStyle = '#a78bfa';
              HEAD_POSE_LANDMARKS_6.forEach((idx) => {
                const lm = faceLms[idx];
                if (!lm) return;
                ctx.beginPath();
                ctx.arc(lm.x * w, lm.y * h, 2.6, 0, Math.PI * 2);
                ctx.fill();
              });
            }
          }
        }
      }

      // Handle immediate alert transitions
      if (riskRes.stateTransition) {
        const tr = riskRes.stateTransition;
        if (tr.currentState === 'WARNING') st.warningCount += 1;
        else if (tr.currentState === 'HIGH_RISK') st.highRiskCount += 1;

        const evt: AlertTransitionEvent = {
          type: 'alert_transition',
          session_id: activeSessionIdRef.current,
          frame_idx: tr.frameIdx,
          timestamp: Number(tr.timestamp.toFixed(3)),
          previous_state: tr.previousState,
          current_state: tr.currentState,
          reasons: [...tr.reasons],
          details: tr.details,
          received_at: Date.now() / 1000,
        };
        setLatestAlert(tr.currentState === 'NORMAL' ? null : evt);
        setAlertEvents((prev) => [evt, ...prev.slice(0, 49)]);
        if (tr.currentState === 'WARNING' || tr.currentState === 'HIGH_RISK') {
          setAlertCounts((prev) => ({
            warnings: prev.warnings + (tr.currentState === 'WARNING' ? 1 : 0),
            highRisks: prev.highRisks + (tr.currentState === 'HIGH_RISK' ? 1 : 0),
            total: prev.total + 1,
          }));
        }
        if (audioEnabledRef.current) {
          if (tr.currentState === 'HIGH_RISK') alertAudio.playHighRiskAlarm();
          else if (tr.currentState === 'WARNING') alertAudio.playWarningChime();
        }
        void recordBrowserTransition({
          session_id: activeSessionIdRef.current,
          frame_idx: tr.frameIdx,
          timestamp: Number(tr.timestamp.toFixed(3)),
          previous_state: tr.previousState,
          current_state: tr.currentState,
          reasons: [...tr.reasons],
          details: tr.details,
          created_at: new Date().toISOString(),
        });
      }

      // Flush React UI telemetry at ~20 Hz cap
      const nowMs = performance.now();
      if (nowMs - st.lastUiFlushMs >= UI_UPDATE_MIN_INTERVAL_MS || riskRes.stateTransition) {
        st.lastUiFlushMs = nowMs;
        const payload: LiveTelemetryPayload = {
          type: 'telemetry',
          session_id: activeSessionIdRef.current,
          frame_idx: st.frameIdx,
          timestamp: Number(elapsedSec.toFixed(3)),
          fps: Number(fps.toFixed(1)),
          is_calibrating: calibrator.isCalibrating,
          face_detected: faceDetected,
          risk_level: riskRes.riskLevel,
          active_reasons: [...riskRes.activeReasons],
          ear:
            faceDetected && (earLeft !== null || earRight !== null)
              ? {
                  left: earLeft !== null ? Number(earLeft.toFixed(4)) : null,
                  right: earRight !== null ? Number(earRight.toFixed(4)) : null,
                  mean: earMean !== null ? Number(earMean.toFixed(4)) : null,
                }
              : null,
          mar: faceDetected && marVal !== null ? Number(marVal.toFixed(4)) : null,
          head_pose: headPose,
          perclos: riskRes.perclos,
          cnn_shadow: cnnShadow, // Observational only; never passed into the risk engine.
        };

        setTelemetry(payload);
        setFaceLost(!faceDetected);
        setIsCalibrating(calibrator.isCalibrating);
        setMeasuredLatencyMs(st.latencyEmaMs !== null ? Number(st.latencyEmaMs.toFixed(1)) : null);
        setSession((prev) =>
          prev
            ? {
                ...prev,
                frames_processed: st.frameIdx,
                elapsed_seconds: Number(elapsedSec.toFixed(2)),
                effective_fps: Number(fps.toFixed(2)),
                latest_risk_level: riskRes.riskLevel,
                smoothed_ear: earMean,
                smoothed_mar: marVal,
                perclos: riskRes.perclos.value,
              }
            : prev
        );

        const shouldGraph =
          st.lastGraphSampleT < 0 ||
          elapsedSec - st.lastGraphSampleT >= GRAPH_SAMPLE_MIN_DT_SEC ||
          riskRes.riskLevel !== st.lastGraphRisk;
        if (shouldGraph) {
          st.lastGraphSampleT = elapsedSec;
          st.lastGraphRisk = riskRes.riskLevel;
          setHistory((prev) => {
            const nextPt: TelemetryPoint = {
              t: Number(elapsedSec.toFixed(3)),
              ear: earMean !== null ? Number(earMean.toFixed(4)) : null,
              mar: marVal !== null ? Number(marVal.toFixed(4)) : null,
              perclos: riskRes.perclos.value !== null ? riskRes.perclos.value * 100 : null,
              pitch: headPose?.pitch ?? null,
              yaw: headPose?.yaw ?? null,
              roll: headPose?.roll ?? null,
              fps: Number(fps.toFixed(1)),
              risk: riskRes.riskLevel,
            };
            const updated = prev.length >= HISTORY_MAX_POINTS ? prev.slice(1) : prev.slice();
            updated.push(nextPt);
            return updated;
          });
        }
      }
    }

    if (clipUrlRef.current && video?.ended) {
      playbackTimeRef.current = video.currentTime;
      void stopBrowserSession();
      return;
    }
    if (isRunningRef.current) {
      rafRef.current = requestAnimationFrame(processFrameLoop);
    }
  }, [stopBrowserSession]);

  const startBrowserSession = useCallback(async (clip?: BrowserClip) => {
    if (isRunningRef.current || startingRef.current) return;
    startingRef.current = true;
    setActionLoading(true);
    setErrorMessage(null);
    setLatestAlert(null);
    setAlertEvents([]);
    setAlertCounts({ warnings: 0, highRisks: 0, total: 0 });
    setHistory([]);
    setTelemetry(null);

    try {
      if (!clip && typeof window !== 'undefined' && !window.isSecureContext) {
        throw new Error('Webcam access requires HTTPS or localhost.');
      }
      if (!clip && (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)) {
        throw new Error('This browser does not support getUserMedia webcam streaming.');
      }

      setModelLoading(true);
      const { landmarker, delegate } = await getOrCreateFaceLandmarker();
      const mediaStream = clip ? null : await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });
      setModelLoading(false);
      setDelegateType(delegate);

      landmarkerRef.current = landmarker;
      streamRef.current = mediaStream;
      setMediaStreamState(mediaStream);
      playbackTimeRef.current = 0;
      const url = clip ? (typeof clip.media === 'string' ? clip.media : URL.createObjectURL(clip.media)) : null;
      clipUrlRef.current = url;
      setVideoUrl(url);

      const s = settingsRef.current;
      engineRef.current = new TemporalRiskEngine({
        earThreshold: s.earThreshold,
        marThreshold: s.marThreshold,
        perclosWarningThreshold: s.perclosWarningPct / 100.0,
        perclosHighRiskThreshold: s.perclosHighRiskPct / 100.0,
        yawThresholdDeg: s.yawThresholdDeg,
        pitchThresholdDeg: s.pitchThresholdDeg,
        sustainedClosureSec: s.sustainedClosureSec,
      });
      calibratorRef.current = new HeadPoseCalibrator({
        durationSec: 3.0,
        minValidSamples: 15,
        enabled: s.enableCalibration,
      });

      const newSessionId =
        typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID()
          : `browser-${Date.now()}`;
      const startEpochSec = Date.now() / 1000.0;
      const nowMono = performance.now();

      statsRef.current = {
        startEpochSec,
        startMonoMs: nowMono,
        lastFrameMonoMs: 0,
        lastVideoTime: -1,
        frameIdx: 0,
        earSum: 0,
        earCount: 0,
        marSum: 0,
        marCount: 0,
        perclosSum: 0,
        perclosCount: 0,
        maxPerclos: null,
        warningCount: 0,
        highRiskCount: 0,
        normalSec: 0,
        warningSec: 0,
        highRiskSec: 0,
        frameTimestampsMono: [],
        lastUiFlushMs: 0,
        lastGraphSampleT: -1,
        lastGraphRisk: null,
        latencyEmaMs: null,
      };

      activeSessionIdRef.current = newSessionId;
      isRunningRef.current = true;
      if (browserEyeModelUrl) {
        void BrowserEyeClassifier.create(browserEyeModelUrl).then(cnn => {
          if (activeSessionIdRef.current === newSessionId && isRunningRef.current) cnnRef.current = cnn;
          else void cnn.dispose().catch(() => {});
        }).catch(error => console.warn('Optional shadow model unavailable:', error));
      }
      setIsCalibrating(s.enableCalibration);

      setSession({
        session_id: newSessionId,
        status: 'RUNNING',
        is_active: true,
        frames_processed: 0,
        elapsed_seconds: 0,
        effective_fps: 0,
        latest_risk_level: 'NORMAL',
        smoothed_ear: null,
        smoothed_mar: null,
        perclos: null,
        source: clip ? clip.label : 'browser_webcam',
        is_webcam: !clip,
        error_message: null,
      });

      await recordBrowserSessionStart(newSessionId, startEpochSec, clip?.label, !clip);

      if (isRunningRef.current) rafRef.current = requestAnimationFrame(processFrameLoop);
    } catch (err) {
      setModelLoading(false);
      isRunningRef.current = false;
      activeSessionIdRef.current = null;
      releaseCamera();
      const friendly = clip ? (err instanceof Error ? err.message : 'Unable to initialize video analysis.') : formatCameraError(err);
      setErrorMessage(friendly);
      setSession({
        session_id: null,
        status: 'ERROR',
        is_active: false,
        frames_processed: 0,
        elapsed_seconds: 0,
        effective_fps: 0,
        latest_risk_level: null,
        smoothed_ear: null,
        smoothed_mar: null,
        perclos: null,
        source: clip ? clip.label : 'browser_webcam',
        is_webcam: !clip,
        error_message: friendly,
      });
    } finally {
      startingRef.current = false;
      setActionLoading(false);
    }
  }, [processFrameLoop, releaseCamera]);

  // Ensure camera track stops cleanly if component unmounts
  useEffect(() => {
    return () => {
      if (isRunningRef.current) {
        isRunningRef.current = false;
      }
      releaseCamera();
    };
  }, [releaseCamera]);

  const telemetryHook: UseLiveTelemetryReturn = {
    wsState: isRunningRef.current ? 'CONNECTED' : 'DISCONNECTED',
    telemetry,
    history,
    alertEvents,
    alertCounts,
    latestAlert,
    faceLost,
    isCalibrating,
    isStale: false,
    audioEnabled,
    setAudioEnabled,
    clearAlert: () => setLatestAlert(null),
    reconnect: () => {},
  };

  return {
    session,
    telemetryHook,
    mediaStream: mediaStreamState,
    videoUrl,
    playbackTimeRef,
    failVideo,
    videoRef,
    canvasRef,
    showOverlay,
    setShowOverlay,
    actionLoading,
    errorMessage,
    clearError: () => setErrorMessage(null),
    modelLoading,
    delegateType,
    measuredLatencyMs,
    startBrowserSession,
    stopBrowserSession,
  };
}
