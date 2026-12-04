import { useState, useEffect, useRef, useCallback } from 'react';
import {
  SessionStatus,
  LiveTelemetryPayload,
  AlertTransitionEvent,
  WsConnectionState,
  TelemetryPoint,
} from '../types';
import { apiService } from '../services/api';

class AlertAudio {
  private ctx: AudioContext | null = null;

  private initCtx() {
    if (!this.ctx && typeof window !== 'undefined') {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (AudioCtx) {
        this.ctx = new AudioCtx();
      }
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
  }

  playWarningChime() {
    try {
      this.initCtx();
      if (!this.ctx) return;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(587.33, this.ctx.currentTime);
      gain.gain.setValueAtTime(0.14, this.ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, this.ctx.currentTime + 0.35);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start();
      osc.stop(this.ctx.currentTime + 0.35);
    } catch {
      // Autoplay blocked or AudioContext unavailable
    }
  }

  playHighRiskAlarm() {
    try {
      this.initCtx();
      if (!this.ctx) return;
      const now = this.ctx.currentTime;
      [0, 0.18].forEach((offset) => {
        if (!this.ctx) return;
        const osc = this.ctx.createOscillator();
        const gain = this.ctx.createGain();
        osc.type = 'sawtooth';
        osc.frequency.setValueAtTime(880, now + offset);
        gain.gain.setValueAtTime(0.18, now + offset);
        gain.gain.exponentialRampToValueAtTime(0.001, now + offset + 0.12);
        osc.connect(gain);
        gain.connect(this.ctx.destination);
        osc.start(now + offset);
        osc.stop(now + offset + 0.12);
      });
    } catch {
      // Autoplay blocked or AudioContext unavailable
    }
  }
}

const alertAudio = new AlertAudio();
const HISTORY_MAX_POINTS = 480;
const GRAPH_SAMPLE_MIN_DT_SEC = 0.2; // 5 Hz time-series resolution (~96s window) for smooth low-CPU charts
const UI_UPDATE_MIN_INTERVAL_MS = 50; // ~20 Hz React render cap to keep MJPEG decoding smooth

export interface SessionAlertCounts {
  warnings: number;
  highRisks: number;
  total: number;
}

export interface UseLiveTelemetryReturn {
  wsState: WsConnectionState;
  telemetry: LiveTelemetryPayload | null;
  history: TelemetryPoint[];
  alertEvents: AlertTransitionEvent[];
  alertCounts: SessionAlertCounts;
  latestAlert: AlertTransitionEvent | null;
  faceLost: boolean;
  isCalibrating: boolean;
  isStale: boolean;
  audioEnabled: boolean;
  setAudioEnabled: (enabled: boolean) => void;
  clearAlert: () => void;
  reconnect: () => void;
}

export function useLiveTelemetry(
  session: SessionStatus | null,
  onSessionTerminated?: () => void
): UseLiveTelemetryReturn {
  const [wsState, setWsState] = useState<WsConnectionState>('DISCONNECTED');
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
  const [isStale, setIsStale] = useState<boolean>(false);
  const [audioEnabled, setAudioEnabled] = useState<boolean>(true);

  const audioEnabledRef = useRef<boolean>(audioEnabled);
  audioEnabledRef.current = audioEnabled;

  const onTerminatedRef = useRef(onSessionTerminated);
  onTerminatedRef.current = onSessionTerminated;

  const socketRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<number | null>(null);
  const reconnectAttemptsRef = useRef<number>(0);
  const activeSessionIdRef = useRef<string | null>(null);
  const shouldReconnectRef = useRef<boolean>(false);
  const lastReceivedTimestampRef = useRef<number>(0);

  // Frame-batched UI telemetry state to avoid 30 Hz full-tree React re-renders
  const pendingPayloadRef = useRef<LiveTelemetryPayload | null>(null);
  const rafIdRef = useRef<number | null>(null);
  const lastUiFlushRef = useRef<number>(0);
  const lastGraphSampleTRef = useRef<number>(-1);
  const lastGraphRiskRef = useRef<string | null>(null);
  const seenTransitionKeysRef = useRef<Set<string>>(new Set());

  const flushTelemetry = useCallback(() => {
    rafIdRef.current = null;
    const payload = pendingPayloadRef.current;
    if (!payload) return;
    pendingPayloadRef.current = null;
    lastUiFlushRef.current = performance.now();

    setIsStale(false);
    setTelemetry(payload);
    setFaceLost(!payload.face_detected);
    setIsCalibrating(payload.is_calibrating);

    const shouldRecordPoint =
      lastGraphSampleTRef.current < 0 ||
      payload.timestamp < lastGraphSampleTRef.current ||
      payload.timestamp - lastGraphSampleTRef.current >= GRAPH_SAMPLE_MIN_DT_SEC ||
      payload.risk_level !== lastGraphRiskRef.current;

    if (shouldRecordPoint) {
      lastGraphSampleTRef.current = payload.timestamp;
      lastGraphRiskRef.current = payload.risk_level;
      setHistory((prev) => {
        const nextPt: TelemetryPoint = {
          t: payload.timestamp,
          ear: payload.ear?.mean ?? null,
          mar: payload.mar ?? null,
          perclos:
            payload.perclos?.value !== undefined && payload.perclos?.value !== null
              ? payload.perclos.value * 100
              : null,
          pitch: payload.head_pose?.pitch ?? null,
          yaw: payload.head_pose?.yaw ?? null,
          roll: payload.head_pose?.roll ?? null,
          fps: payload.fps ?? null,
          risk: payload.risk_level,
        };
        const updated = prev.length >= HISTORY_MAX_POINTS ? prev.slice(1) : prev.slice();
        updated.push(nextPt);
        return updated;
      });
    }
  }, []);

  const clearAlert = useCallback(() => {
    setLatestAlert(null);
  }, []);

  const resetSessionTelemetryState = useCallback(() => {
    if (rafIdRef.current !== null) {
      cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }
    pendingPayloadRef.current = null;
    lastGraphSampleTRef.current = -1;
    lastGraphRiskRef.current = null;
    seenTransitionKeysRef.current.clear();
    setTelemetry(null);
    setHistory([]);
    setLatestAlert(null);
    setAlertEvents([]);
    setAlertCounts({ warnings: 0, highRisks: 0, total: 0 });
    setIsStale(false);
    setFaceLost(false);
    setIsCalibrating(false);
  }, []);

  const connect = useCallback(
    (sessionId: string) => {
      if (!sessionId) return;

      if (
        socketRef.current &&
        (socketRef.current.readyState === WebSocket.OPEN ||
          socketRef.current.readyState === WebSocket.CONNECTING) &&
        activeSessionIdRef.current === sessionId
      ) {
        return;
      }

      if (socketRef.current) {
        socketRef.current.onclose = null;
        socketRef.current.onerror = null;
        socketRef.current.onmessage = null;
        socketRef.current.close(1000, 'Reconnecting');
        socketRef.current = null;
      }

      setWsState('CONNECTING');
      shouldReconnectRef.current = true;
      activeSessionIdRef.current = sessionId;
      lastReceivedTimestampRef.current = 0;
      setIsStale(false);

      try {
        const wsUrl = apiService.getWsTelemetryUrl(sessionId);
        const ws = new WebSocket(wsUrl);
        socketRef.current = ws;

        ws.onopen = () => {
          setWsState('CONNECTED');
          reconnectAttemptsRef.current = 0;
        };

        ws.onmessage = (event) => {
          try {
            const data = JSON.parse(event.data);
            if (data.type === 'telemetry') {
              const payload = data as LiveTelemetryPayload;
              lastReceivedTimestampRef.current = Date.now();
              pendingPayloadRef.current = payload;

              const elapsedSinceFlush = performance.now() - lastUiFlushRef.current;
              if (elapsedSinceFlush >= UI_UPDATE_MIN_INTERVAL_MS && rafIdRef.current === null) {
                rafIdRef.current = requestAnimationFrame(flushTelemetry);
              } else if (rafIdRef.current === null) {
                rafIdRef.current = requestAnimationFrame(flushTelemetry);
              }
            } else if (data.type === 'alert_transition') {
              const transition = data as AlertTransitionEvent;
              // Client-side deduplication safety guard by frame_idx + state
              const dedupKey = `${transition.session_id}:${transition.frame_idx}:${transition.current_state}`;
              if (seenTransitionKeysRef.current.has(dedupKey)) {
                return;
              }
              seenTransitionKeysRef.current.add(dedupKey);

              setLatestAlert(transition.current_state === 'NORMAL' ? null : transition);
              setAlertEvents((prev) => [transition, ...prev.slice(0, 49)]);
              if (transition.current_state === 'WARNING' || transition.current_state === 'HIGH_RISK') {
                setAlertCounts((prev) => ({
                  warnings: prev.warnings + (transition.current_state === 'WARNING' ? 1 : 0),
                  highRisks: prev.highRisks + (transition.current_state === 'HIGH_RISK' ? 1 : 0),
                  total: prev.total + 1,
                }));
              }

              if (audioEnabledRef.current) {
                if (transition.current_state === 'HIGH_RISK') {
                  alertAudio.playHighRiskAlarm();
                } else if (transition.current_state === 'WARNING') {
                  alertAudio.playWarningChime();
                }
              }
            } else if (data.type === 'session_terminated') {
              shouldReconnectRef.current = false;
              setWsState('DISCONNECTED');
              resetSessionTelemetryState();
              if (onTerminatedRef.current) {
                onTerminatedRef.current();
              }
            }
          } catch {
            // Non-JSON or malformed packet
          }
        };

        ws.onerror = () => {
          setWsState('ERROR');
          setIsStale(true);
        };

        ws.onclose = (event) => {
          setWsState('DISCONNECTED');
          socketRef.current = null;

          if (shouldReconnectRef.current && event.code !== 1000 && activeSessionIdRef.current) {
            setIsStale(true);
            if (reconnectAttemptsRef.current < 5) {
              const delay = Math.min(1000 * Math.pow(1.5, reconnectAttemptsRef.current), 5000);
              reconnectAttemptsRef.current += 1;
              reconnectTimeoutRef.current = window.setTimeout(() => {
                if (activeSessionIdRef.current && shouldReconnectRef.current) {
                  connect(activeSessionIdRef.current);
                }
              }, delay);
            }
          }
        };
      } catch {
        setWsState('ERROR');
        setIsStale(true);
      }
    },
    [flushTelemetry, resetSessionTelemetryState]
  );

  const disconnect = useCallback(() => {
    shouldReconnectRef.current = false;
    activeSessionIdRef.current = null;
    lastReceivedTimestampRef.current = 0;
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
    }
    if (socketRef.current) {
      socketRef.current.onclose = null;
      socketRef.current.onerror = null;
      socketRef.current.onmessage = null;
      socketRef.current.close(1000, 'Teardown');
      socketRef.current = null;
    }
    setWsState('DISCONNECTED');
    resetSessionTelemetryState();
  }, [resetSessionTelemetryState]);

  const reconnect = useCallback(() => {
    if (session?.session_id && session.is_active) {
      reconnectAttemptsRef.current = 0;
      connect(session.session_id);
    }
  }, [connect, session]);

  useEffect(() => {
    const interval = setInterval(() => {
      if (session?.is_active && wsState === 'CONNECTED') {
        const timeSinceLast = Date.now() - lastReceivedTimestampRef.current;
        if (lastReceivedTimestampRef.current > 0 && timeSinceLast > 2000) {
          setIsStale(true);
        }
      } else if (!session?.is_active) {
        setIsStale(false);
      }
    }, 500);

    return () => clearInterval(interval);
  }, [session?.is_active, wsState]);

  useEffect(() => {
    const currentId = session?.session_id ?? null;
    const isActive = session?.is_active ?? false;
    activeSessionIdRef.current = currentId;

    if (isActive && currentId) {
      resetSessionTelemetryState();
      connect(currentId);
    } else {
      disconnect();
    }
  }, [session?.is_active, session?.session_id, connect, disconnect, resetSessionTelemetryState]);

  return {
    wsState,
    telemetry,
    history,
    alertEvents,
    alertCounts,
    latestAlert,
    faceLost,
    isCalibrating,
    isStale,
    audioEnabled,
    setAudioEnabled,
    clearAlert,
    reconnect,
  };
}
