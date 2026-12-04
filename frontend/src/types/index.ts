export type RiskLevel = 'NORMAL' | 'WARNING' | 'HIGH_RISK';

export type SessionState = 'IDLE' | 'STARTING' | 'RUNNING' | 'STOPPED' | 'ERROR';

export type WsConnectionState = 'CONNECTING' | 'CONNECTED' | 'DISCONNECTED' | 'ERROR';

export interface HealthResponse {
  status: string;
  service?: string;
  version: string;
  engine?: string;
  active_sessions?: number;
  timestamp?: number;
}

export interface TelemetryPoint {
  t: number;
  ear: number | null;
  mar: number | null;
  perclos: number | null;
  pitch: number | null;
  yaw: number | null;
  roll: number | null;
  fps: number | null;
  risk: RiskLevel;
}

export interface SessionStatus {
  session_id: string | null;
  status: SessionState;
  is_active: boolean;
  frames_processed: number;
  elapsed_seconds: number;
  effective_fps: number;
  latest_risk_level: RiskLevel | null;
  smoothed_ear: number | null;
  smoothed_mar: number | null;
  perclos: number | null;
  source?: string;
  is_webcam?: boolean;
  error_message: string | null;
}

export interface HeadPoseData {
  pitch: number;
  yaw: number;
  roll: number;
}

export interface EyeMetrics {
  left: number | null;
  right: number | null;
  mean: number | null;
}

export interface PerclosData {
  value: number | null;
  is_valid: boolean;
  window_duration_sec: number;
}

export interface CnnShadowData {
  prediction: number | null;
  raw_left?: number | null;
  raw_right?: number | null;
  smooth_mean: number | null;
  confidence: number | null;
  agreement: string;
  is_disagreement: boolean;
  latency_ms: number;
}

export interface LiveTelemetryPayload {
  type: 'telemetry';
  session_id: string;
  frame_idx: number;
  timestamp: number;
  fps: number;
  is_calibrating: boolean;
  face_detected: boolean;
  risk_level: RiskLevel;
  active_reasons: string[];
  ear: EyeMetrics | null;
  mar: number | null;
  head_pose: HeadPoseData | null;
  perclos: PerclosData | null;
  cnn_shadow: CnnShadowData | null;
}

export interface AlertTransitionEvent {
  type: 'alert_transition';
  session_id: string;
  frame_idx: number;
  timestamp: number;
  previous_state: RiskLevel;
  current_state: RiskLevel;
  reasons: string[];
  details: Record<string, unknown>;
  received_at: number;
}

export interface HistoricSessionRecord {
  session_id: string;
  start_time: number;
  end_time: number | null;
  duration_seconds: number;
  frames_processed: number;
  effective_fps: number;
  status: string;
  source: string;
  warning_count: number;
  high_risk_count: number;
  avg_ear: number | null;
  avg_mar: number | null;
  avg_perclos: number | null;
  max_perclos: number | null;
  normal_seconds: number | null;
  warning_seconds: number | null;
  high_risk_seconds: number | null;
  is_webcam?: boolean;
  is_short_probe?: boolean;
  created_at: string;
}

export interface SessionTransitionRecord {
  id: number;
  session_id: string;
  frame_idx: number;
  timestamp: number;
  previous_state: RiskLevel;
  current_state: RiskLevel;
  reasons: string[];
  details: Record<string, unknown>;
  created_at: string;
}

export interface SessionHistoryResponse {
  success: boolean;
  total: number;
  limit: number;
  offset: number;
  sessions: HistoricSessionRecord[];
}

export interface SessionDetailResponse {
  success: boolean;
  session: HistoricSessionRecord;
  transitions: SessionTransitionRecord[];
}

export interface HistoryFilterParams {
  source_type?: 'all' | 'webcam' | 'video';
  status?: string;
  start_after?: number;
  end_before?: number;
  search?: string;
  exclude_short_runs?: boolean;
  sort_by?: string;
  sort_dir?: 'asc' | 'desc';
}

export interface DailyActivityPoint {
  date: string;
  sessions: number;
  duration_seconds: number;
  frames_processed: number;
  warning_count: number;
  high_risk_count: number;
}

export interface SessionTrendPoint {
  session_id: string;
  start_time: number;
  duration_seconds: number;
  frames_processed: number;
  effective_fps: number;
  warning_count: number;
  high_risk_count: number;
  avg_ear: number | null;
  avg_mar: number | null;
  avg_perclos: number | null;
  max_perclos: number | null;
  is_webcam: boolean;
  source: string;
  status: string;
}

export interface AnalyticsSummaryData {
  total_sessions: number;
  unfiltered_total_sessions: number;
  short_probe_sessions: number;
  substantive_sessions: number;
  total_duration_seconds: number;
  total_duration_hours: number;
  total_frames_processed: number;
  total_warnings: number;
  total_high_risks: number;
  alert_free_sessions: number;
  overall_avg_ear: number | null;
  overall_avg_mar: number | null;
  overall_avg_perclos: number | null;
  highest_perclos: number | null;
  source_breakdown: {
    webcam_sessions: number;
    video_sessions: number;
    webcam_duration_sec: number;
    video_duration_sec: number;
  };
  status_breakdown: Record<string, number>;
  state_duration_summary: {
    sessions_with_data: number;
    legacy_sessions_without_data: number;
    normal_seconds: number | null;
    warning_seconds: number | null;
    high_risk_seconds: number | null;
  };
  reason_breakdown: { reason: string; count: number }[];
  recovery_transitions: number;
  daily_activity: DailyActivityPoint[];
  session_trends: SessionTrendPoint[];
  recent_sessions: SessionTrendPoint[];
}

export type AppRuntimeMode = 'browser' | 'local_backend' | 'recorded_demo';

export interface BrowserDetectorSettings {
  earThreshold: number;
  marThreshold: number;
  perclosWarningPct: number;
  perclosHighRiskPct: number;
  yawThresholdDeg: number;
  pitchThresholdDeg: number;
  sustainedClosureSec: number;
  enableCalibration: boolean;
}

export const DEFAULT_BROWSER_SETTINGS: BrowserDetectorSettings = {
  earThreshold: 0.25,
  marThreshold: 0.6,
  perclosWarningPct: 15,
  perclosHighRiskPct: 30,
  yawThresholdDeg: 30,
  pitchThresholdDeg: 25,
  sustainedClosureSec: 0.5,
  enableCalibration: true,
};

export type NavTab = 'dashboard' | 'live' | 'analytics' | 'settings';
