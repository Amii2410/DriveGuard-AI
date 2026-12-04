import {
  AnalyticsSummaryData,
  HistoricSessionRecord,
  HistoryFilterParams,
  RiskLevel,
  SessionDetailResponse,
  SessionTransitionRecord,
} from '../types';

export const DEMO_ARCHIVE_NOTICE =
  'Public Evaluation Demo Mode · Displaying genuine recorded aggregate metrics from YawDD (Abtahi et al., ACM MMSys 2014; reports/yawdd_temporal_evaluation.json). No video frames are redistributed; Live webcam monitoring is available in Browser AI; original benchmark video playback requires the local Python backend and dataset.';

const DEMO_BASE_EPOCH = 1761584564; // 2026-10-27T17:02:44Z (report generation epoch)

export const RECORDED_DEMO_SESSIONS: HistoricSessionRecord[] = [
  {
    session_id: 'yawdd-eval-normal-419f',
    start_time: DEMO_BASE_EPOCH,
    end_time: DEMO_BASE_EPOCH + 13.98,
    duration_seconds: 13.98,
    frames_processed: 419,
    effective_fps: 29.97,
    status: 'COMPLETED',
    source: 'data/raw/yawdd/1-FemaleNoGlasses-Normal.avi',
    warning_count: 4,
    high_risk_count: 1,
    avg_ear: 0.3916,
    avg_mar: null,
    avg_perclos: 0.0928,
    max_perclos: null,
    normal_seconds: null,
    warning_seconds: null,
    high_risk_seconds: null,
    is_webcam: false,
    is_short_probe: false,
    created_at: '2026-10-27T17:02:44Z',
  },
  {
    session_id: 'yawdd-eval-talking-560f',
    start_time: DEMO_BASE_EPOCH + 60,
    end_time: DEMO_BASE_EPOCH + 78.69,
    duration_seconds: 18.69,
    frames_processed: 560,
    effective_fps: 29.97,
    status: 'COMPLETED',
    source: 'data/raw/yawdd/1-FemaleNoGlasses-Talking.avi',
    warning_count: 3,
    high_risk_count: 3,
    avg_ear: 0.3142,
    avg_mar: null,
    avg_perclos: 0.1536,
    max_perclos: null,
    normal_seconds: null,
    warning_seconds: null,
    high_risk_seconds: null,
    is_webcam: false,
    is_short_probe: false,
    created_at: '2026-10-27T17:03:44Z',
  },
  {
    session_id: 'yawdd-eval-yawning-387f',
    start_time: DEMO_BASE_EPOCH + 120,
    end_time: DEMO_BASE_EPOCH + 132.91,
    duration_seconds: 12.91,
    frames_processed: 387,
    effective_fps: 29.97,
    status: 'COMPLETED',
    source: 'data/raw/yawdd/1-FemaleNoGlasses-Yawning.avi',
    warning_count: 2,
    high_risk_count: 1,
    avg_ear: 0.3344,
    avg_mar: null,
    avg_perclos: 0.1125,
    max_perclos: null,
    normal_seconds: null,
    warning_seconds: null,
    high_risk_seconds: null,
    is_webcam: false,
    is_short_probe: false,
    created_at: '2026-10-27T17:04:44Z',
  },
];

const mkTransition = (
  id: number,
  session_id: string,
  frame_idx: number,
  timestamp: number,
  previous_state: RiskLevel,
  current_state: RiskLevel,
  reasons: string[]
): SessionTransitionRecord => ({
  id,
  session_id,
  frame_idx,
  timestamp,
  previous_state,
  current_state,
  reasons,
  details: {},
  created_at: '2026-10-27T17:02:44Z',
});

export const RECORDED_DEMO_TRANSITIONS: Record<string, SessionTransitionRecord[]> = {
  'yawdd-eval-normal-419f': [
    mkTransition(1, 'yawdd-eval-normal-419f', 7, 0.234, 'NORMAL', 'WARNING', ['elevated_perclos']),
    mkTransition(2, 'yawdd-eval-normal-419f', 8, 0.267, 'WARNING', 'HIGH_RISK', ['high_perclos']),
    mkTransition(3, 'yawdd-eval-normal-419f', 13, 0.434, 'HIGH_RISK', 'WARNING', ['elevated_perclos']),
    mkTransition(4, 'yawdd-eval-normal-419f', 26, 0.868, 'WARNING', 'NORMAL', []),
    mkTransition(5, 'yawdd-eval-normal-419f', 30, 1.001, 'NORMAL', 'WARNING', ['elevated_perclos']),
    mkTransition(6, 'yawdd-eval-normal-419f', 53, 1.768, 'WARNING', 'NORMAL', []),
    mkTransition(7, 'yawdd-eval-normal-419f', 136, 4.538, 'NORMAL', 'WARNING', ['head_deviation_warning']),
    mkTransition(8, 'yawdd-eval-normal-419f', 141, 4.705, 'WARNING', 'NORMAL', []),
    mkTransition(9, 'yawdd-eval-normal-419f', 157, 5.239, 'NORMAL', 'WARNING', ['head_deviation_warning']),
    mkTransition(10, 'yawdd-eval-normal-419f', 158, 5.272, 'WARNING', 'NORMAL', []),
  ],
  'yawdd-eval-talking-560f': [
    mkTransition(11, 'yawdd-eval-talking-560f', 58, 1.935, 'NORMAL', 'WARNING', ['elevated_perclos']),
    mkTransition(12, 'yawdd-eval-talking-560f', 94, 3.136, 'WARNING', 'HIGH_RISK', ['prolonged_head_deviation']),
    mkTransition(13, 'yawdd-eval-talking-560f', 122, 4.071, 'HIGH_RISK', 'WARNING', ['elevated_perclos']),
    mkTransition(14, 'yawdd-eval-talking-560f', 129, 4.304, 'WARNING', 'HIGH_RISK', ['sustained_eye_closure', 'elevated_perclos']),
    mkTransition(15, 'yawdd-eval-talking-560f', 131, 4.371, 'HIGH_RISK', 'WARNING', ['elevated_perclos']),
    mkTransition(16, 'yawdd-eval-talking-560f', 416, 13.881, 'WARNING', 'NORMAL', []),
    mkTransition(17, 'yawdd-eval-talking-560f', 492, 16.416, 'NORMAL', 'HIGH_RISK', ['sustained_eye_closure']),
    mkTransition(18, 'yawdd-eval-talking-560f', 495, 16.517, 'HIGH_RISK', 'NORMAL', []),
  ],
  'yawdd-eval-yawning-387f': [
    mkTransition(19, 'yawdd-eval-yawning-387f', 30, 1.001, 'NORMAL', 'WARNING', ['elevated_perclos']),
    mkTransition(20, 'yawdd-eval-yawning-387f', 40, 1.335, 'WARNING', 'NORMAL', []),
    mkTransition(21, 'yawdd-eval-yawning-387f', 73, 2.436, 'NORMAL', 'WARNING', ['yawning']),
    mkTransition(22, 'yawdd-eval-yawning-387f', 146, 4.872, 'WARNING', 'HIGH_RISK', ['yawning', 'prolonged_head_deviation']),
    mkTransition(23, 'yawdd-eval-yawning-387f', 192, 6.406, 'HIGH_RISK', 'NORMAL', []),
  ],
};

function filterDemoSessions(filters?: HistoryFilterParams): HistoricSessionRecord[] {
  let rows = [...RECORDED_DEMO_SESSIONS];
  if (filters?.source_type === 'webcam') {
    rows = rows.filter((r) => Boolean(r.is_webcam));
  } else if (filters?.source_type === 'video') {
    rows = rows.filter((r) => !r.is_webcam);
  }
  if (filters?.status && filters.status !== 'ALL') {
    rows = rows.filter((r) => r.status === filters.status);
  }
  if (filters?.search && filters.search.trim()) {
    const q = filters.search.trim().toLowerCase();
    rows = rows.filter(
      (r) =>
        r.session_id.toLowerCase().includes(q) ||
        r.source.toLowerCase().includes(q) ||
        r.status.toLowerCase().includes(q)
    );
  }
  const sortBy = filters?.sort_by || 'start_time';
  const dir = filters?.sort_dir === 'asc' ? 1 : -1;
  rows.sort((a, b) => {
    const va = (a[sortBy as keyof HistoricSessionRecord] ?? -1) as number | string;
    const vb = (b[sortBy as keyof HistoricSessionRecord] ?? -1) as number | string;
    if (va < vb) return -1 * dir;
    if (va > vb) return 1 * dir;
    return 0;
  });
  return rows;
}

export function getDemoHistorySessions(
  limit = 50,
  offset = 0,
  filters?: HistoryFilterParams
) {
  const filtered = filterDemoSessions(filters);
  return {
    success: true,
    total: filtered.length,
    limit,
    offset,
    sessions: filtered.slice(offset, offset + limit),
  };
}

export function getDemoSessionDetails(sessionId: string): SessionDetailResponse | null {
  const sess = RECORDED_DEMO_SESSIONS.find((s) => s.session_id === sessionId);
  if (!sess) return null;
  return {
    success: true,
    session: sess,
    transitions: RECORDED_DEMO_TRANSITIONS[sessionId] || [],
  };
}

export function getDemoAnalyticsSummary(filters?: HistoryFilterParams): AnalyticsSummaryData {
  const rows = filterDemoSessions(filters);
  const totalSessions = rows.length;
  const totalDuration = rows.reduce((acc, r) => acc + r.duration_seconds, 0);
  const totalFrames = rows.reduce((acc, r) => acc + r.frames_processed, 0);
  const totalWarnings = rows.reduce((acc, r) => acc + r.warning_count, 0);
  const totalHigh = rows.reduce((acc, r) => acc + r.high_risk_count, 0);

  const earVals = rows.map((r) => r.avg_ear).filter((v): v is number => v !== null);
  const perclosVals = rows.map((r) => r.avg_perclos).filter((v): v is number => v !== null);

  const reasonCounts: Record<string, number> = {};
  let recoveryTransitions = 0;
  rows.forEach((r) => {
    const trs = RECORDED_DEMO_TRANSITIONS[r.session_id] || [];
    trs.forEach((tr) => {
      if (tr.reasons.length === 0 && tr.current_state === 'NORMAL') {
        recoveryTransitions += 1;
      } else {
        tr.reasons.forEach((rs) => {
          reasonCounts[rs] = (reasonCounts[rs] || 0) + 1;
        });
      }
    });
  });

  return {
    total_sessions: totalSessions,
    unfiltered_total_sessions: RECORDED_DEMO_SESSIONS.length,
    short_probe_sessions: 0,
    substantive_sessions: RECORDED_DEMO_SESSIONS.length,
    total_duration_seconds: Number(totalDuration.toFixed(1)),
    total_duration_hours: Number((totalDuration / 3600).toFixed(3)),
    total_frames_processed: totalFrames,
    total_warnings: totalWarnings,
    total_high_risks: totalHigh,
    alert_free_sessions: rows.filter((r) => r.warning_count === 0 && r.high_risk_count === 0).length,
    overall_avg_ear:
      earVals.length > 0
        ? Number((earVals.reduce((a, b) => a + b, 0) / earVals.length).toFixed(3))
        : null,
    overall_avg_mar: null,
    overall_avg_perclos:
      perclosVals.length > 0
        ? Number((perclosVals.reduce((a, b) => a + b, 0) / perclosVals.length).toFixed(4))
        : null,
    highest_perclos: null,
    source_breakdown: {
      webcam_sessions: 0,
      video_sessions: totalSessions,
      webcam_duration_sec: 0,
      video_duration_sec: Number(totalDuration.toFixed(1)),
    },
    status_breakdown: totalSessions > 0 ? { COMPLETED: totalSessions } : {},
    state_duration_summary: {
      sessions_with_data: 0,
      legacy_sessions_without_data: totalSessions,
      normal_seconds: null,
      warning_seconds: null,
      high_risk_seconds: null,
    },
    reason_breakdown: Object.entries(reasonCounts)
      .map(([reason, count]) => ({ reason, count }))
      .sort((a, b) => b.count - a.count),
    recovery_transitions: recoveryTransitions,
    daily_activity:
      totalSessions > 0
        ? [
            {
              date: '2026-10-27',
              sessions: totalSessions,
              duration_seconds: Number(totalDuration.toFixed(1)),
              frames_processed: totalFrames,
              warning_count: totalWarnings,
              high_risk_count: totalHigh,
            },
          ]
        : [],
    session_trends: rows.map((r) => ({
      session_id: r.session_id,
      start_time: r.start_time,
      duration_seconds: r.duration_seconds,
      frames_processed: r.frames_processed,
      effective_fps: r.effective_fps,
      warning_count: r.warning_count,
      high_risk_count: r.high_risk_count,
      avg_ear: r.avg_ear,
      avg_mar: r.avg_mar,
      avg_perclos: r.avg_perclos,
      max_perclos: r.max_perclos,
      is_webcam: Boolean(r.is_webcam),
      source: r.source,
      status: r.status,
    })),
    recent_sessions: [],
  };
}
