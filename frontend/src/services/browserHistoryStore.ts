/**
 * Browser-Side IndexedDB Session History & Analytics Persistence.
 *
 * Stores strictly non-PII session metadata and discrete risk transition logs
 * locally in the visitor's browser. Raw webcam frames are never stored or uploaded.
 */

import {
  AnalyticsSummaryData,
  DailyActivityPoint,
  HistoricSessionRecord,
  HistoryFilterParams,
  SessionDetailResponse,
  SessionHistoryResponse,
  SessionTransitionRecord,
} from '../types';

const DB_NAME = 'driveguard_browser_history';
const DB_VERSION = 1;
const SESSIONS_STORE = 'sessions';
const TRANSITIONS_STORE = 'transitions';

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB is unavailable in this browser environment.'));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(SESSIONS_STORE)) {
        const s = db.createObjectStore(SESSIONS_STORE, { keyPath: 'session_id' });
        s.createIndex('start_time', 'start_time', { unique: false });
      }
      if (!db.objectStoreNames.contains(TRANSITIONS_STORE)) {
        const t = db.createObjectStore(TRANSITIONS_STORE, { keyPath: 'id', autoIncrement: true });
        t.createIndex('session_id', 'session_id', { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error('Failed to open IndexedDB.'));
  });
}

async function getAllFromStore<T>(storeName: string): Promise<T[]> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, 'readonly');
    const store = tx.objectStore(storeName);
    const req = store.getAll();
    req.onsuccess = () => {
      db.close();
      resolve((req.result || []) as T[]);
    };
    req.onerror = () => {
      db.close();
      reject(req.error || new Error(`Failed reading ${storeName}`));
    };
  });
}

async function getTransitionsForSession(sessionId: string): Promise<SessionTransitionRecord[]> {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(TRANSITIONS_STORE, 'readonly');
    const idx = tx.objectStore(TRANSITIONS_STORE).index('session_id');
    const req = idx.getAll(IDBKeyRange.only(sessionId));
    req.onsuccess = () => {
      db.close();
      const rows = (req.result || []) as SessionTransitionRecord[];
      rows.sort((a, b) => a.frame_idx - b.frame_idx);
      resolve(rows);
    };
    req.onerror = () => {
      db.close();
      reject(req.error || new Error('Failed reading transitions.'));
    };
  });
}

export async function recordBrowserSessionStart(
  sessionId: string,
  startTimeEpochSec: number,
  source = 'browser_webcam',
  isWebcam = true
): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(SESSIONS_STORE, 'readwrite');
      const record: HistoricSessionRecord = {
        session_id: sessionId,
        start_time: startTimeEpochSec,
        end_time: null,
        duration_seconds: 0,
        frames_processed: 0,
        effective_fps: 0,
        status: 'RUNNING',
        source,
        warning_count: 0,
        high_risk_count: 0,
        avg_ear: null,
        avg_mar: null,
        avg_perclos: null,
        max_perclos: null,
        normal_seconds: 0,
        warning_seconds: 0,
        high_risk_seconds: 0,
        is_webcam: isWebcam,
        is_short_probe: false,
        created_at: new Date(startTimeEpochSec * 1000).toISOString(),
      };
      tx.objectStore(SESSIONS_STORE).put(record);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        reject(tx.error);
      };
    });
  } catch {
    // Non-fatal in private browsing or restricted storage
  }
}

export async function recordBrowserTransition(
  transition: Omit<SessionTransitionRecord, 'id'>
): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(TRANSITIONS_STORE, 'readwrite');
      tx.objectStore(TRANSITIONS_STORE).add(transition);
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        reject(tx.error);
      };
    });
  } catch {
    // Non-fatal
  }
}

export async function recordBrowserSessionEnd(
  sessionId: string,
  update: Partial<HistoricSessionRecord>
): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(SESSIONS_STORE, 'readwrite');
      const store = tx.objectStore(SESSIONS_STORE);
      const getReq = store.get(sessionId);
      getReq.onsuccess = () => {
        const existing = getReq.result as HistoricSessionRecord | undefined;
        if (!existing) {
          resolve();
          return;
        }
        const merged: HistoricSessionRecord = {
          ...existing,
          ...update,
          is_short_probe:
            (update.duration_seconds ?? existing.duration_seconds) < 1.0 &&
            (update.frames_processed ?? existing.frames_processed) <= 30,
        };
        store.put(merged);
      };
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        reject(tx.error);
      };
    });
  } catch {
    // Non-fatal
  }
}

export async function reconcileBrowserSessions(): Promise<void> {
  try {
    const all = await getAllFromStore<HistoricSessionRecord>(SESSIONS_STORE);
    const stale = all.filter((s) => s.status === 'RUNNING');
    if (stale.length === 0) return;
    const db = await openDb();
    await new Promise<void>((resolve) => {
      const tx = db.transaction(SESSIONS_STORE, 'readwrite');
      const store = tx.objectStore(SESSIONS_STORE);
      stale.forEach((s) => {
        store.put({
          ...s,
          status: 'INTERRUPTED',
          end_time: s.end_time ?? s.start_time,
        });
      });
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    });
  } catch {
    // Ignore
  }
}

function applySessionFilters(
  rows: HistoricSessionRecord[],
  filters?: HistoryFilterParams
): HistoricSessionRecord[] {
  let out = rows.map((r) => ({
    ...r,
    is_webcam: r.is_webcam ?? true,
    is_short_probe: r.is_short_probe ?? (r.duration_seconds < 1.0 && r.frames_processed <= 30),
  }));

  if (filters?.source_type === 'webcam') {
    out = out.filter((r) => Boolean(r.is_webcam));
  } else if (filters?.source_type === 'video') {
    out = out.filter((r) => !r.is_webcam);
  }
  if (filters?.status && filters.status !== 'ALL') {
    out = out.filter((r) => r.status === filters.status);
  }
  if (filters?.start_after !== undefined) {
    out = out.filter((r) => r.start_time >= filters.start_after!);
  }
  if (filters?.end_before !== undefined) {
    out = out.filter((r) => r.start_time <= filters.end_before!);
  }
  if (filters?.search && filters.search.trim()) {
    const q = filters.search.trim().toLowerCase();
    out = out.filter(
      (r) =>
        r.session_id.toLowerCase().includes(q) ||
        r.source.toLowerCase().includes(q) ||
        r.status.toLowerCase().includes(q)
    );
  }
  if (filters?.exclude_short_runs) {
    out = out.filter((r) => !r.is_short_probe);
  }
  return out;
}

export async function listBrowserSessions(
  limit = 50,
  offset = 0,
  filters?: HistoryFilterParams
): Promise<SessionHistoryResponse> {
  await reconcileBrowserSessions();
  const all = await getAllFromStore<HistoricSessionRecord>(SESSIONS_STORE);
  const filtered = applySessionFilters(all, filters);

  const sortBy = filters?.sort_by || 'start_time';
  const dir = filters?.sort_dir === 'asc' ? 1 : -1;
  filtered.sort((a, b) => {
    const va = (a[sortBy as keyof HistoricSessionRecord] ?? -1) as number | string;
    const vb = (b[sortBy as keyof HistoricSessionRecord] ?? -1) as number | string;
    if (va < vb) return -1 * dir;
    if (va > vb) return 1 * dir;
    return 0;
  });

  return {
    success: true,
    total: filtered.length,
    limit,
    offset,
    sessions: filtered.slice(offset, offset + limit),
  };
}

export async function getBrowserSessionDetails(
  sessionId: string
): Promise<SessionDetailResponse | null> {
  const all = await getAllFromStore<HistoricSessionRecord>(SESSIONS_STORE);
  const sess = all.find((s) => s.session_id === sessionId);
  if (!sess) return null;
  const transitions = await getTransitionsForSession(sessionId);
  return {
    success: true,
    session: sess,
    transitions,
  };
}

export async function getBrowserAnalyticsSummary(
  filters?: HistoryFilterParams
): Promise<AnalyticsSummaryData> {
  await reconcileBrowserSessions();
  const all = await getAllFromStore<HistoricSessionRecord>(SESSIONS_STORE);
  const baseScope = applySessionFilters(all, { ...filters, exclude_short_runs: false });
  const shortProbeCount = baseScope.filter((r) => r.is_short_probe).length;
  const rows = applySessionFilters(all, filters);
  rows.sort((a, b) => a.start_time - b.start_time);

  const allTransitions = await getAllFromStore<SessionTransitionRecord>(TRANSITIONS_STORE);
  const matchingIds = new Set(rows.map((r) => r.session_id));
  const reasonCounts: Record<string, number> = {};
  let recoveryTransitions = 0;

  allTransitions.forEach((tr) => {
    if (!matchingIds.has(tr.session_id)) return;
    if (!tr.reasons || tr.reasons.length === 0) {
      if (tr.current_state === 'NORMAL') recoveryTransitions += 1;
      return;
    }
    tr.reasons.forEach((r) => {
      const key = String(r).trim().toLowerCase();
      if (key) reasonCounts[key] = (reasonCounts[key] || 0) + 1;
    });
  });

  const totalSessions = rows.length;
  const totalDuration = rows.reduce((s, r) => s + (r.duration_seconds || 0), 0);
  const totalFrames = rows.reduce((s, r) => s + (r.frames_processed || 0), 0);
  const totalWarnings = rows.reduce((s, r) => s + (r.warning_count || 0), 0);
  const totalHigh = rows.reduce((s, r) => s + (r.high_risk_count || 0), 0);
  const alertFree = rows.filter((r) => r.warning_count === 0 && r.high_risk_count === 0).length;

  const avgOf = (vals: (number | null)[]): number | null => {
    const valid = vals.filter((v): v is number => v !== null && v !== undefined && Number.isFinite(v));
    if (valid.length === 0) return null;
    return valid.reduce((a, b) => a + b, 0) / valid.length;
  };

  const earAvg = avgOf(rows.map((r) => r.avg_ear));
  const marAvg = avgOf(rows.map((r) => r.avg_mar));
  const perclosAvg = avgOf(rows.map((r) => r.avg_perclos));
  const maxPerclosVals = rows
    .map((r) => r.max_perclos)
    .filter((v): v is number => v !== null && v !== undefined);

  const stateDurRows = rows.filter(
    (r) =>
      r.normal_seconds !== null &&
      r.warning_seconds !== null &&
      r.high_risk_seconds !== null
  );

  const dailyMap: Record<string, DailyActivityPoint> = {};
  const statusBreakdown: Record<string, number> = {};
  let webcamDur = 0;
  let videoDur = 0;
  let webcamCount = 0;
  let videoCount = 0;

  rows.forEach((r) => {
    if (r.is_webcam) {
      webcamCount += 1;
      webcamDur += r.duration_seconds;
    } else {
      videoCount += 1;
      videoDur += r.duration_seconds;
    }
    statusBreakdown[r.status] = (statusBreakdown[r.status] || 0) + 1;
    const day = new Date(r.start_time * 1000).toISOString().slice(0, 10);
    if (!dailyMap[day]) {
      dailyMap[day] = {
        date: day,
        sessions: 0,
        duration_seconds: 0,
        frames_processed: 0,
        warning_count: 0,
        high_risk_count: 0,
      };
    }
    const b = dailyMap[day];
    b.sessions += 1;
    b.duration_seconds = Number((b.duration_seconds + r.duration_seconds).toFixed(1));
    b.frames_processed += r.frames_processed;
    b.warning_count += r.warning_count;
    b.high_risk_count += r.high_risk_count;
  });

  const trends = rows.slice(-40).map((r) => ({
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
  }));

  return {
    total_sessions: totalSessions,
    unfiltered_total_sessions: baseScope.length,
    short_probe_sessions: shortProbeCount,
    substantive_sessions: Math.max(0, baseScope.length - shortProbeCount),
    total_duration_seconds: Number(totalDuration.toFixed(1)),
    total_duration_hours: Number((totalDuration / 3600.0).toFixed(2)),
    total_frames_processed: totalFrames,
    total_warnings: totalWarnings,
    total_high_risks: totalHigh,
    alert_free_sessions: alertFree,
    overall_avg_ear: earAvg !== null ? Number(earAvg.toFixed(3)) : null,
    overall_avg_mar: marAvg !== null ? Number(marAvg.toFixed(3)) : null,
    overall_avg_perclos: perclosAvg !== null ? Number(perclosAvg.toFixed(4)) : null,
    highest_perclos: maxPerclosVals.length > 0 ? Math.max(...maxPerclosVals) : null,
    source_breakdown: {
      webcam_sessions: webcamCount,
      video_sessions: videoCount,
      webcam_duration_sec: Number(webcamDur.toFixed(1)),
      video_duration_sec: Number(videoDur.toFixed(1)),
    },
    status_breakdown: statusBreakdown,
    state_duration_summary: {
      sessions_with_data: stateDurRows.length,
      legacy_sessions_without_data: Math.max(0, totalSessions - stateDurRows.length),
      normal_seconds:
        stateDurRows.length > 0
          ? Number(stateDurRows.reduce((s, r) => s + (r.normal_seconds || 0), 0).toFixed(2))
          : null,
      warning_seconds:
        stateDurRows.length > 0
          ? Number(stateDurRows.reduce((s, r) => s + (r.warning_seconds || 0), 0).toFixed(2))
          : null,
      high_risk_seconds:
        stateDurRows.length > 0
          ? Number(stateDurRows.reduce((s, r) => s + (r.high_risk_seconds || 0), 0).toFixed(2))
          : null,
    },
    reason_breakdown: Object.entries(reasonCounts)
      .map(([reason, count]) => ({ reason, count }))
      .sort((a, b) => b.count - a.count),
    recovery_transitions: recoveryTransitions,
    daily_activity: Object.values(dailyMap).slice(-30),
    session_trends: trends,
    recent_sessions: [...trends.slice(-7)].reverse(),
  };
}

export async function clearBrowserHistory(): Promise<void> {
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction([SESSIONS_STORE, TRANSITIONS_STORE], 'readwrite');
    tx.objectStore(SESSIONS_STORE).clear();
    tx.objectStore(TRANSITIONS_STORE).clear();
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => {
      db.close();
      reject(tx.error);
    };
  });
}
