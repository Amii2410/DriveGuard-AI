import {
  HealthResponse,
  SessionStatus,
  SessionHistoryResponse,
  SessionDetailResponse,
  AnalyticsSummaryData,
  HistoryFilterParams,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

class ApiService {
  private baseUrl: string;

  constructor(baseUrl: string) {
    this.baseUrl = baseUrl.replace(/\/+$/, '');
  }

  async getHealth(): Promise<HealthResponse> {
    const res = await fetch(`${this.baseUrl}/api/health`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (!res.ok) {
      throw new Error(`Health check failed with status: ${res.status}`);
    }
    return res.json();
  }

  async getSessionStatus(sessionId?: string): Promise<SessionStatus> {
    const url = sessionId
      ? `${this.baseUrl}/api/session/status?session_id=${encodeURIComponent(sessionId)}`
      : `${this.baseUrl}/api/session/status`;

    const res = await fetch(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (!res.ok) {
      throw new Error(`Failed to fetch session status: ${res.status}`);
    }
    const data = await res.json();
    return data.session || data;
  }

  async startSession(config?: Record<string, unknown>): Promise<SessionStatus> {
    const res = await fetch(`${this.baseUrl}/api/session/start`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify(config || {}),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Failed to start session (${res.status})`);
    }
    const data = await res.json();
    return data.session || data;
  }

  async stopSession(sessionId?: string): Promise<SessionStatus> {
    const res = await fetch(`${this.baseUrl}/api/session/stop`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify(sessionId ? { session_id: sessionId } : {}),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Failed to stop session (${res.status})`);
    }
    const data = await res.json();
    return data.session || data;
  }

  getLiveStreamUrl(sessionId?: string, quality = 70, overlay = true): string {
    const params = new URLSearchParams();
    if (sessionId) params.set('session_id', sessionId);
    params.set('quality', String(quality));
    params.set('overlay', overlay ? 'true' : 'false');
    return `${this.baseUrl}/api/stream/live?${params.toString()}`;
  }

  getWsTelemetryUrl(sessionId: string): string {
    const envWs = import.meta.env.VITE_WS_BASE_URL;
    let wsBase: string;
    if (envWs) {
      wsBase = envWs.replace(/\/+$/, '');
    } else {
      wsBase = this.baseUrl.replace(/^http/, 'ws');
    }

    // Harmonize localhost vs 127.0.0.1 with current browser window origin
    if (typeof window !== 'undefined' && window.location) {
      if (window.location.hostname === 'localhost' && wsBase.includes('127.0.0.1')) {
        wsBase = wsBase.replace('127.0.0.1', 'localhost');
      } else if (window.location.hostname === '127.0.0.1' && wsBase.includes('localhost')) {
        wsBase = wsBase.replace('localhost', '127.0.0.1');
      }
    }

    return `${wsBase}/ws/telemetry/${encodeURIComponent(sessionId)}`;
  }

  private buildHistoryParams(
    filters?: HistoryFilterParams,
    extra?: Record<string, string | number>
  ): string {
    const params = new URLSearchParams();
    if (extra) {
      Object.entries(extra).forEach(([k, v]) => params.set(k, String(v)));
    }
    if (filters) {
      if (filters.source_type && filters.source_type !== 'all') {
        params.set('source_type', filters.source_type);
      }
      if (filters.status && filters.status !== 'ALL') {
        params.set('status', filters.status);
      }
      if (filters.start_after !== undefined) {
        params.set('start_after', String(filters.start_after));
      }
      if (filters.end_before !== undefined) {
        params.set('end_before', String(filters.end_before));
      }
      if (filters.search && filters.search.trim()) {
        params.set('search', filters.search.trim());
      }
      if (filters.exclude_short_runs) {
        params.set('exclude_short_runs', 'true');
      }
      if (filters.sort_by) {
        params.set('sort_by', filters.sort_by);
      }
      if (filters.sort_dir) {
        params.set('sort_dir', filters.sort_dir);
      }
    }
    const qs = params.toString();
    return qs ? `?${qs}` : '';
  }

  async getHistorySessions(
    limit = 50,
    offset = 0,
    filters?: HistoryFilterParams
  ): Promise<SessionHistoryResponse> {
    const qs = this.buildHistoryParams(filters, { limit, offset });
    const res = await fetch(`${this.baseUrl}/api/history/sessions${qs}`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (!res.ok) {
      throw new Error(`Failed to fetch session history: ${res.status}`);
    }
    return res.json();
  }

  async getSessionDetails(sessionId: string): Promise<SessionDetailResponse> {
    const res = await fetch(`${this.baseUrl}/api/history/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (!res.ok) {
      throw new Error(`Failed to fetch session details: ${res.status}`);
    }
    return res.json();
  }

  async getAnalyticsSummary(filters?: HistoryFilterParams): Promise<AnalyticsSummaryData> {
    const qs = this.buildHistoryParams(filters);
    const res = await fetch(`${this.baseUrl}/api/history/summary${qs}`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (!res.ok) {
      throw new Error(`Failed to fetch analytics summary: ${res.status}`);
    }
    const data = await res.json();
    return data.summary;
  }
}

export const apiService = new ApiService(API_BASE_URL);
