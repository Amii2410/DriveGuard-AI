import React, { useState, useEffect, useCallback, useMemo } from 'react';
import {
  CheckCircle2,
  Shield,
  Brain,
  Clock,
  ShieldAlert,
  RotateCcw,
  Calendar,
  FileText,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  FolderOpen,
  Download,
  Search,
  Filter,
  ArrowUpDown,
  Camera,
  Film,
  Info,
  BarChart3,
  Trash2,
  Cpu,
  Server,
  Archive,
} from 'lucide-react';
import {
  AppRuntimeMode,
  HistoricSessionRecord,
  SessionDetailResponse,
  AnalyticsSummaryData,
  HistoryFilterParams,
} from '../../types';
import { apiService } from '../../services/api';
import {
  clearBrowserHistory,
  getBrowserAnalyticsSummary,
  getBrowserSessionDetails,
  listBrowserSessions,
} from '../../services/browserHistoryStore';
import {
  getDemoAnalyticsSummary,
  getDemoHistorySessions,
  getDemoSessionDetails,
} from '../../data/recordedEvaluationDemo';
import { formatElapsedDuration, formatReasonMeta } from '../../utils/riskLabels';
import { AnalyticsCharts } from '../common/AnalyticsCharts';
import { LoadingSpinner } from '../common/LoadingSpinner';
import { ErrorState } from '../common/ErrorState';
import { EmptyState } from '../common/EmptyState';

type DatePreset = 'all' | '24h' | '7d' | '30d' | 'custom';
type AnalyticsSourceStore = 'browser_idb' | 'local_sqlite' | 'recorded_archive';
type SortField =
  | 'start_time'
  | 'duration_seconds'
  | 'frames_processed'
  | 'avg_ear'
  | 'max_perclos'
  | 'warning_count'
  | 'status';

const PAGE_SIZE = 15;

function escapeCsvCell(value: unknown): string {
  const str = value === null || value === undefined ? '' : String(value);
  const safe = /^[=+\-@]/.test(str) ? `'${str}` : str;
  if (/[",\n\r]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

interface AnalyticsViewProps {
  runtimeMode?: AppRuntimeMode;
  archiveSource?: string | null;
}

export const AnalyticsView: React.FC<AnalyticsViewProps> = ({ runtimeMode = 'browser', archiveSource = null }) => {
  const defaultStore: AnalyticsSourceStore =
    archiveSource !== null ? 'recorded_archive' : runtimeMode === 'local_backend'
      ? 'local_sqlite'
      : runtimeMode === 'recorded_demo'
      ? 'recorded_archive'
      : 'browser_idb';

  const [analyticsStore, setAnalyticsStore] = useState<AnalyticsSourceStore>(defaultStore);
  const [confirmClear, setConfirmClear] = useState<boolean>(false);
  const [clearing, setClearing] = useState<boolean>(false);

  useEffect(() => {
    setAnalyticsStore(
      archiveSource !== null ? 'recorded_archive' : runtimeMode === 'local_backend'
        ? 'local_sqlite'
        : runtimeMode === 'recorded_demo'
        ? 'recorded_archive'
        : 'browser_idb'
    );
  }, [runtimeMode, archiveSource]);

  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [exporting, setExporting] = useState<boolean>(false);

  const [summary, setSummary] = useState<AnalyticsSummaryData | null>(null);
  const [sessions, setSessions] = useState<HistoricSessionRecord[]>([]);
  const [totalSessions, setTotalSessions] = useState<number>(0);

  // Filters, search, sorting, pagination
  const [datePreset, setDatePreset] = useState<DatePreset>('all');
  const [customStartDate, setCustomStartDate] = useState<string>('');
  const [customEndDate, setCustomEndDate] = useState<string>('');
  const [sourceType, setSourceType] = useState<'all' | 'webcam' | 'video'>('all');
  const [statusFilter, setStatusFilter] = useState<string>('ALL');
  const [searchText, setSearchText] = useState<string>(archiveSource ?? '');
  const [excludeShortRuns, setExcludeShortRuns] = useState<boolean>(true);
  const [sortBy, setSortBy] = useState<SortField>('start_time');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');
  const [page, setPage] = useState<number>(0);

  // Inline expandable session row details
  const [expandedSessionId, setExpandedSessionId] = useState<string | null>(null);
  const [detailCache, setDetailCache] = useState<Record<string, SessionDetailResponse>>({});
  const [detailLoadingId, setDetailLoadingId] = useState<string | null>(null);

  const [benchmarksExpanded, setBenchmarksExpanded] = useState<boolean>(false);

  const activeFilters: HistoryFilterParams = useMemo(() => {
    const nowSec = Math.floor(Date.now() / 1000);
    let startAfter: number | undefined;
    let endBefore: number | undefined;

    if (datePreset === '24h') {
      startAfter = nowSec - 86400;
    } else if (datePreset === '7d') {
      startAfter = nowSec - 7 * 86400;
    } else if (datePreset === '30d') {
      startAfter = nowSec - 30 * 86400;
    } else if (datePreset === 'custom') {
      if (customStartDate) {
        const parsedStart = Date.parse(`${customStartDate}T00:00:00`);
        if (!Number.isNaN(parsedStart)) startAfter = Math.floor(parsedStart / 1000);
      }
      if (customEndDate) {
        const parsedEnd = Date.parse(`${customEndDate}T23:59:59`);
        if (!Number.isNaN(parsedEnd)) endBefore = Math.floor(parsedEnd / 1000);
      }
    }

    return {
      source_type: sourceType,
      status: statusFilter,
      start_after: startAfter,
      end_before: endBefore,
      search: searchText,
      exclude_short_runs: excludeShortRuns,
      sort_by: sortBy,
      sort_dir: sortDir,
    };
  }, [
    datePreset,
    customStartDate,
    customEndDate,
    sourceType,
    statusFilter,
    searchText,
    excludeShortRuns,
    sortBy,
    sortDir,
  ]);

  const fetchData = useCallback(async () => {
    setLoading(true);
    setError(null);
    if (analyticsStore === 'recorded_archive') {
      const sumData = getDemoAnalyticsSummary(activeFilters);
      const histData = getDemoHistorySessions(PAGE_SIZE, page * PAGE_SIZE, activeFilters);
      setSummary(sumData);
      setSessions(histData.sessions || []);
      setTotalSessions(histData.total || 0);
      setLoading(false);
      return;
    }
    try {
      const [sumData, histData] =
        analyticsStore === 'browser_idb'
          ? await Promise.all([
              getBrowserAnalyticsSummary(activeFilters),
              listBrowserSessions(PAGE_SIZE, page * PAGE_SIZE, activeFilters),
            ])
          : await Promise.all([
              apiService.getAnalyticsSummary(activeFilters),
              apiService.getHistorySessions(PAGE_SIZE, page * PAGE_SIZE, activeFilters),
            ]);
      setSummary(sumData);
      setSessions(histData.sessions || []);
      setTotalSessions(histData.total || 0);
    } catch (err: unknown) {
      const msg =
        err instanceof Error
          ? err.message
          : analyticsStore === 'local_sqlite'
          ? 'Local Python backend unreachable. Switch to Browser AI (IndexedDB) or Recorded Archive above.'
          : 'Failed to load session history';
      setError(msg);
    } finally {
      setLoading(false);
    }
  }, [activeFilters, page, analyticsStore]);

  useEffect(() => {
    fetchData();
  }, [fetchData]);

  // Reset to page 0 when filters or store change
  useEffect(() => {
    setPage(0);
    setExpandedSessionId(null);
  }, [
    analyticsStore,
    datePreset,
    customStartDate,
    customEndDate,
    sourceType,
    statusFilter,
    searchText,
    excludeShortRuns,
    sortBy,
    sortDir,
  ]);

  const handleClearBrowserHistory = async () => {
    setClearing(true);
    try {
      await clearBrowserHistory();
      setConfirmClear(false);
      setDetailCache({});
      setExpandedSessionId(null);
      await fetchData();
    } finally {
      setClearing(false);
    }
  };

  const handleToggleExpandSession = async (sessionId: string) => {
    if (expandedSessionId === sessionId) {
      setExpandedSessionId(null);
      return;
    }
    setExpandedSessionId(sessionId);
    if (detailCache[sessionId]) return;

    setDetailLoadingId(sessionId);
    if (analyticsStore === 'recorded_archive') {
      const det = getDemoSessionDetails(sessionId);
      if (det) {
        setDetailCache((prev) => ({ ...prev, [sessionId]: det }));
      }
      setDetailLoadingId(null);
      return;
    }
    try {
      const det =
        analyticsStore === 'browser_idb'
          ? await getBrowserSessionDetails(sessionId)
          : await apiService.getSessionDetails(sessionId);
      if (det) {
        setDetailCache((prev) => ({ ...prev, [sessionId]: det }));
      }
    } catch {
      // Leave uncached on fetch failure
    } finally {
      setDetailLoadingId(null);
    }
  };

  const handleSort = (field: SortField) => {
    if (sortBy === field) {
      setSortDir((d) => (d === 'desc' ? 'asc' : 'desc'));
    } else {
      setSortBy(field);
      setSortDir('desc');
    }
  };

  const handleExportCsv = async () => {
    setExporting(true);
    try {
      const fullData =
        analyticsStore === 'recorded_archive'
          ? getDemoHistorySessions(500, 0, activeFilters)
          : analyticsStore === 'browser_idb'
          ? await listBrowserSessions(500, 0, activeFilters)
          : await apiService.getHistorySessions(500, 0, activeFilters);
      const rows = fullData.sessions || [];
      const headers = [
        'session_id',
        'source_type',
        'source',
        'started_iso',
        'duration_seconds',
        'frames_processed',
        'effective_fps',
        'status',
        'warning_count',
        'high_risk_count',
        'avg_ear',
        'avg_mar',
        'avg_perclos',
        'max_perclos',
        'normal_seconds',
        'warning_seconds',
        'high_risk_seconds',
      ];
      const csvLines = [
        headers.join(','),
        ...rows.map((r) =>
          [
            r.session_id,
            r.is_webcam ? 'webcam' : 'recorded_video',
            r.source,
            new Date(r.start_time * 1000).toISOString(),
            r.duration_seconds,
            r.frames_processed,
            r.effective_fps,
            r.status,
            r.warning_count,
            r.high_risk_count,
            r.avg_ear ?? 'N/A',
            r.avg_mar ?? 'N/A',
            r.avg_perclos !== null && r.avg_perclos !== undefined
              ? `${(r.avg_perclos * 100).toFixed(2)}%`
              : 'N/A',
            r.max_perclos !== null && r.max_perclos !== undefined
              ? `${(r.max_perclos * 100).toFixed(2)}%`
              : 'N/A',
            r.normal_seconds ?? 'N/A',
            r.warning_seconds ?? 'N/A',
            r.high_risk_seconds ?? 'N/A',
          ]
            .map(escapeCsvCell)
            .join(',')
        ),
      ];
      const blob = new Blob([csvLines.join('\n')], { type: 'text/csv;charset=utf-8;' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `driveguard-sessions-${new Date().toISOString().slice(0, 10)}.csv`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } finally {
      setExporting(false);
    }
  };

  const formatDuration = (seconds: number) => {
    if (seconds < 60) return `${seconds.toFixed(1)}s`;
    const mins = Math.floor(seconds / 60);
    const secs = Math.round(seconds % 60);
    return `${mins}m ${secs}s`;
  };

  const totalPages = Math.max(1, Math.ceil(totalSessions / PAGE_SIZE));

  return (
    <div className="space-y-6">
      {/* Page Header + Store Switcher + Export & Refresh */}
      <div className="animate-dg-enter rounded-2xl dg-surface-elevated p-5 flex flex-col gap-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h1 className="text-xl sm:text-2xl font-bold text-white tracking-tight">
              Vigilance Analytics & Session Intelligence
            </h1>
            <p className="text-xs sm:text-sm text-slate-400 mt-1">
              {analyticsStore === 'browser_idb'
                ? 'Viewing your private on-device Browser AI sessions stored locally in IndexedDB.'
                : analyticsStore === 'recorded_archive'
                ? 'Viewing static recorded YawDD benchmark evaluation results (distinct from your live sessions).'
                : 'Viewing local FastAPI SQLite session persistence logs.'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {analyticsStore === 'browser_idb' && totalSessions > 0 && (
              confirmClear ? (
                <div className="inline-flex items-center gap-1.5 bg-rose-950/60 ring-1 ring-rose-500/40 px-2.5 py-1.5 rounded-xl text-xs">
                  <span className="text-rose-200">Delete all browser sessions?</span>
                  <button
                    type="button"
                    disabled={clearing}
                    onClick={handleClearBrowserHistory}
                    className="px-2 py-0.5 rounded bg-rose-600 hover:bg-rose-500 text-white font-semibold cursor-pointer"
                  >
                    {clearing ? 'Clearing...' : 'Confirm'}
                  </button>
                  <button
                    type="button"
                    onClick={() => setConfirmClear(false)}
                    className="px-2 py-0.5 rounded bg-white/10 text-slate-200 cursor-pointer"
                  >
                    Cancel
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => setConfirmClear(true)}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-rose-500/12 hover:bg-rose-500/20 text-rose-300 ring-1 ring-rose-500/30 text-xs font-medium dg-focus cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>Clear Browser History</span>
                </button>
              )
            )}

            <button
              type="button"
              onClick={handleExportCsv}
              disabled={loading || exporting || totalSessions === 0}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-teal-500/15 hover:bg-teal-500/25 text-teal-200 ring-1 ring-teal-400/35 text-xs font-semibold dg-btn-press dg-focus cursor-pointer disabled:opacity-45"
            >
              <Download className="w-3.5 h-3.5" />
              <span>{exporting ? 'Exporting...' : 'Export CSV'}</span>
            </button>

            <button
              type="button"
              onClick={fetchData}
              disabled={loading}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white/[0.05] hover:bg-white/[0.09] text-slate-200 ring-1 ring-white/[0.08] text-xs font-medium dg-btn-press dg-focus cursor-pointer disabled:opacity-50"
            >
              <RotateCcw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              <span>Refresh</span>
            </button>
          </div>
        </div>

        {/* Data Source Selector Pills (Clearly separates Browser Sessions vs Recorded Benchmarks vs Local SQLite) */}
        <div className="flex flex-wrap items-center gap-2 pt-1 border-t border-white/[0.06]">
          <span className="text-xs text-slate-400 mr-1">Dataset Source:</span>
          {[
            { id: 'browser_idb', label: 'My Browser AI Sessions (IndexedDB)', icon: Cpu },
            { id: 'recorded_archive', label: 'Recorded YawDD Evaluation Archive', icon: Archive },
            { id: 'local_sqlite', label: 'Local Python SQLite DB', icon: Server },
          ].map((opt) => {
            const Icon = opt.icon;
            const active = analyticsStore === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => {
                  setAnalyticsStore(opt.id as AnalyticsSourceStore);
                  setSearchText('');
                }}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium dg-focus cursor-pointer transition-colors ${
                  active
                    ? opt.id === 'recorded_archive'
                      ? 'bg-violet-500/20 text-violet-200 ring-1 ring-violet-400/45'
                      : 'bg-teal-500/20 text-teal-200 ring-1 ring-teal-400/45'
                    : 'bg-[#060a14]/80 text-slate-400 hover:text-white ring-1 ring-white/[0.06]'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{opt.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Interactive Filters Bar */}
      <div className="animate-dg-enter rounded-2xl dg-glass p-4 ring-1 ring-white/[0.06] space-y-3">
        <div className="flex flex-wrap items-center gap-2.5">
          {/* Search Input */}
          <div className="relative flex-1 min-w-[200px]">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={searchText}
              onChange={(e) => setSearchText(e.target.value)}
              placeholder="Search by session ID, video file, or status..."
              className="w-full pl-9 pr-3 py-2 rounded-xl bg-[#060a14]/90 text-xs text-white placeholder-slate-500 ring-1 ring-white/[0.08] focus:ring-teal-400/60 focus:outline-none"
            />
          </div>

          {/* Date Presets */}
          <div className="flex items-center bg-[#060a14]/90 p-1 rounded-xl ring-1 ring-white/[0.07]">
            {(
              [
                { id: 'all', label: 'All Time' },
                { id: '24h', label: '24h' },
                { id: '7d', label: '7d' },
                { id: '30d', label: '30d' },
                { id: 'custom', label: 'Custom' },
              ] as const
            ).map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => setDatePreset(p.id)}
                className={`px-2.5 py-1 rounded-lg text-xs font-medium cursor-pointer transition-colors ${
                  datePreset === p.id
                    ? 'bg-teal-500/20 text-teal-200 ring-1 ring-teal-400/40'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          {/* Source Filter */}
          <select
            aria-label="Filter by source"
            value={sourceType}
            onChange={(e) => setSourceType(e.target.value as 'all' | 'webcam' | 'video')}
            className="px-3 py-2 rounded-xl bg-[#060a14]/90 text-xs text-slate-200 ring-1 ring-white/[0.08] dg-focus cursor-pointer"
          >
            <option value="all">All Sources</option>
            <option value="webcam">Webcam Only</option>
            <option value="video">Recorded Video Only</option>
          </select>

          {/* Status Filter */}
          <select
            aria-label="Filter by status"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="px-3 py-2 rounded-xl bg-[#060a14]/90 text-xs text-slate-200 ring-1 ring-white/[0.08] dg-focus cursor-pointer"
          >
            <option value="ALL">All Statuses</option>
            <option value="COMPLETED">Completed</option>
            <option value="INTERRUPTED">Interrupted</option>
            <option value="ERROR">Error</option>
            <option value="RUNNING">Running</option>
          </select>

          {/* Non-destructive Probe Filter */}
          <button
            type="button"
            onClick={() => setExcludeShortRuns((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium ring-1 dg-focus cursor-pointer transition-colors ${
              excludeShortRuns
                ? 'bg-violet-500/15 text-violet-200 ring-violet-400/40'
                : 'bg-[#060a14]/90 text-slate-400 ring-white/[0.08] hover:text-white'
            }`}
            title="Filter out sub-second (<=30 frame) automated test/probe runs non-destructively"
          >
            <Filter className="w-3.5 h-3.5" />
            <span>{excludeShortRuns ? 'Substantive Runs Only' : 'All DB Records'}</span>
          </button>
        </div>

        {datePreset === 'custom' && (
          <div className="flex flex-wrap items-center gap-3 pt-1 text-xs text-slate-300">
            <label className="flex items-center gap-2">
              <span className="text-slate-400">From:</span>
              <input
                type="date"
                value={customStartDate}
                onChange={(e) => setCustomStartDate(e.target.value)}
                className="px-2.5 py-1 rounded-lg bg-[#060a14] ring-1 ring-white/10 text-white"
              />
            </label>
            <label className="flex items-center gap-2">
              <span className="text-slate-400">To:</span>
              <input
                type="date"
                value={customEndDate}
                onChange={(e) => setCustomEndDate(e.target.value)}
                className="px-2.5 py-1 rounded-lg bg-[#060a14] ring-1 ring-white/10 text-white"
              />
            </label>
          </div>
        )}
      </div>

      {/* Data Integrity Transparency Strip */}
      {!loading && summary && summary.short_probe_sessions > 0 && (
        <div className="rounded-xl bg-violet-950/25 ring-1 ring-violet-400/25 px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-2 text-slate-300">
            <Info className="w-4 h-4 text-violet-300 shrink-0" />
            <span>
              Database contains <strong className="text-white">{summary.unfiltered_total_sessions}</strong> total rows ({summary.substantive_sessions} substantive monitoring sessions and{' '}
              <strong className="text-violet-200">{summary.short_probe_sessions}</strong> sub-second &le;30-frame automated test/probe runs). Zero records deleted.
            </span>
          </div>
          {excludeShortRuns && (
            <button
              type="button"
              onClick={() => setExcludeShortRuns(false)}
              className="text-violet-300 hover:text-violet-200 underline font-medium cursor-pointer"
            >
              Show all {summary.unfiltered_total_sessions} rows
            </button>
          )}
        </div>
      )}

      {/* Skeleton Loading State */}
      {loading && (
        <div className="space-y-6" aria-label="Loading analytics">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {[0, 1, 2, 3].map((idx) => (
              <div key={idx} className="p-5 rounded-2xl dg-glass ring-1 ring-white/[0.06] space-y-3">
                <div className="h-3 w-24 rounded dg-skeleton" />
                <div className="h-8 w-20 rounded dg-skeleton" />
                <div className="h-3 w-32 rounded dg-skeleton" />
              </div>
            ))}
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {[0, 1, 2].map((idx) => (
              <div key={idx} className="p-5 rounded-2xl dg-glass ring-1 ring-white/[0.06] h-48 dg-skeleton" />
            ))}
          </div>
        </div>
      )}

      {error && !loading && (
        <ErrorState title="Unable to Load Session Analytics" message={error} onRetry={fetchData} />
      )}

      {!loading && !error && summary && (
        <div className="space-y-6">
          {/* Genuine Aggregate KPI Cards (Unscientific Safety Index removed) */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] flex items-center justify-between gap-3">
              <div>
                <span className="text-xs font-medium text-slate-400 block">Filtered Sessions</span>
                <div className="text-2xl sm:text-3xl font-bold text-white tabular-nums mt-1">
                  {summary.total_sessions}
                </div>
                <span className="text-[11px] text-slate-400 mt-1 block tabular-nums">
                  {summary.alert_free_sessions} alert-free · {summary.total_frames_processed.toLocaleString()} frames
                </span>
              </div>
              <div className="p-3 rounded-xl bg-teal-500/12 text-teal-400 shrink-0">
                <Calendar className="w-5 h-5" />
              </div>
            </div>

            <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] flex items-center justify-between gap-3">
              <div>
                <span className="text-xs font-medium text-slate-400 block">Monitored Duration</span>
                <div className="text-2xl sm:text-3xl font-bold text-white tabular-nums mt-1">
                  {formatDuration(summary.total_duration_seconds)}
                </div>
                <span className="text-[11px] text-cyan-300 mt-1 block tabular-nums">
                  {summary.total_duration_hours} total hours analyzed
                </span>
              </div>
              <div className="p-3 rounded-xl bg-cyan-500/12 text-cyan-400 shrink-0">
                <Clock className="w-5 h-5" />
              </div>
            </div>

            <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] flex items-center justify-between gap-3">
              <div>
                <span className="text-xs font-medium text-slate-400 block">Recorded Escalations</span>
                <div className="text-2xl sm:text-3xl font-bold text-amber-300 tabular-nums mt-1">
                  {summary.total_warnings + summary.total_high_risks}
                </div>
                <span className="text-[11px] text-slate-400 mt-1 block tabular-nums">
                  {summary.total_warnings} Warnings · {summary.total_high_risks} High Risk
                </span>
              </div>
              <div className="p-3 rounded-xl bg-amber-500/12 text-amber-400 shrink-0">
                <ShieldAlert className="w-5 h-5" />
              </div>
            </div>

            <div className="rounded-2xl dg-glass dg-card-hover p-5 ring-1 ring-white/[0.06] flex items-center justify-between gap-3">
              <div>
                <span className="text-xs font-medium text-slate-400 block">Mean Biometrics</span>
                <div className="text-2xl sm:text-3xl font-bold text-white tabular-nums mt-1">
                  {summary.overall_avg_ear !== null ? summary.overall_avg_ear.toFixed(3) : 'N/A'}
                  <span className="text-xs font-normal text-slate-400 ml-1">EAR</span>
                </div>
                <span className="text-[11px] text-slate-400 mt-1 block tabular-nums">
                  Peak PERCLOS:{' '}
                  {summary.highest_perclos !== null
                    ? `${(summary.highest_perclos * 100).toFixed(1)}%`
                    : 'Unavailable'}
                </span>
              </div>
              <div className="p-3 rounded-xl bg-violet-500/12 text-violet-300 shrink-0">
                <CheckCircle2 className="w-5 h-5" />
              </div>
            </div>
          </div>

          {/* Visual Analytics Charts ABOVE Session History Table */}
          <AnalyticsCharts summary={summary} />

          {/* Searchable, Sortable, Paginated Session History Table */}
          <div className="rounded-2xl dg-glass ring-1 ring-white/[0.06] overflow-hidden">
            <div className="p-4 bg-[#070b15]/90 border-b border-white/[0.06] flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <FileText className="w-4 h-4 text-teal-400" />
                <h3 className="text-sm font-semibold text-white">Session History Log</h3>
                <span className="text-xs text-slate-400 tabular-nums">
                  ({totalSessions} matching)
                </span>
              </div>
              <span className="text-xs text-slate-400">
                Click any session row to inspect measurements & transition events
              </span>
            </div>

            {sessions.length === 0 ? (
              <div className="p-8">
                <EmptyState
                  icon={FolderOpen}
                  title="No Matching Sessions"
                  description="Adjust your search or filters above, or start a live monitoring session from the Dashboard."
                />
              </div>
            ) : (
              <>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-[#070b15]/60 text-slate-400 border-b border-white/[0.06]">
                      <tr>
                        <th className="py-3 px-4 font-semibold">Source & Session</th>
                        <th className="py-3 px-4 font-semibold">
                          <button
                            type="button"
                            onClick={() => handleSort('start_time')}
                            className="inline-flex items-center gap-1 hover:text-white cursor-pointer"
                          >
                            Started <ArrowUpDown className="w-3 h-3" />
                          </button>
                        </th>
                        <th className="py-3 px-4 font-semibold">
                          <button
                            type="button"
                            onClick={() => handleSort('duration_seconds')}
                            className="inline-flex items-center gap-1 hover:text-white cursor-pointer"
                          >
                            Duration <ArrowUpDown className="w-3 h-3" />
                          </button>
                        </th>
                        <th className="py-3 px-4 font-semibold">
                          <button
                            type="button"
                            onClick={() => handleSort('frames_processed')}
                            className="inline-flex items-center gap-1 hover:text-white cursor-pointer"
                          >
                            Frames <ArrowUpDown className="w-3 h-3" />
                          </button>
                        </th>
                        <th className="py-3 px-4 font-semibold">
                          <button
                            type="button"
                            onClick={() => handleSort('avg_ear')}
                            className="inline-flex items-center gap-1 hover:text-white cursor-pointer"
                          >
                            Avg EAR <ArrowUpDown className="w-3 h-3" />
                          </button>
                        </th>
                        <th className="py-3 px-4 font-semibold">
                          <button
                            type="button"
                            onClick={() => handleSort('max_perclos')}
                            className="inline-flex items-center gap-1 hover:text-white cursor-pointer"
                          >
                            Max PERCLOS <ArrowUpDown className="w-3 h-3" />
                          </button>
                        </th>
                        <th className="py-3 px-4 font-semibold">
                          <button
                            type="button"
                            onClick={() => handleSort('warning_count')}
                            className="inline-flex items-center gap-1 hover:text-white cursor-pointer"
                          >
                            Alerts (W/H) <ArrowUpDown className="w-3 h-3" />
                          </button>
                        </th>
                        <th className="py-3 px-4 font-semibold">
                          <button
                            type="button"
                            onClick={() => handleSort('status')}
                            className="inline-flex items-center gap-1 hover:text-white cursor-pointer"
                          >
                            Status <ArrowUpDown className="w-3 h-3" />
                          </button>
                        </th>
                        <th className="py-3 px-4 font-semibold text-right">Details</th>
                      </tr>
                    </thead>

                    <tbody className="divide-y divide-white/[0.05] tabular-nums">
                      {sessions.map((s) => {
                        const isExpanded = expandedSessionId === s.session_id;
                        const cachedDetail = detailCache[s.session_id];
                        const isFetchingDetail = detailLoadingId === s.session_id;

                        return (
                          <React.Fragment key={s.session_id}>
                            <tr
                              onClick={() => handleToggleExpandSession(s.session_id)}
                              className={`transition-colors cursor-pointer ${
                                isExpanded ? 'bg-teal-500/[0.07]' : 'hover:bg-white/[0.03]'
                              }`}
                            >
                              <td className="py-3 px-4">
                                <div className="flex items-center gap-2">
                                  {s.is_webcam ? (
                                    <Camera className="w-3.5 h-3.5 text-teal-400 shrink-0" />
                                  ) : (
                                    <Film className="w-3.5 h-3.5 text-violet-300 shrink-0" />
                                  )}
                                  <div className="min-w-0">
                                    <span className="text-slate-100 font-medium block truncate max-w-[180px]">
                                      {s.is_webcam
                                        ? 'Live Webcam'
                                        : s.source.split('/').pop() || s.source}
                                    </span>
                                    <span className="text-[11px] text-slate-500">
                                      {s.session_id.slice(0, 8)}
                                      {s.is_short_probe ? ' · short probe' : ''}
                                    </span>
                                  </div>
                                </div>
                              </td>
                              <td className="py-3 px-4 text-slate-300">
                                {new Date(s.start_time * 1000).toLocaleString([], {
                                  month: 'short',
                                  day: 'numeric',
                                  hour: '2-digit',
                                  minute: '2-digit',
                                })}
                              </td>
                              <td className="py-3 px-4 text-slate-200 font-medium">
                                {formatDuration(s.duration_seconds)}
                              </td>
                              <td className="py-3 px-4 text-slate-300">{s.frames_processed}</td>
                              <td className="py-3 px-4 text-slate-300">
                                {s.avg_ear !== null ? s.avg_ear.toFixed(3) : 'Unavailable'}
                              </td>
                              <td className="py-3 px-4 text-slate-300">
                                {s.max_perclos !== null
                                  ? `${(s.max_perclos * 100).toFixed(1)}%`
                                  : 'Unavailable'}
                              </td>
                              <td className="py-3 px-4">
                                <span className="text-amber-300 font-semibold">{s.warning_count}</span>
                                <span className="text-slate-500"> / </span>
                                <span className="text-rose-400 font-semibold">{s.high_risk_count}</span>
                              </td>
                              <td className="py-3 px-4">
                                <span
                                  className={`px-2 py-0.5 rounded-full text-[11px] font-semibold ${
                                    s.status === 'COMPLETED'
                                      ? 'bg-emerald-500/15 text-emerald-300'
                                      : s.status === 'RUNNING'
                                      ? 'bg-cyan-500/15 text-cyan-300 animate-pulse'
                                      : s.status === 'INTERRUPTED'
                                      ? 'bg-amber-500/15 text-amber-300'
                                      : 'bg-rose-500/15 text-rose-300'
                                  }`}
                                >
                                  {s.status}
                                </span>
                              </td>
                              <td className="py-3 px-4 text-right">
                                <ChevronDown
                                  className={`w-4 h-4 inline-block text-slate-400 transition-transform duration-200 ${
                                    isExpanded ? 'rotate-180 text-teal-400' : ''
                                  }`}
                                />
                              </td>
                            </tr>

                            {/* Expandable Inline Session Detail Row */}
                            {isExpanded && (
                              <tr className="bg-[#050914]/90">
                                <td colSpan={9} className="p-4 sm:p-5">
                                  {isFetchingDetail ? (
                                    <LoadingSpinner label="Loading historical measurements & transitions..." />
                                  ) : (
                                    <div className="space-y-4">
                                      <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5">
                                        <div className="p-3 rounded-xl bg-[#0b1222] ring-1 ring-white/[0.05]">
                                          <span className="text-[11px] text-slate-400 block">Effective FPS</span>
                                          <span className="text-sm font-semibold text-white">
                                            {s.effective_fps ? `${s.effective_fps.toFixed(1)} FPS` : 'Unavailable'}
                                          </span>
                                        </div>
                                        <div className="p-3 rounded-xl bg-[#0b1222] ring-1 ring-white/[0.05]">
                                          <span className="text-[11px] text-slate-400 block">Avg EAR</span>
                                          <span className="text-sm font-semibold text-teal-300">
                                            {s.avg_ear !== null ? s.avg_ear.toFixed(3) : 'Unavailable'}
                                          </span>
                                        </div>
                                        <div className="p-3 rounded-xl bg-[#0b1222] ring-1 ring-white/[0.05]">
                                          <span className="text-[11px] text-slate-400 block">Avg MAR</span>
                                          <span className="text-sm font-semibold text-cyan-300">
                                            {s.avg_mar !== null ? s.avg_mar.toFixed(3) : 'Unavailable'}
                                          </span>
                                        </div>
                                        <div className="p-3 rounded-xl bg-[#0b1222] ring-1 ring-white/[0.05]">
                                          <span className="text-[11px] text-slate-400 block">Avg PERCLOS</span>
                                          <span className="text-sm font-semibold text-white">
                                            {s.avg_perclos !== null
                                              ? `${(s.avg_perclos * 100).toFixed(1)}%`
                                              : 'Unavailable'}
                                          </span>
                                        </div>
                                        <div className="p-3 rounded-xl bg-[#0b1222] ring-1 ring-white/[0.05]">
                                          <span className="text-[11px] text-slate-400 block">Max PERCLOS</span>
                                          <span className="text-sm font-semibold text-rose-300">
                                            {s.max_perclos !== null
                                              ? `${(s.max_perclos * 100).toFixed(1)}%`
                                              : 'Unavailable'}
                                          </span>
                                        </div>
                                        <div className="p-3 rounded-xl bg-[#0b1222] ring-1 ring-white/[0.05]">
                                          <span className="text-[11px] text-slate-400 block">State Durations</span>
                                          <span className="text-xs font-medium text-slate-200">
                                            {s.normal_seconds !== null &&
                                            s.warning_seconds !== null &&
                                            s.high_risk_seconds !== null
                                              ? `N ${s.normal_seconds.toFixed(0)}s · W ${s.warning_seconds.toFixed(0)}s · H ${s.high_risk_seconds.toFixed(0)}s`
                                              : 'Unavailable (legacy)'}
                                          </span>
                                        </div>
                                      </div>

                                      <div className="space-y-2">
                                        <h4 className="text-xs font-semibold text-slate-200">
                                          Persisted Risk Transition Timeline (
                                          {cachedDetail?.transitions.length ?? 0} events)
                                        </h4>
                                        {!cachedDetail || cachedDetail.transitions.length === 0 ? (
                                          <p className="text-xs text-slate-500 py-2">
                                            No escalated state transitions logged in this session.
                                          </p>
                                        ) : (
                                          <div className="space-y-1.5 max-h-52 overflow-y-auto pr-1">
                                            {cachedDetail.transitions.map((tr) => (
                                              <div
                                                key={tr.id}
                                                className={`p-2.5 rounded-xl flex flex-wrap items-center justify-between gap-2 text-xs ring-1 ${
                                                  tr.current_state === 'HIGH_RISK'
                                                    ? 'bg-rose-500/10 ring-rose-500/30 text-rose-200'
                                                    : tr.current_state === 'WARNING'
                                                    ? 'bg-amber-500/10 ring-amber-500/30 text-amber-200'
                                                    : 'bg-emerald-500/10 ring-emerald-500/25 text-emerald-200'
                                                }`}
                                              >
                                                <div>
                                                  <span className="font-semibold">
                                                    {tr.previous_state} → {tr.current_state}
                                                  </span>
                                                  <span className="text-slate-400 ml-2">
                                                    Frame #{tr.frame_idx}
                                                  </span>
                                                  {tr.reasons && tr.reasons.length > 0 && (
                                                    <span className="block text-[11px] text-slate-300 mt-0.5">
                                                      {tr.reasons
                                                        .map((r) => formatReasonMeta(r).title)
                                                        .join(' · ')}
                                                    </span>
                                                  )}
                                                </div>
                                                <span className="text-[11px] text-slate-300 tabular-nums">
                                                  T+ {formatElapsedDuration(tr.timestamp)}
                                                </span>
                                              </div>
                                            ))}
                                          </div>
                                        )}
                                      </div>
                                    </div>
                                  )}
                                </td>
                              </tr>
                            )}
                          </React.Fragment>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {/* Pagination Bar */}
                <div className="px-4 py-3 bg-[#070b15]/70 border-t border-white/[0.06] flex flex-wrap items-center justify-between gap-3 text-xs text-slate-400">
                  <span className="tabular-nums">
                    Showing {page * PAGE_SIZE + 1}–{Math.min((page + 1) * PAGE_SIZE, totalSessions)} of{' '}
                    {totalSessions} sessions
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={page === 0}
                      onClick={() => setPage((p) => Math.max(0, p - 1))}
                      className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] text-slate-200 disabled:opacity-40 cursor-pointer"
                    >
                      <ChevronLeft className="w-3.5 h-3.5" /> Prev
                    </button>
                    <span className="tabular-nums px-2 text-slate-200 font-medium">
                      Page {page + 1} of {totalPages}
                    </span>
                    <button
                      type="button"
                      disabled={page + 1 >= totalPages}
                      onClick={() => setPage((p) => p + 1)}
                      className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] text-slate-200 disabled:opacity-40 cursor-pointer"
                    >
                      Next <ChevronRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* Collapsible Research Benchmarks Section (Separated from Session Persistence) */}
      <div className="rounded-2xl dg-glass ring-1 ring-white/[0.06] overflow-hidden">
        <button
          type="button"
          onClick={() => setBenchmarksExpanded((v) => !v)}
          aria-expanded={benchmarksExpanded}
          className="w-full px-5 py-4 flex items-center justify-between text-left hover:bg-white/[0.03] dg-focus cursor-pointer"
        >
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-violet-500/12 text-violet-300">
              <Brain className="w-4 h-4" />
            </div>
            <div>
              <span className="text-sm font-semibold text-white block">
                Static Held-Out Model Validation Benchmarks (RT-BENE & YawDD)
              </span>
              <span className="text-xs text-slate-400">
                Offline evaluation metrics kept separate from live SQLite session logs
              </span>
            </div>
          </div>
          <ChevronDown
            className={`w-4 h-4 text-slate-400 transition-transform duration-200 ${
              benchmarksExpanded ? 'rotate-180' : ''
            }`}
          />
        </button>

        <div
          className={`grid transition-[grid-template-rows,opacity] duration-220 ease-out ${
            benchmarksExpanded ? 'grid-rows-[1fr] opacity-100' : 'grid-rows-[0fr] opacity-0'
          }`}
        >
          <div className="overflow-hidden">
            <div className="px-5 pb-5 pt-2 border-t border-white/[0.05] space-y-5">
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 tabular-nums">
                <div className="p-4 rounded-xl bg-[#070b15]/85 ring-1 ring-white/[0.05]">
                  <span className="text-xs text-slate-400 block">DriveEyeNet Recall</span>
                  <div className="text-2xl font-bold text-white mt-1">93.36%</div>
                  <span className="text-[11px] text-emerald-400">Official Fold 3 val (s000, s011, s015, s016)</span>
                </div>
                <div className="p-4 rounded-xl bg-[#070b15]/85 ring-1 ring-white/[0.05]">
                  <span className="text-xs text-slate-400 block">ROC-AUC Score</span>
                  <div className="text-2xl font-bold text-white mt-1">0.9888</div>
                  <span className="text-[11px] text-cyan-400">Discriminative separation (64,082 crops)</span>
                </div>
                <div className="p-4 rounded-xl bg-[#070b15]/85 ring-1 ring-white/[0.05]">
                  <span className="text-xs text-slate-400 block">PR-AUC Precision</span>
                  <div className="text-2xl font-bold text-white mt-1">0.8883</div>
                  <span className="text-[11px] text-violet-300">94.75% specificity (natural Fold 3 balance)</span>
                </div>
                <div className="p-4 rounded-xl bg-[#070b15]/85 ring-1 ring-white/[0.05]">
                  <span className="text-xs text-slate-400 block">CPU Inference Latency</span>
                  <div className="text-2xl font-bold text-white mt-1">2.32 ms</div>
                  <span className="text-[11px] text-slate-400">DriveEyeNet batch=1 (~3.43 ms Shadow Mode)</span>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
                <div className="p-4 rounded-xl bg-[#070b15]/85 ring-1 ring-white/[0.05] space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-white flex items-center gap-2">
                      <BarChart3 className="w-4 h-4 text-teal-400" /> YawDD Video State Breakdown
                    </span>
                    <span className="text-slate-400">1,366 Frames</span>
                  </div>
                  <div className="space-y-2 tabular-nums">
                    <div>
                      <div className="flex justify-between mb-1">
                        <span className="text-emerald-400">Normal Vigilance</span>
                        <span className="text-slate-300">1,180 frames (86.4%)</span>
                      </div>
                      <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden">
                        <div className="bg-emerald-500 h-full" style={{ width: '86.4%' }} />
                      </div>
                    </div>
                    <div>
                      <div className="flex justify-between mb-1">
                        <span className="text-amber-400">Fatigue Warnings</span>
                        <span className="text-slate-300">146 frames (10.7%)</span>
                      </div>
                      <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden">
                        <div className="bg-amber-500 h-full" style={{ width: '10.7%' }} />
                      </div>
                    </div>
                    <div>
                      <div className="flex justify-between mb-1">
                        <span className="text-rose-400">Critical Microsleep</span>
                        <span className="text-slate-300">40 frames (2.9%)</span>
                      </div>
                      <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden">
                        <div className="bg-rose-500 h-full" style={{ width: '2.9%' }} />
                      </div>
                    </div>
                  </div>
                </div>

                <div className="p-4 rounded-xl bg-[#070b15]/85 ring-1 ring-white/[0.05] space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-white flex items-center gap-2">
                      <Shield className="w-4 h-4 text-violet-300" /> Shadow Mode Concordance Audit
                    </span>
                    <span className="text-violet-300">Stage 1</span>
                  </div>
                  <div className="grid grid-cols-2 gap-2.5 tabular-nums">
                    <div className="p-2.5 rounded-lg bg-[#0b1222]">
                      <span className="text-slate-400 block">Both Agree Open</span>
                      <span className="text-base font-bold text-emerald-400">87.8%</span>
                    </div>
                    <div className="p-2.5 rounded-lg bg-[#0b1222]">
                      <span className="text-slate-400 block">Both Agree Closed</span>
                      <span className="text-base font-bold text-cyan-400">0.2%</span>
                    </div>
                    <div className="p-2.5 rounded-lg bg-[#0b1222]">
                      <span className="text-slate-400 block">EAR Closed / CNN Open</span>
                      <span className="text-base font-bold text-amber-400">9.1%</span>
                    </div>
                    <div className="p-2.5 rounded-lg bg-[#0b1222]">
                      <span className="text-slate-400 block">EAR Open / CNN Closed</span>
                      <span className="text-base font-bold text-violet-300">0.4%</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
