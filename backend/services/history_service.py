"""Session History and Analytics Persistence Service for DriveGuard AI (Milestone 13C).

Provides thread-safe, lightweight SQLite persistence for monitoring sessions,
including session metadata, duration, frame counts, risk state transitions,
and non-PII summary metrics. Operates in WAL mode to ensure non-blocking concurrent writes.
"""

from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, Generator, List, Optional, Union

logger = logging.getLogger("driveguard.backend.history_service")

DEFAULT_DB_PATH = Path("data/driveguard.db")


class HistoryService:
    """Manages SQLite persistence for driver vigilance sessions and analytics."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self._lock = threading.Lock()

        # Ensure directory exists
        if self.db_path.parent:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.init_db()

    @contextmanager
    def _get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Provides a thread-safe SQLite connection with WAL mode and row factory."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Initializes SQLite schema and indexes for sessions and transitions."""
        with self._lock, self._get_connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    start_time REAL NOT NULL,
                    end_time REAL,
                    duration_seconds REAL DEFAULT 0.0,
                    frames_processed INTEGER DEFAULT 0,
                    effective_fps REAL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'RUNNING',
                    source TEXT DEFAULT '0',
                    warning_count INTEGER DEFAULT 0,
                    high_risk_count INTEGER DEFAULT 0,
                    avg_ear REAL,
                    avg_mar REAL,
                    max_perclos REAL,
                    avg_perclos REAL,
                    normal_seconds REAL,
                    warning_seconds REAL,
                    high_risk_seconds REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_start_time
                ON sessions(start_time DESC);

                CREATE TABLE IF NOT EXISTS session_transitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    frame_idx INTEGER NOT NULL,
                    timestamp REAL NOT NULL,
                    previous_state TEXT NOT NULL,
                    current_state TEXT NOT NULL,
                    reasons TEXT NOT NULL,
                    details TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_transitions_session_id
                ON session_transitions(session_id);
                """
            )
            # Non-destructive column migration for pre-existing databases
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            migrations = {
                "avg_perclos": "REAL",
                "normal_seconds": "REAL",
                "warning_seconds": "REAL",
                "high_risk_seconds": "REAL",
            }
            for col_name, col_type in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE sessions ADD COLUMN {col_name} {col_type}")
        logger.info(f"Initialized HistoryService database at {self.db_path}")

    def record_session_start(
        self,
        session_id: str,
        source: str = "0",
        start_time: Optional[float] = None,
    ) -> None:
        """Records initial session creation in RUNNING status."""
        st = start_time if start_time is not None else time.time()
        with self._lock, self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (
                    session_id, start_time, status, source,
                    duration_seconds, frames_processed, effective_fps,
                    warning_count, high_risk_count
                ) VALUES (?, ?, 'RUNNING', ?, 0.0, 0, 0.0, 0, 0)
                """,
                (session_id, st, str(source)),
            )
        logger.info(f"Recorded session start in DB: {session_id}")

    def record_transition(
        self,
        session_id: str,
        frame_idx: int,
        timestamp: float,
        previous_state: str,
        current_state: str,
        reasons: List[str],
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Records a risk state transition event for an active session."""
        reasons_json = json.dumps(reasons)
        details_json = json.dumps(details) if details else None

        with self._lock, self._get_connection() as conn:
            # 1. Insert transition event
            conn.execute(
                """
                INSERT INTO session_transitions (
                    session_id, frame_idx, timestamp,
                    previous_state, current_state, reasons, details
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, frame_idx, timestamp, previous_state, current_state, reasons_json, details_json),
            )

            # 2. Increment session counter
            if current_state == "HIGH_RISK":
                conn.execute(
                    "UPDATE sessions SET high_risk_count = high_risk_count + 1 WHERE session_id = ?",
                    (session_id,),
                )
            elif current_state == "WARNING":
                conn.execute(
                    "UPDATE sessions SET warning_count = warning_count + 1 WHERE session_id = ?",
                    (session_id,),
                )

    def record_session_end(
        self,
        session_id: str,
        end_time: Optional[float] = None,
        frames_processed: int = 0,
        effective_fps: float = 0.0,
        status: str = "COMPLETED",
        warning_count: Optional[int] = None,
        high_risk_count: Optional[int] = None,
        avg_ear: Optional[float] = None,
        avg_mar: Optional[float] = None,
        max_perclos: Optional[float] = None,
        avg_perclos: Optional[float] = None,
        normal_seconds: Optional[float] = None,
        warning_seconds: Optional[float] = None,
        high_risk_seconds: Optional[float] = None,
    ) -> None:
        """Updates session record upon graceful termination or error teardown."""
        et = end_time if end_time is not None else time.time()
        with self._lock, self._get_connection() as conn:
            # Retrieve start_time to compute duration
            cur = conn.execute("SELECT start_time FROM sessions WHERE session_id = ?", (session_id,))
            row = cur.fetchone()
            start_time = row["start_time"] if row else et
            duration = max(0.0, et - start_time)

            base_values = [
                et,
                round(duration, 2),
                frames_processed,
                round(effective_fps, 2),
                status,
            ]
            metric_values = [
                round(avg_ear, 4) if avg_ear is not None else None,
                round(avg_mar, 4) if avg_mar is not None else None,
                round(max_perclos, 4) if max_perclos is not None else None,
                round(avg_perclos, 4) if avg_perclos is not None else None,
                round(normal_seconds, 2) if normal_seconds is not None else None,
                round(warning_seconds, 2) if warning_seconds is not None else None,
                round(high_risk_seconds, 2) if high_risk_seconds is not None else None,
            ]

            if warning_count is not None and high_risk_count is not None:
                conn.execute(
                    """
                    UPDATE sessions SET
                        end_time = ?,
                        duration_seconds = ?,
                        frames_processed = ?,
                        effective_fps = ?,
                        status = ?,
                        warning_count = ?,
                        high_risk_count = ?,
                        avg_ear = ?,
                        avg_mar = ?,
                        max_perclos = ?,
                        avg_perclos = ?,
                        normal_seconds = ?,
                        warning_seconds = ?,
                        high_risk_seconds = ?
                    WHERE session_id = ?
                    """,
                    (*base_values, warning_count, high_risk_count, *metric_values, session_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE sessions SET
                        end_time = ?,
                        duration_seconds = ?,
                        frames_processed = ?,
                        effective_fps = ?,
                        status = ?,
                        avg_ear = ?,
                        avg_mar = ?,
                        max_perclos = ?,
                        avg_perclos = ?,
                        normal_seconds = ?,
                        warning_seconds = ?,
                        high_risk_seconds = ?
                    WHERE session_id = ?
                    """,
                    (*base_values, *metric_values, session_id),
                )
        logger.info(f"Recorded session end in DB: {session_id} (status={status}, duration={duration:.2f}s)")

    def reconcile_interrupted_sessions(self) -> int:
        """Safely reconciles any session left in 'RUNNING' status across application restarts."""
        with self._lock, self._get_connection() as conn:
            cur = conn.execute(
                """
                UPDATE sessions
                SET status = 'INTERRUPTED',
                    end_time = COALESCE(end_time, start_time),
                    duration_seconds = CASE
                        WHEN end_time IS NOT NULL THEN MAX(0.0, end_time - start_time)
                        ELSE duration_seconds
                    END
                WHERE status = 'RUNNING'
                """
            )
            count = cur.rowcount
        if count > 0:
            logger.warning(f"Reconciled {count} interrupted monitoring sessions to 'INTERRUPTED'.")
        return count

    @staticmethod
    def _is_webcam_source(source: Optional[str]) -> bool:
        if source is None:
            return False
        s = str(source).strip()
        return len(s) > 0 and s.isdigit()

    @staticmethod
    def _build_filter_clause(
        source_type: Optional[str] = None,
        status: Optional[str] = None,
        start_after: Optional[float] = None,
        end_before: Optional[float] = None,
        search: Optional[str] = None,
        exclude_short_runs: bool = False,
        table_alias: str = "",
    ) -> tuple[str, List[Any]]:
        """Builds a parameterized WHERE clause for session history and analytics queries."""
        prefix = f"{table_alias}." if table_alias else ""
        clauses: List[str] = []
        params: List[Any] = []

        webcam_expr = (
            f"({prefix}source = '0' OR (LENGTH(TRIM({prefix}source)) > 0 "
            f"AND TRIM({prefix}source) NOT GLOB '*[^0-9]*'))"
        )
        if source_type == "webcam":
            clauses.append(webcam_expr)
        elif source_type == "video":
            clauses.append(f"NOT {webcam_expr}")

        if status and status.upper() != "ALL":
            clauses.append(f"{prefix}status = ?")
            params.append(status.upper())

        if start_after is not None:
            clauses.append(f"{prefix}start_time >= ?")
            params.append(float(start_after))

        if end_before is not None:
            clauses.append(f"{prefix}start_time <= ?")
            params.append(float(end_before))

        if search and search.strip():
            like = f"%{search.strip()}%"
            clauses.append(
                f"({prefix}session_id LIKE ? OR {prefix}source LIKE ? OR {prefix}status LIKE ?)"
            )
            params.extend([like, like, like])

        if exclude_short_runs:
            clauses.append(f"NOT ({prefix}duration_seconds < 1.0 AND {prefix}frames_processed <= 30)")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    @classmethod
    def _enrich_session_row(cls, row_dict: Dict[str, Any]) -> Dict[str, Any]:
        duration = float(row_dict.get("duration_seconds") or 0.0)
        frames = int(row_dict.get("frames_processed") or 0)
        row_dict["is_webcam"] = cls._is_webcam_source(row_dict.get("source"))
        row_dict["is_short_probe"] = duration < 1.0 and frames <= 30
        return row_dict

    def list_sessions(
        self,
        limit: int = 50,
        offset: int = 0,
        source_type: Optional[str] = None,
        status: Optional[str] = None,
        start_after: Optional[float] = None,
        end_before: Optional[float] = None,
        search: Optional[str] = None,
        exclude_short_runs: bool = False,
        sort_by: str = "start_time",
        sort_dir: str = "desc",
    ) -> Dict[str, Any]:
        """Returns filtered, sorted, and paginated session history records."""
        limit = max(1, min(limit, 500))
        offset = max(0, offset)

        sort_columns = {
            "start_time": "start_time",
            "duration_seconds": "duration_seconds",
            "frames_processed": "frames_processed",
            "effective_fps": "effective_fps",
            "warning_count": "warning_count",
            "high_risk_count": "high_risk_count",
            "max_perclos": "COALESCE(max_perclos, -1)",
            "avg_ear": "COALESCE(avg_ear, -1)",
            "status": "status",
        }
        order_col = sort_columns.get(sort_by, "start_time")
        order_dir = "ASC" if str(sort_dir).lower() == "asc" else "DESC"

        where_sql, params = self._build_filter_clause(
            source_type=source_type,
            status=status,
            start_after=start_after,
            end_before=end_before,
            search=search,
            exclude_short_runs=exclude_short_runs,
        )

        with self._lock, self._get_connection() as conn:
            count_cur = conn.execute(
                f"SELECT COUNT(*) AS total FROM sessions {where_sql}",
                params,
            )
            total = count_cur.fetchone()["total"]

            cur = conn.execute(
                f"""
                SELECT
                    session_id, start_time, end_time, duration_seconds,
                    frames_processed, effective_fps, status, source,
                    warning_count, high_risk_count, avg_ear, avg_mar,
                    max_perclos, avg_perclos, normal_seconds, warning_seconds,
                    high_risk_seconds, created_at
                FROM sessions
                {where_sql}
                ORDER BY {order_col} {order_dir}
                LIMIT ? OFFSET ?
                """,
                (*params, limit, offset),
            )
            rows = [self._enrich_session_row(dict(r)) for r in cur.fetchall()]

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "sessions": rows,
        }

    def get_session_details(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Returns detailed session record and associated risk transitions list."""
        with self._lock, self._get_connection() as conn:
            cur = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
            session_row = cur.fetchone()
            if not session_row:
                return None

            trans_cur = conn.execute(
                """
                SELECT
                    id, session_id, frame_idx, timestamp,
                    previous_state, current_state, reasons, details, created_at
                FROM session_transitions
                WHERE session_id = ?
                ORDER BY frame_idx ASC
                """,
                (session_id,),
            )
            transitions = []
            for tr in trans_cur.fetchall():
                d = dict(tr)
                try:
                    d["reasons"] = json.loads(d["reasons"])
                except Exception:
                    d["reasons"] = [d["reasons"]]
                try:
                    d["details"] = json.loads(d["details"]) if d["details"] else {}
                except Exception:
                    d["details"] = {}
                transitions.append(d)

            res = self._enrich_session_row(dict(session_row))
            res["transitions"] = transitions
            return res

    def get_analytics_summary(
        self,
        source_type: Optional[str] = None,
        status: Optional[str] = None,
        start_after: Optional[float] = None,
        end_before: Optional[float] = None,
        search: Optional[str] = None,
        exclude_short_runs: bool = False,
    ) -> Dict[str, Any]:
        """Computes genuine summary vigilance aggregates, distributions, and trends."""
        where_sql, params = self._build_filter_clause(
            source_type=source_type,
            status=status,
            start_after=start_after,
            end_before=end_before,
            search=search,
            exclude_short_runs=exclude_short_runs,
        )
        base_where_sql, base_params = self._build_filter_clause(
            source_type=source_type,
            status=status,
            start_after=start_after,
            end_before=end_before,
            search=search,
            exclude_short_runs=False,
        )

        with self._lock, self._get_connection() as conn:
            integrity_row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS unfiltered_total,
                    COALESCE(SUM(CASE WHEN duration_seconds < 1.0 AND frames_processed <= 30 THEN 1 ELSE 0 END), 0) AS short_probe_count
                FROM sessions
                {base_where_sql}
                """,
                base_params,
            ).fetchone()

            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_sessions,
                    COALESCE(SUM(duration_seconds), 0.0) AS total_duration_seconds,
                    COALESCE(SUM(frames_processed), 0) AS total_frames_processed,
                    COALESCE(SUM(warning_count), 0) AS total_warnings,
                    COALESCE(SUM(high_risk_count), 0) AS total_high_risks,
                    COALESCE(SUM(CASE WHEN warning_count = 0 AND high_risk_count = 0 THEN 1 ELSE 0 END), 0) AS alert_free_sessions,
                    AVG(avg_ear) AS overall_avg_ear,
                    AVG(avg_mar) AS overall_avg_mar,
                    AVG(avg_perclos) AS overall_avg_perclos,
                    MAX(max_perclos) AS highest_perclos,
                    COALESCE(SUM(CASE WHEN normal_seconds IS NOT NULL THEN 1 ELSE 0 END), 0) AS state_duration_sessions,
                    SUM(normal_seconds) AS total_normal_seconds,
                    SUM(warning_seconds) AS total_warning_seconds,
                    SUM(high_risk_seconds) AS total_high_risk_seconds
                FROM sessions
                {where_sql}
                """,
                params,
            ).fetchone()

            total_sessions = int(row["total_sessions"] or 0)
            total_duration = round(float(row["total_duration_seconds"] or 0.0), 1)
            total_frames = int(row["total_frames_processed"] or 0)
            total_warnings = int(row["total_warnings"] or 0)
            total_high_risks = int(row["total_high_risks"] or 0)
            alert_free_sessions = int(row["alert_free_sessions"] or 0)
            overall_avg_ear = round(float(row["overall_avg_ear"]), 3) if row["overall_avg_ear"] is not None else None
            overall_avg_mar = round(float(row["overall_avg_mar"]), 3) if row["overall_avg_mar"] is not None else None
            overall_avg_perclos = (
                round(float(row["overall_avg_perclos"]), 4)
                if row["overall_avg_perclos"] is not None
                else None
            )
            highest_perclos = round(float(row["highest_perclos"]), 4) if row["highest_perclos"] is not None else None

            state_dur_sessions = int(row["state_duration_sessions"] or 0)
            state_duration_summary = {
                "sessions_with_data": state_dur_sessions,
                "legacy_sessions_without_data": max(0, total_sessions - state_dur_sessions),
                "normal_seconds": round(float(row["total_normal_seconds"]), 2) if state_dur_sessions > 0 and row["total_normal_seconds"] is not None else None,
                "warning_seconds": round(float(row["total_warning_seconds"]), 2) if state_dur_sessions > 0 and row["total_warning_seconds"] is not None else None,
                "high_risk_seconds": round(float(row["total_high_risk_seconds"]), 2) if state_dur_sessions > 0 and row["total_high_risk_seconds"] is not None else None,
            }

            # Source breakdown (webcam vs recorded video) & status breakdown
            all_rows = conn.execute(
                f"""
                SELECT
                    session_id, start_time, duration_seconds, frames_processed,
                    effective_fps, status, source, warning_count, high_risk_count,
                    avg_ear, avg_mar, avg_perclos, max_perclos
                FROM sessions
                {where_sql}
                ORDER BY start_time ASC
                """,
                params,
            ).fetchall()

            webcam_sessions = 0
            video_sessions = 0
            webcam_duration_sec = 0.0
            video_duration_sec = 0.0
            status_counts: Dict[str, int] = {}
            daily_buckets: Dict[str, Dict[str, Any]] = {}
            session_series: List[Dict[str, Any]] = []

            for r in all_rows:
                rd = self._enrich_session_row(dict(r))
                dur = float(rd["duration_seconds"] or 0.0)
                if rd["is_webcam"]:
                    webcam_sessions += 1
                    webcam_duration_sec += dur
                else:
                    video_sessions += 1
                    video_duration_sec += dur

                st_key = str(rd["status"])
                status_counts[st_key] = status_counts.get(st_key, 0) + 1

                day_key = time.strftime("%Y-%m-%d", time.localtime(float(rd["start_time"])))
                if day_key not in daily_buckets:
                    daily_buckets[day_key] = {
                        "date": day_key,
                        "sessions": 0,
                        "duration_seconds": 0.0,
                        "frames_processed": 0,
                        "warning_count": 0,
                        "high_risk_count": 0,
                    }
                b = daily_buckets[day_key]
                b["sessions"] += 1
                b["duration_seconds"] = round(b["duration_seconds"] + dur, 1)
                b["frames_processed"] += int(rd["frames_processed"] or 0)
                b["warning_count"] += int(rd["warning_count"] or 0)
                b["high_risk_count"] += int(rd["high_risk_count"] or 0)

                session_series.append({
                    "session_id": rd["session_id"],
                    "start_time": rd["start_time"],
                    "duration_seconds": rd["duration_seconds"],
                    "frames_processed": rd["frames_processed"],
                    "effective_fps": rd["effective_fps"],
                    "warning_count": rd["warning_count"],
                    "high_risk_count": rd["high_risk_count"],
                    "avg_ear": rd["avg_ear"],
                    "avg_mar": rd["avg_mar"],
                    "avg_perclos": rd["avg_perclos"],
                    "max_perclos": rd["max_perclos"],
                    "is_webcam": rd["is_webcam"],
                    "source": rd["source"],
                    "status": rd["status"],
                })

            # Trigger reason counts from actual session_transitions for matching sessions
            trans_where, trans_params = self._build_filter_clause(
                source_type=source_type,
                status=status,
                start_after=start_after,
                end_before=end_before,
                search=search,
                exclude_short_runs=exclude_short_runs,
                table_alias="s",
            )
            trans_rows = conn.execute(
                f"""
                SELECT t.current_state, t.reasons
                FROM session_transitions t
                INNER JOIN sessions s ON s.session_id = t.session_id
                {trans_where}
                """,
                trans_params,
            ).fetchall()

            reason_counts: Dict[str, int] = {}
            recovery_transitions = 0
            for tr in trans_rows:
                try:
                    reasons_list = json.loads(tr["reasons"])
                except Exception:
                    reasons_list = [tr["reasons"]] if tr["reasons"] else []
                if not isinstance(reasons_list, list):
                    reasons_list = [str(reasons_list)]
                if len(reasons_list) == 0:
                    if str(tr["current_state"]) == "NORMAL":
                        recovery_transitions += 1
                    continue
                for r_name in reasons_list:
                    norm = str(r_name).strip().lower()
                    if norm:
                        reason_counts[norm] = reason_counts.get(norm, 0) + 1

            reason_breakdown = [
                {"reason": k, "count": v}
                for k, v in sorted(reason_counts.items(), key=lambda kv: kv[1], reverse=True)
            ]

            recent_sessions = list(reversed(session_series[-7:]))

        return {
            "total_sessions": total_sessions,
            "unfiltered_total_sessions": int(integrity_row["unfiltered_total"] or 0),
            "short_probe_sessions": int(integrity_row["short_probe_count"] or 0),
            "substantive_sessions": max(
                0,
                int(integrity_row["unfiltered_total"] or 0) - int(integrity_row["short_probe_count"] or 0),
            ),
            "total_duration_seconds": total_duration,
            "total_duration_hours": round(total_duration / 3600.0, 2),
            "total_frames_processed": total_frames,
            "total_warnings": total_warnings,
            "total_high_risks": total_high_risks,
            "alert_free_sessions": alert_free_sessions,
            "overall_avg_ear": overall_avg_ear,
            "overall_avg_mar": overall_avg_mar,
            "overall_avg_perclos": overall_avg_perclos,
            "highest_perclos": highest_perclos,
            "source_breakdown": {
                "webcam_sessions": webcam_sessions,
                "video_sessions": video_sessions,
                "webcam_duration_sec": round(webcam_duration_sec, 1),
                "video_duration_sec": round(video_duration_sec, 1),
            },
            "status_breakdown": status_counts,
            "state_duration_summary": state_duration_summary,
            "reason_breakdown": reason_breakdown,
            "recovery_transitions": recovery_transitions,
            "daily_activity": list(daily_buckets.values())[-30:],
            "session_trends": session_series[-40:],
            "recent_sessions": recent_sessions,
        }


# Singleton service provider
_default_history_service: Optional[HistoryService] = None
_service_lock = threading.Lock()


def get_history_service() -> HistoryService:
    """Dependency injection helper returning the singleton HistoryService."""
    global _default_history_service
    with _service_lock:
        if _default_history_service is None:
            _default_history_service = HistoryService()
        return _default_history_service


def set_default_history_service(service: Optional[HistoryService]) -> None:
    """Allows test harnesses to inject custom or in-memory HistoryService instances."""
    global _default_history_service
    with _service_lock:
        _default_history_service = service
