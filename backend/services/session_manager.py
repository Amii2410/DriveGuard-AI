"""Session Manager Service for DriveGuard AI.

Maintains registry of monitoring sessions, enforces single-webcam mutual exclusion,
and coordinates background worker lifecycles without blocking the API event loop.
"""

import logging
import threading
from typing import Any, Callable, Dict, List, Optional
import uuid

from backend.services.session_runner import SessionConfig, SessionRunner, SessionStatus

logger = logging.getLogger("driveguard.backend.session_manager")


class SessionConflictError(Exception):
    """Raised when an attempt is made to start a session while another is active."""
    pass


class SessionNotFoundError(Exception):
    """Raised when a requested session ID does not exist."""
    pass


class SessionManager:
    """Thread-safe registry managing SessionRunner instances and active session leases."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, SessionRunner] = {}
        self._active_session_id: Optional[str] = None
        self._pipeline_factory: Optional[Callable[..., Any]] = None
        self._history_service: Optional[Any] = None

    def set_history_service(self, service: Optional[Any]) -> None:
        """Configures an optional HistoryService (used in tests or custom storage)."""
        with self._lock:
            self._history_service = service

    def set_pipeline_factory(self, factory: Optional[Callable[..., Any]]) -> None:
        """Configures an optional pipeline factory (used in automated tests to mock cameras)."""
        with self._lock:
            self._pipeline_factory = factory

    @property
    def active_session_id(self) -> Optional[str]:
        """Returns the ID of the currently active session, or None."""
        with self._lock:
            if self._active_session_id is not None:
                runner = self._sessions.get(self._active_session_id)
                if runner and runner.is_active:
                    return self._active_session_id
                # Stale active reference cleanup
                self._active_session_id = None
            return None

    def get_runner(self, session_id: str) -> Optional[SessionRunner]:
        """Retrieves the SessionRunner instance for a given session ID.

        Args:
            session_id: Target session UUID.

        Returns:
            SessionRunner if found, None otherwise.
        """
        with self._lock:
            return self._sessions.get(session_id)

    def start_session(
        self,
        config: Optional[SessionConfig] = None,
        pipeline_factory: Optional[Callable[..., Any]] = None,
    ) -> Dict[str, Any]:
        """Creates and starts a new monitoring session.

        Args:
            config: Optional SessionConfig instance.
            pipeline_factory: Optional override pipeline factory callable.

        Returns:
            Dictionary snapshot of the newly started session.

        Raises:
            SessionConflictError: If a session is already actively running.
            RuntimeError: If worker thread fails to start.
        """
        with self._lock:
            # 1. Enforce single-webcam mutual exclusion
            if self._active_session_id is not None:
                current_runner = self._sessions.get(self._active_session_id)
                if current_runner and current_runner.is_active:
                    raise SessionConflictError(
                        f"Active session '{self._active_session_id}' is already running. "
                        "Stop the active session before starting a new webcam stream."
                    )
                self._active_session_id = None

            # 2. Instantiate new SessionRunner
            session_id = str(uuid.uuid4())
            cfg = config or SessionConfig()
            runner = SessionRunner(
                config=cfg,
                session_id=session_id,
                history_service=self._history_service,
            )
            self._sessions[session_id] = runner

            # 3. Determine factory (parameter override -> instance factory -> default)
            factory = pipeline_factory or self._pipeline_factory

            # 4. Start background runner
            started = runner.start(pipeline_factory=factory)
            if not started:
                raise RuntimeError(f"Failed to start session runner for session '{session_id}'.")

            self._active_session_id = session_id
            logger.info(f"SessionManager started session '{session_id}' (active={self._active_session_id}).")
            return runner.get_status()

    def stop_session(
        self,
        session_id: Optional[str] = None,
        timeout_sec: float = 3.0,
    ) -> Dict[str, Any]:
        """Stops an active session cleanly and releases all camera resources.

        Args:
            session_id: Target session ID. If None, stops the currently active session.
            timeout_sec: Maximum seconds to await worker thread teardown.

        Returns:
            Dictionary snapshot of the stopped session.

        Raises:
            SessionNotFoundError: If the session ID does not exist or no active session exists.
        """
        target_id: Optional[str] = None
        runner: Optional[SessionRunner] = None

        with self._lock:
            if session_id is not None:
                target_id = session_id
                runner = self._sessions.get(target_id)
            else:
                target_id = self._active_session_id
                if target_id is not None:
                    runner = self._sessions.get(target_id)

            if runner is None or target_id is None:
                raise SessionNotFoundError(
                    f"Session '{session_id}' not found." if session_id else "No active session to stop."
                )

        # Stop worker thread outside the lock
        runner.stop(timeout_sec=timeout_sec)

        with self._lock:
            if self._active_session_id == target_id:
                self._active_session_id = None

        logger.info(f"SessionManager stopped session '{target_id}'.")
        return runner.get_status()

    def get_session_status(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Retrieves status for a specific session ID or the currently active session.

        Args:
            session_id: Optional session ID. If None, returns active session or IDLE snapshot.

        Returns:
            Dictionary status snapshot.

        Raises:
            SessionNotFoundError: If an explicit session ID was provided but not found.
        """
        with self._lock:
            if session_id is not None:
                runner = self._sessions.get(session_id)
                if runner is None:
                    raise SessionNotFoundError(f"Session '{session_id}' not found.")
                return runner.get_status()

            # No session_id specified: return active session or IDLE
            if self._active_session_id is not None:
                runner = self._sessions.get(self._active_session_id)
                if runner and runner.is_active:
                    return runner.get_status()
                self._active_session_id = None

            return {
                "session_id": None,
                "status": SessionStatus.IDLE.value,
                "is_active": False,
                "frames_processed": 0,
                "elapsed_seconds": 0.0,
                "effective_fps": 0.0,
                "latest_risk_level": None,
                "smoothed_ear": None,
                "smoothed_mar": None,
                "perclos": None,
                "error_message": None,
            }

    def list_sessions(self) -> List[Dict[str, Any]]:
        """Returns snapshot list of all known sessions."""
        with self._lock:
            return [runner.get_status() for runner in self._sessions.values()]

    def stop_all(self, timeout_sec: float = 2.0) -> None:
        """Stops all active sessions during application shutdown."""
        with self._lock:
            runners = list(self._sessions.values())
            self._active_session_id = None

        for runner in runners:
            try:
                if runner.is_active:
                    runner.stop(timeout_sec=timeout_sec)
            except Exception as exc:
                logger.error(f"Error stopping session {runner.session_id} during stop_all: {exc}")


# Global default SessionManager singleton instance
default_session_manager = SessionManager()


def get_session_manager() -> SessionManager:
    """Returns the shared SessionManager instance."""
    return default_session_manager

