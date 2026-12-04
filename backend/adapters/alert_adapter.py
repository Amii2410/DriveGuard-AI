"""Web Alert Dispatcher Adapter for DriveGuard AI.

Implements BaseAlertDispatcher to capture risk state updates and safety transitions
from the core TemporalRiskEngine, buffering them for WebSocket broadcasting and
web client consumption without altering core detection logic.
"""

from collections import deque
import logging
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional

from src.classification.temporal_engine import RiskLevel, StateTransition
from src.pipeline.alerts import BaseAlertDispatcher

logger = logging.getLogger("driveguard.backend.alert_adapter")


class WebAlertDispatcher(BaseAlertDispatcher):
    """Thread-safe adapter bridging pipeline alert dispatches to web subscribers.

    Features:
    - Buffers recent alert events in a fixed-size deque for client reconnects.
    - Notifies registered listener callbacks (e.g. WebSocket queues, SSE sinks).
    - Preserves exact RiskLevel and StateTransition semantics from the core engine.
    - Zero side-effects on core pipeline execution: listener exceptions are caught and logged.
    """

    def __init__(self, history_maxlen: int = 100) -> None:
        """Initializes the web alert dispatcher adapter.

        Args:
            history_maxlen: Maximum number of historical alert events to keep in memory.
        """
        self._lock = threading.Lock()
        self._listeners: List[Callable[[Dict[str, Any]], None]] = []
        self._event_history: Deque[Dict[str, Any]] = deque(maxlen=history_maxlen)
        self.dispatched_count: int = 0
        self.latest_state: RiskLevel = RiskLevel.NORMAL
        self.latest_reasons: List[str] = []
        self.latest_timestamp: float = 0.0
        self.latest_frame_idx: int = 0
        self.latest_transition: Optional[Dict[str, Any]] = None

    def register_listener(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Registers a callback invoked upon each alert transition or state dispatch."""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def unregister_listener(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Removes a previously registered callback."""
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def dispatch(
        self,
        frame_idx: int,
        timestamp: float,
        current_state: RiskLevel,
        active_reasons: List[str],
        transition: Optional[StateTransition] = None,
    ) -> None:
        """Captures pipeline dispatch, updates state snapshot, and broadcasts to listeners."""
        # Convert state and transition to JSON-serializable structures
        state_str = current_state.value if hasattr(current_state, "value") else str(current_state)
        transition_dict: Optional[Dict[str, Any]] = None

        if transition is not None:
            prev_str = (
                transition.previous_state.value
                if hasattr(transition.previous_state, "value")
                else str(transition.previous_state)
            )
            curr_str = (
                transition.current_state.value
                if hasattr(transition.current_state, "value")
                else str(transition.current_state)
            )
            transition_dict = {
                "timestamp": transition.timestamp,
                "frame_idx": transition.frame_idx,
                "previous_state": prev_str,
                "current_state": curr_str,
                "reasons": list(transition.reasons),
                "details": dict(transition.details) if transition.details else {},
            }

        event_payload: Dict[str, Any] = {
            "type": "alert_transition" if transition is not None else "state_heartbeat",
            "frame_idx": frame_idx,
            "timestamp": timestamp,
            "current_state": state_str,
            "active_reasons": list(active_reasons),
            "transition": transition_dict,
            "received_at": time.time(),
        }
        if transition_dict is not None:
            event_payload["previous_state"] = transition_dict["previous_state"]
            event_payload["reasons"] = transition_dict["reasons"]
            event_payload["details"] = transition_dict["details"]

        with self._lock:
            self.dispatched_count += 1
            self.latest_state = current_state
            self.latest_reasons = list(active_reasons)
            self.latest_timestamp = timestamp
            self.latest_frame_idx = frame_idx
            if transition_dict is not None:
                self.latest_transition = transition_dict
                self._event_history.append(event_payload)
            listeners_copy = list(self._listeners)

        # Notify listeners outside the lock to prevent re-entrancy deadlocks
        for listener in listeners_copy:
            try:
                listener(event_payload)
            except Exception as exc:
                logger.error(f"Error in web alert subscriber callback: {exc}", exc_info=False)

    def get_event_history(self) -> List[Dict[str, Any]]:
        """Returns a snapshot copy of buffered alert transition events."""
        with self._lock:
            return list(self._event_history)

    def get_current_snapshot(self) -> Dict[str, Any]:
        """Returns the most recent risk state snapshot."""
        with self._lock:
            return {
                "dispatched_count": self.dispatched_count,
                "latest_state": (
                    self.latest_state.value
                    if hasattr(self.latest_state, "value")
                    else str(self.latest_state)
                ),
                "latest_reasons": list(self.latest_reasons),
                "latest_timestamp": self.latest_timestamp,
                "latest_frame_idx": self.latest_frame_idx,
                "latest_transition": self.latest_transition,
            }

    def clear(self) -> None:
        """Resets buffered events and metrics."""
        with self._lock:
            self._event_history.clear()
            self.dispatched_count = 0
            self.latest_state = RiskLevel.NORMAL
            self.latest_reasons = []
            self.latest_transition = None

    def close(self) -> None:
        """Releases listener references upon pipeline shutdown."""
        with self._lock:
            self._listeners.clear()

