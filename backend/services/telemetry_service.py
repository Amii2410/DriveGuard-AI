"""Real-Time Telemetry and WebSocket Broadcasting Service for DriveGuard AI (Milestone 12E).

Provides latest-value frame telemetry delivery and immediate risk state transition
broadcasting to WebSocket clients without blocking background camera processing.
"""

import asyncio
import collections
import logging
import threading
import time
from typing import Any, Deque, Dict, List, Optional

from fastapi import WebSocket, WebSocketDisconnect, status

from backend.services.session_runner import SessionRunner
from src.classification.temporal_engine import StateTransition
from src.pipeline.camera_stream import PipelineFrameResult

logger = logging.getLogger("driveguard.backend.telemetry_service")


class TelemetryService:
    """Manages packaging and broadcasting of real-time vigilance telemetry and risk alerts."""

    @staticmethod
    def format_telemetry(
        session_id: str,
        runner: SessionRunner,
        frame_res: PipelineFrameResult,
    ) -> Dict[str, Any]:
        """Packages a PipelineFrameResult into a JSON-compliant real-time telemetry payload."""
        # Authoritative risk level and active alert reasons
        risk_res = frame_res.risk_result
        risk_level_str = (
            risk_res.risk_level.value
            if hasattr(risk_res.risk_level, "value")
            else str(risk_res.risk_level)
        )
        active_reasons = [
            r.value if hasattr(r, "value") else str(r)
            for r in risk_res.active_reasons
        ]

        # Facial landmarks and geometry (EAR, MAR, Head Pose)
        mesh_res = frame_res.face_mesh_result
        face_detected = mesh_res.face_detected if mesh_res is not None else False

        ear_dict: Optional[Dict[str, Optional[float]]] = None
        mar_val: Optional[float] = None
        head_pose_dict: Optional[Dict[str, float]] = None

        if mesh_res is not None and face_detected:
            ear_dict = {
                "left": round(float(mesh_res.ear_left), 4) if mesh_res.ear_left is not None else None,
                "right": round(float(mesh_res.ear_right), 4) if mesh_res.ear_right is not None else None,
                "mean": round(float(mesh_res.ear_mean), 4) if mesh_res.ear_mean is not None else None,
            }
            mar_val = round(float(mesh_res.mar), 4) if mesh_res.mar is not None else None

            if mesh_res.head_pose is not None:
                hp = mesh_res.head_pose
                head_pose_dict = {
                    "pitch": round(float(hp.pitch), 2),
                    "yaw": round(float(hp.yaw), 2),
                    "roll": round(float(hp.roll), 2),
                }

        # PERCLOS
        perclos_dict: Optional[Dict[str, Any]] = None
        if risk_res.perclos is not None:
            p = risk_res.perclos
            perclos_dict = {
                "value": round(float(p.perclos), 4) if p.perclos is not None else None,
                "is_valid": p.is_valid,
                "window_duration_sec": round(float(p.window_duration_sec), 2),
            }

        # CNN Shadow Mode Telemetry
        shadow_dict: Optional[Dict[str, Any]] = None
        if frame_res.shadow_eye_result is not None:
            s = frame_res.shadow_eye_result
            agreement_str = (
                s.agreement_mean.value
                if hasattr(s.agreement_mean, "value")
                else str(s.agreement_mean)
            )
            shadow_dict = {
                "prediction": round(float(s.cnn_raw_mean), 4) if s.cnn_raw_mean is not None else None,
                "raw_left": round(float(s.cnn_raw_left), 4) if s.cnn_raw_left is not None else None,
                "raw_right": round(float(s.cnn_raw_right), 4) if s.cnn_raw_right is not None else None,
                "smooth_mean": round(float(s.cnn_smooth_mean), 4) if s.cnn_smooth_mean is not None else None,
                "confidence": round(float(s.confidence_mean), 4) if s.confidence_mean is not None else None,
                "agreement": agreement_str,
                "is_disagreement": s.is_disagreement,
                "latency_ms": round(float(s.cnn_latency_ms), 2),
            }

        # Effective pipeline FPS from runner status
        runner_status = runner.get_status()
        fps = runner_status.get("effective_fps", 0.0)

        return {
            "type": "telemetry",
            "session_id": session_id,
            "frame_idx": frame_res.frame_idx,
            "timestamp": round(float(frame_res.timestamp), 3),
            "fps": fps,
            "is_calibrating": frame_res.is_calibrating,
            "face_detected": face_detected,
            "risk_level": risk_level_str,
            "active_reasons": active_reasons,
            "ear": ear_dict,
            "mar": mar_val,
            "head_pose": head_pose_dict,
            "perclos": perclos_dict,
            "cnn_shadow": shadow_dict,
        }

    @staticmethod
    def format_transition(
        session_id: str,
        transition: StateTransition,
    ) -> Dict[str, Any]:
        """Packages a StateTransition into an immediate alert transition event payload."""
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

        return {
            "type": "alert_transition",
            "session_id": session_id,
            "frame_idx": transition.frame_idx,
            "timestamp": round(float(transition.timestamp), 3),
            "previous_state": prev_str,
            "current_state": curr_str,
            "reasons": list(transition.reasons),
            "details": dict(transition.details) if transition.details else {},
            "received_at": time.time(),
        }

    async def broadcast_session_telemetry(
        self,
        websocket: WebSocket,
        runner: SessionRunner,
        session_id: str,
        max_messages: Optional[int] = None,
        poll_interval: float = 0.033,
    ) -> None:
        """Streams real-time telemetry and immediate transition alerts over a WebSocket.

        Architecture & Non-Blocking Guarantees:
        - Bounded queue (maxsize=20) for priority alert transitions.
        - Latest-value delivery for frame telemetry (never accumulates stale frames in memory).
        - Decoupled execution: pipeline worker thread is never blocked by slow clients.
        - Clean termination when the session runner stops or the client disconnects.
        """
        transition_queue: Deque[Dict[str, Any]] = collections.deque(maxlen=20)
        queue_lock = threading.Lock()

        def alert_listener(payload: Dict[str, Any]) -> None:
            if payload.get("type") == "alert_transition":
                with queue_lock:
                    transition_queue.append(payload)

        runner.alert_dispatcher.register_listener(alert_listener)

        last_frame_idx: Optional[int] = None
        last_transition_frame_idx: Optional[int] = None
        messages_sent: int = 0

        logger.info(f"Client connected to WebSocket telemetry stream for session {session_id}.")

        try:
            while runner.is_active:
                # 1. Flush priority alert transitions immediately
                pending_transitions: List[Dict[str, Any]] = []
                with queue_lock:
                    while transition_queue:
                        pending_transitions.append(transition_queue.popleft())

                for trans_event in pending_transitions:
                    t_frame_idx = trans_event.get("frame_idx")
                    if t_frame_idx is not None and t_frame_idx == last_transition_frame_idx:
                        continue
                    last_transition_frame_idx = t_frame_idx
                    trans_event["session_id"] = session_id
                    await websocket.send_json(trans_event)
                    messages_sent += 1
                    if max_messages is not None and messages_sent >= max_messages:
                        return

                # 2. Latest-value frame telemetry delivery
                frame_res = runner.get_latest_frame(
                    last_frame_idx=last_frame_idx,
                    timeout_sec=poll_interval,
                )

                if frame_res is not None and frame_res.frame_idx != last_frame_idx:
                    last_frame_idx = frame_res.frame_idx

                    # Check for direct transition on frame (e.g. mocked pipelines)
                    if (
                        frame_res.risk_result.state_transition is not None
                        and frame_res.frame_idx != last_transition_frame_idx
                    ):
                        last_transition_frame_idx = frame_res.frame_idx
                        direct_trans = self.format_transition(
                            session_id,
                            frame_res.risk_result.state_transition,
                        )
                        await websocket.send_json(direct_trans)
                        messages_sent += 1
                        if max_messages is not None and messages_sent >= max_messages:
                            return

                    # Send latest telemetry
                    payload = self.format_telemetry(session_id, runner, frame_res)
                    await websocket.send_json(payload)
                    messages_sent += 1
                    if max_messages is not None and messages_sent >= max_messages:
                        return
                else:
                    # Yield to event loop to allow WebSocket control frames and prevent event loop starvation
                    try:
                        asyncio.get_running_loop()
                        await asyncio.sleep(0.01)
                    except RuntimeError:
                        pass

                if not runner.is_active:
                    break

            # 3. Clean session termination notice if session ended while client was connected
            if not runner.is_active:
                await websocket.send_json({
                    "type": "session_terminated",
                    "session_id": session_id,
                    "status": runner.status.value,
                })
                await websocket.close(
                    code=status.WS_1000_NORMAL_CLOSURE,
                    reason="Session terminated cleanly.",
                )

        except (WebSocketDisconnect, RuntimeError):
            logger.info(f"WebSocket client disconnected from session {session_id}.")
        except Exception as exc:
            logger.error(f"Error in WebSocket telemetry stream for session {session_id}: {exc}", exc_info=True)
        finally:
            runner.alert_dispatcher.unregister_listener(alert_listener)
            logger.info(f"Terminated WebSocket telemetry stream handler for session {session_id}.")


# Global default TelemetryService singleton instance
default_telemetry_service = TelemetryService()


def get_telemetry_service() -> TelemetryService:
    """Returns the shared TelemetryService instance."""
    return default_telemetry_service
