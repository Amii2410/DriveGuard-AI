"""Live Video Streaming Service for DriveGuard AI.

Provides high-efficiency, multi-client MJPEG encoding and streaming from the
active SessionRunner without duplicate camera processing or unbounded memory accumulation.
"""

import logging
from typing import Generator, Optional

import cv2
import numpy as np

from backend.services.session_runner import SessionRunner

logger = logging.getLogger("driveguard.backend.streaming_service")


class StreamingService:
    """Manages JPEG compression and MJPEG multipart stream formatting for web frontends."""

    @staticmethod
    def encode_jpeg(frame: np.ndarray, quality: int = 70) -> Optional[bytes]:
        """Encodes a BGR numpy image array into JPEG compressed bytes.

        Args:
            frame: (H, W, 3) BGR image array.
            quality: JPEG compression quality integer (10 to 100).

        Returns:
            Compressed JPEG bytes, or None if encoding fails.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return None

        clamped_quality = max(10, min(100, int(quality)))
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), clamped_quality]

        success, buffer = cv2.imencode(".jpg", frame, encode_params)
        if not success:
            logger.warning("Failed to encode frame to JPEG format.")
            return None

        return buffer.tobytes()

    @staticmethod
    def format_mjpeg_chunk(jpeg_bytes: bytes) -> bytes:
        """Wraps raw JPEG bytes into a standard multipart/x-mixed-replace frame.

        Args:
            jpeg_bytes: Binary JPEG payload.

        Returns:
            HTTP multipart chunk with boundary headers.
        """
        return (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            b"Content-Length: " + str(len(jpeg_bytes)).encode("ascii") + b"\r\n\r\n"
            + jpeg_bytes
            + b"\r\n"
        )

    def generate_mjpeg_stream(
        self,
        session_runner: SessionRunner,
        quality: int = 70,
        idle_timeout_sec: float = 10.0,
        show_overlay: bool = True,
    ) -> Generator[bytes, None, None]:
        """Yields MJPEG stream chunks sequentially as frames are processed by the worker.

        Architecture & Safety:
        - Reuses pipeline-rendered annotated frames directly without duplicate rendering.
        - Drops intermediate frames automatically if the client network connection is slow.
        - Terminates cleanly upon session termination, error, or client socket closure.
        - Zero unbounded memory growth: never accumulates frames in an unbounded queue.

        Args:
            session_runner: Active SessionRunner managing the inference pipeline.
            quality: JPEG quality (10-100).
            idle_timeout_sec: Maximum seconds to await new frames before terminating.

        Yields:
            Binary MJPEG multipart chunks.
        """
        last_frame_idx: Optional[int] = None
        consecutive_timeouts: int = 0
        poll_interval: float = 0.1
        max_timeouts = max(1, int(idle_timeout_sec / poll_interval))

        logger.info(f"Client connected to MJPEG live stream for session {session_runner.session_id}.")

        try:
            while session_runner.is_active:
                frame_res = session_runner.get_latest_frame(
                    last_frame_idx=last_frame_idx,
                    timeout_sec=poll_interval,
                )

                if frame_res is None:
                    if not session_runner.is_active:
                        break
                    consecutive_timeouts += 1
                    if consecutive_timeouts >= max_timeouts:
                        logger.info(f"MJPEG stream timed out after {idle_timeout_sec}s of inactivity.")
                        break
                    continue

                consecutive_timeouts = 0
                last_frame_idx = frame_res.frame_idx

                # Priority: reuse pipeline-rendered annotated overlay when requested, fallback to raw frame
                frame_to_encode = (
                    frame_res.annotated_frame
                    if show_overlay and frame_res.annotated_frame is not None
                    else frame_res.frame
                )

                jpeg_bytes = self.encode_jpeg(frame_to_encode, quality=quality)
                if jpeg_bytes is not None:
                    yield self.format_mjpeg_chunk(jpeg_bytes)

        except GeneratorExit:
            logger.info(f"Client disconnected from MJPEG stream for session {session_runner.session_id}.")
        except Exception as exc:
            logger.error(f"Error in MJPEG streaming generator: {exc}", exc_info=True)
        finally:
            logger.info(f"Terminated MJPEG stream generator for session {session_runner.session_id}.")


# Global default StreamingService singleton instance
default_streaming_service = StreamingService()


def get_streaming_service() -> StreamingService:
    """Returns the shared StreamingService instance."""
    return default_streaming_service
