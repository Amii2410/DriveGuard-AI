"""Lightweight Live Monitoring Dashboard and Visualization Overlay for DriveGuard AI.

Provides:
- Telemetry HUD with EAR, MAR, Head-Pose, PERCLOS, and Blink metrics
- Distinct, accessible risk state styling:
  * BLUE for NORMAL with '[OK]' icon
  * AMBER for WARNING with '[!]' icon
  * RED for HIGH_RISK with '[CRITICAL]' icon
- Clear visual indicators distinguishing Live Webcam vs. Recorded Video playback
- Facial landmark contours for eyes, mouth, and head pose orientation
- Center warning overlays for missing/lost faces and calibration progress
- Headless-compatible pure renderer and HighGUI interactive window viewer
"""

from dataclasses import dataclass
import logging
from typing import Any, List, Optional, Tuple, TYPE_CHECKING, Union

import cv2
import numpy as np

from src.classification.temporal_engine import RiskLevel, TemporalFrameResult
from src.detection.face_mesh import (
    LEFT_EYE_LANDMARKS_6,
    MOUTH_INNER_LANDMARKS_8,
    RIGHT_EYE_LANDMARKS_6,
    FaceLandmarkResult,
)

if TYPE_CHECKING:
    from src.pipeline.camera_stream import PipelineFrameResult

logger = logging.getLogger("driveguard.visualization")

# ==============================================================================
# BGR Color Tokens (OpenCV uses BGR channel ordering)
# ==============================================================================
COLOR_BLUE: Tuple[int, int, int] = (255, 128, 0)        # NORMAL (Blue / Azure)
COLOR_AMBER: Tuple[int, int, int] = (0, 165, 255)       # WARNING (Amber / Hazard Orange)
COLOR_RED: Tuple[int, int, int] = (0, 0, 255)           # HIGH_RISK (Vibrant Red)
COLOR_WHITE: Tuple[int, int, int] = (255, 255, 255)
COLOR_OFFWHITE: Tuple[int, int, int] = (210, 215, 220)
COLOR_DARK_GRAY: Tuple[int, int, int] = (45, 50, 55)
COLOR_PANEL_BG: Tuple[int, int, int] = (18, 20, 24)
COLOR_GREEN_CYAN: Tuple[int, int, int] = (255, 220, 0)  # Landmark accents


@dataclass(frozen=True)
class RiskDisplayTheme:
    """Visual theme tokens mapped to discrete driver risk states."""
    risk_level: RiskLevel
    color_bgr: Tuple[int, int, int]
    badge_text: str
    icon_text: str
    status_desc: str


THEMES: dict[RiskLevel, RiskDisplayTheme] = {
    RiskLevel.NORMAL: RiskDisplayTheme(
        risk_level=RiskLevel.NORMAL,
        color_bgr=COLOR_BLUE,
        badge_text="NORMAL",
        icon_text="[OK]",
        status_desc="Alert & Attentive",
    ),
    RiskLevel.WARNING: RiskDisplayTheme(
        risk_level=RiskLevel.WARNING,
        color_bgr=COLOR_AMBER,
        badge_text="WARNING",
        icon_text="[!]",
        status_desc="Fatigue / Gaze Deviation",
    ),
    RiskLevel.HIGH_RISK: RiskDisplayTheme(
        risk_level=RiskLevel.HIGH_RISK,
        color_bgr=COLOR_RED,
        badge_text="HIGH RISK",
        icon_text="[CRITICAL]",
        status_desc="Immediate Safety Hazard",
    ),
}


def get_theme_for_risk(risk_level: RiskLevel) -> RiskDisplayTheme:
    """Returns the visual styling theme for a specified risk level."""
    return THEMES.get(risk_level, THEMES[RiskLevel.NORMAL])


def draw_translucent_panel(
    image: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    bg_color: Tuple[int, int, int] = COLOR_PANEL_BG,
    alpha: float = 0.70,
    border_color: Optional[Tuple[int, int, int]] = None,
    border_thickness: int = 1,
) -> None:
    """Draws a semi-transparent rectangular HUD panel on the frame."""
    x1, y1 = max(0, pt1[0]), max(0, pt1[1])
    x2, y2 = min(image.shape[1], pt2[0]), min(image.shape[0], pt2[1])
    if x2 <= x1 or y2 <= y1:
        return

    sub_img = image[y1:y2, x1:x2]
    rect = np.full(sub_img.shape, bg_color, dtype=np.uint8)
    cv2.addWeighted(rect, alpha, sub_img, 1.0 - alpha, 0, sub_img)

    if border_color is not None and border_thickness > 0:
        cv2.rectangle(image, (x1, y1), (x2, y2), border_color, border_thickness, cv2.LINE_AA)


@dataclass(frozen=True)
class EdgeGlowConfig:
    """Styling parameters for subtle risk-responsive screen perimeter glow."""
    color_bgr: Tuple[int, int, int]
    thickness_px: int
    peak_alpha: float
    border_line_px: int


EDGE_GLOW_PROFILES: dict[RiskLevel, EdgeGlowConfig] = {
    RiskLevel.NORMAL: EdgeGlowConfig(
        color_bgr=COLOR_BLUE,
        thickness_px=14,
        peak_alpha=0.18,
        border_line_px=1,
    ),
    RiskLevel.WARNING: EdgeGlowConfig(
        color_bgr=COLOR_AMBER,
        thickness_px=22,
        peak_alpha=0.35,
        border_line_px=2,
    ),
    RiskLevel.HIGH_RISK: EdgeGlowConfig(
        color_bgr=COLOR_RED,
        thickness_px=32,
        peak_alpha=0.60,
        border_line_px=3,
    ),
}


def draw_screen_edge_glow(
    image: np.ndarray,
    risk_level: RiskLevel,
    glow_config: Optional[EdgeGlowConfig] = None,
) -> None:
    """Renders a subtle, non-intrusive risk-responsive edge glow along the frame perimeter.

    Preserves 100% visibility in the center where the driver's face and roadway reside,
    avoiding opaque full-screen tints while providing an unmistakable peripheral cue.

    Args:
        image: BGR uint8 NumPy array modified in-place.
        risk_level: Current RiskLevel determining glow hue, thickness, and intensity.
        glow_config: Optional explicit configuration overriding risk-level defaults.
    """
    if image is None or image.size == 0 or len(image.shape) < 2:
        return

    h, w = image.shape[:2]
    cfg = glow_config or EDGE_GLOW_PROFILES.get(risk_level, EDGE_GLOW_PROFILES[RiskLevel.NORMAL])

    thickness = min(cfg.thickness_px, min(h, w) // 4)
    if thickness <= 0:
        return

    color_arr = np.array(cfg.color_bgr, dtype=np.float32)

    # 1. Vertical ramp for top and bottom borders (shape: (thickness, 1, 1))
    ramp_v = np.linspace(cfg.peak_alpha, 0.0, thickness, dtype=np.float32)[:, None, None]

    # Top border strip (0 to thickness)
    top_slice = image[0:thickness, :].astype(np.float32)
    image[0:thickness, :] = np.clip(
        top_slice * (1.0 - ramp_v) + color_arr * ramp_v,
        0,
        255,
    ).astype(np.uint8)

    # Bottom border strip (h - thickness to h)
    bot_slice = image[h - thickness:h, :].astype(np.float32)
    ramp_v_inv = ramp_v[::-1]
    image[h - thickness:h, :] = np.clip(
        bot_slice * (1.0 - ramp_v_inv) + color_arr * ramp_v_inv,
        0,
        255,
    ).astype(np.uint8)

    # 2. Horizontal ramp for left and right borders (shape: (1, thickness, 1))
    ramp_h = np.linspace(cfg.peak_alpha, 0.0, thickness, dtype=np.float32)[None, :, None]

    # Left border strip (0 to thickness)
    left_slice = image[:, 0:thickness].astype(np.float32)
    image[:, 0:thickness] = np.clip(
        left_slice * (1.0 - ramp_h) + color_arr * ramp_h,
        0,
        255,
    ).astype(np.uint8)

    # Right border strip (w - thickness to w)
    right_slice = image[:, w - thickness:w].astype(np.float32)
    ramp_h_inv = ramp_h[:, ::-1]
    image[:, w - thickness:w] = np.clip(
        right_slice * (1.0 - ramp_h_inv) + color_arr * ramp_h_inv,
        0,
        255,
    ).astype(np.uint8)

    # 3. Outer perimeter crisp accent line
    if cfg.border_line_px > 0:
        cv2.rectangle(
            image,
            (0, 0),
            (w - 1, h - 1),
            cfg.color_bgr,
            cfg.border_line_px,
            cv2.LINE_AA,
        )


class DashboardOverlay:
    """Renders professional driver monitoring HUD and telemetry overlays on video frames."""

    def __init__(
        self,
        font_scale: float = 0.50,
        enable_edge_glow: bool = True,
        landmarks_only: bool = False,
    ) -> None:
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = font_scale
        self.enable_edge_glow = enable_edge_glow
        self.landmarks_only = landmarks_only

    def render(
        self,
        frame: np.ndarray,
        result: Union["PipelineFrameResult", Any],
    ) -> np.ndarray:
        """Renders the complete telemetry HUD and landmark overlay onto a copy of the frame.

        Args:
            frame: Input video frame (BGR format uint8).
            result: Comprehensive pipeline result for the current frame.

        Returns:
            np.ndarray: Rendered image containing all HUD telemetry and annotations.
        """
        if frame is None or frame.size == 0:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "NO VIDEO FEED AVAILABLE", (160, 240), self.font, 0.8, COLOR_RED, 2)
            return blank

        canvas = frame.copy()
        h, w = canvas.shape[:2]

        mesh_res: FaceLandmarkResult = result.face_mesh_result
        risk_res: TemporalFrameResult = result.risk_result
        theme = get_theme_for_risk(risk_res.risk_level)

        # ----------------------------------------------------------------------
        # 0. Risk-Responsive Screen Perimeter Glow
        # ----------------------------------------------------------------------
        if self.enable_edge_glow:
            draw_screen_edge_glow(canvas, risk_res.risk_level)

        if self.landmarks_only:
            if mesh_res.face_detected and mesh_res.landmarks is not None:
                pts = mesh_res.landmarks
                for eye_indices in (LEFT_EYE_LANDMARKS_6, RIGHT_EYE_LANDMARKS_6):
                    eye_pts = pts[list(eye_indices), :2].astype(np.int32)
                    for pt in eye_pts:
                        cv2.circle(canvas, tuple(pt), 2, COLOR_GREEN_CYAN, -1, cv2.LINE_AA)
                    cv2.polylines(canvas, [eye_pts], isClosed=True, color=COLOR_GREEN_CYAN, thickness=1, lineType=cv2.LINE_AA)

                mouth_pts = pts[list(MOUTH_INNER_LANDMARKS_8), :2].astype(np.int32)
                for pt in mouth_pts:
                    cv2.circle(canvas, tuple(pt), 2, COLOR_AMBER, -1, cv2.LINE_AA)
                cv2.polylines(canvas, [mouth_pts], isClosed=True, color=COLOR_AMBER, thickness=1, lineType=cv2.LINE_AA)

                nose_pt = pts[1, :2].astype(np.int32)
                cv2.circle(canvas, tuple(nose_pt), 3, (0, 255, 255), -1, cv2.LINE_AA)
            return canvas

        # ----------------------------------------------------------------------
        # 1. Top Header Bar (App Title, Mode Badge, and Session Time)
        # ----------------------------------------------------------------------
        header_h = 36
        draw_translucent_panel(canvas, (0, 0), (w, header_h), bg_color=(12, 14, 18), alpha=0.85)

        # Title
        cv2.putText(canvas, "DRIVEGUARD AI", (12, 24), self.font, 0.65, COLOR_WHITE, 2, cv2.LINE_AA)

        # Mode Badge
        if result.is_webcam:
            mode_text = "[LIVE WEBCAM]"
            mode_color = (0, 230, 115)  # Green for live
        else:
            mode_text = "[VIDEO PLAYBACK]"
            mode_color = (255, 190, 70)  # Light cyan/blue for recorded video

        cv2.putText(canvas, mode_text, (200, 24), self.font, 0.55, mode_color, 2, cv2.LINE_AA)

        # Session Time
        time_str = f"T+ {result.timestamp:6.2f}s | Frame {result.frame_idx:04d}"
        cv2.putText(canvas, time_str, (w - 260, 24), self.font, 0.50, COLOR_OFFWHITE, 1, cv2.LINE_AA)

        # ----------------------------------------------------------------------
        # 2. Primary Risk Status Badge (Top Right)
        # ----------------------------------------------------------------------
        badge_w, badge_h = 240, 48
        badge_x1, badge_y1 = w - badge_w - 12, header_h + 8
        badge_x2, badge_y2 = badge_x1 + badge_w, badge_y1 + badge_h

        # Risk Box Background
        draw_translucent_panel(
            canvas,
            (badge_x1, badge_y1),
            (badge_x2, badge_y2),
            bg_color=theme.color_bgr,
            alpha=0.85,
            border_color=COLOR_WHITE,
            border_thickness=2,
        )

        # Risk Text (Icon + Label)
        risk_text = f"{theme.icon_text} {theme.badge_text}"
        cv2.putText(canvas, risk_text, (badge_x1 + 14, badge_y1 + 28), self.font, 0.70, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, theme.status_desc, (badge_x1 + 14, badge_y1 + 42), self.font, 0.40, (10, 10, 10), 1, cv2.LINE_AA)

        # Active Reasons Under Badge
        reasons_list = [r.value for r in risk_res.active_reasons]
        if reasons_list:
            reasons_str = " | ".join(reasons_list[:2])
            draw_translucent_panel(canvas, (badge_x1, badge_y2 + 4), (badge_x2, badge_y2 + 24), bg_color=(10, 10, 10), alpha=0.8)
            cv2.putText(canvas, f"Causes: {reasons_str}", (badge_x1 + 6, badge_y2 + 18), self.font, 0.38, theme.color_bgr, 1, cv2.LINE_AA)

        # ----------------------------------------------------------------------
        # 3. Telemetry HUD Panel (Bottom Left)
        # ----------------------------------------------------------------------
        dev_status = getattr(result, "simulated_device_status", None)
        shadow_res = getattr(result, "shadow_eye_result", None)

        panel_w = 340 if shadow_res else 320
        panel_h = 140
        if dev_status:
            panel_h += 24
        if shadow_res:
            panel_h += 24

        px1, py1 = 12, h - panel_h - 12
        px2, py2 = px1 + panel_w, py1 + panel_h

        draw_translucent_panel(
            canvas,
            (px1, py1),
            (px2, py2),
            bg_color=COLOR_PANEL_BG,
            alpha=0.75,
            border_color=theme.color_bgr,
            border_thickness=1,
        )

        # Telemetry Metrics Rows (dynamically positioned)
        y_cur = py1 + 22

        # Row 1: EAR
        ear_val = mesh_res.ear_mean
        ear_str = f"{ear_val:.3f}" if ear_val is not None else "--"
        ear_state = "CLOSED" if (ear_val is not None and ear_val < 0.25) else "OPEN"
        ear_col = COLOR_RED if ear_state == "CLOSED" else COLOR_WHITE
        cv2.putText(canvas, f"EAR: {ear_str} ({ear_state})", (px1 + 10, y_cur), self.font, 0.48, ear_col, 1, cv2.LINE_AA)
        y_cur += 24

        # Row 1b (Shadow-Mode CNN): Displayed alongside EAR
        if shadow_res is not None:
            if shadow_res.face_detected and shadow_res.cnn_smooth_mean is not None:
                cnn_pct = shadow_res.cnn_smooth_mean * 100.0
                cnn_state = "CLOSED" if shadow_res.cnn_smooth_mean >= 0.50 else "OPEN"
                agree_str = shadow_res.agreement_mean.value.replace("_", " ")
                if "AGREE" in agree_str:
                    agree_col = (0, 230, 115)  # Green for agreement
                elif "DISAGREE" in agree_str:
                    agree_col = COLOR_AMBER     # Amber for disagreement
                else:
                    agree_col = COLOR_OFFWHITE

                conf_pct = (shadow_res.confidence_mean or 0.0) * 100.0
                cv2.putText(
                    canvas,
                    f"CNN: {cnn_pct:4.1f}% ({cnn_state}) [{agree_str[:12]}]",
                    (px1 + 10, y_cur),
                    self.font,
                    0.44,
                    agree_col,
                    1,
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(canvas, "CNN: N/A (Shadow Mode)", (px1 + 10, y_cur), self.font, 0.44, COLOR_OFFWHITE, 1, cv2.LINE_AA)
            y_cur += 24

        # Row 2: MAR
        mar_val = mesh_res.mar
        mar_str = f"{mar_val:.3f}" if mar_val is not None else "--"
        mar_state = "YAWNING" if (mar_val is not None and mar_val >= 0.60) else "RESTING"
        mar_col = COLOR_AMBER if mar_state == "YAWNING" else COLOR_WHITE
        cv2.putText(canvas, f"MAR: {mar_str} ({mar_state})", (px1 + 10, y_cur), self.font, 0.48, mar_col, 1, cv2.LINE_AA)
        y_cur += 24

        # Row 3: Head Pose
        hp = mesh_res.head_pose
        if hp and hp.success:
            hp_str = f"Pose: Y:{hp.yaw:+5.1f}° P:{hp.pitch:+5.1f}° R:{hp.roll:+5.1f}°"
        else:
            hp_str = "Pose: N/A"
        cv2.putText(canvas, hp_str, (px1 + 10, y_cur), self.font, 0.45, COLOR_OFFWHITE, 1, cv2.LINE_AA)
        y_cur += 24

        # Row 4: PERCLOS
        perclos_val = risk_res.perclos.perclos if (risk_res.perclos is not None) else None
        p_str = f"{perclos_val * 100.0:4.1f}%" if perclos_val is not None else "Warming up"
        p_col = COLOR_RED if (perclos_val and perclos_val >= 0.30) else (COLOR_AMBER if (perclos_val and perclos_val >= 0.15) else COLOR_WHITE)
        cv2.putText(canvas, f"PERCLOS: {p_str}", (px1 + 10, y_cur), self.font, 0.48, p_col, 1, cv2.LINE_AA)
        y_cur += 24

        # Row 5: Blinks & Calibration
        calib_tag = " [CALIBRATING...]" if result.is_calibrating else " [CALIBRATED]"
        calib_col = COLOR_AMBER if result.is_calibrating else COLOR_WHITE
        cv2.putText(canvas, f"Blinks: {risk_res.blink_count:02d} {calib_tag}", (px1 + 10, y_cur), self.font, 0.45, calib_col, 1, cv2.LINE_AA)
        y_cur += 24

        # Row 6: Simulated Hardware Device Status
        if dev_status:
            if "URGENT" in dev_status:
                dev_col = COLOR_RED
            elif "WARN" in dev_status:
                dev_col = COLOR_AMBER
            else:
                dev_col = COLOR_OFFWHITE
            cv2.putText(canvas, str(dev_status), (px1 + 10, y_cur), self.font, 0.40, dev_col, 1, cv2.LINE_AA)

        # ----------------------------------------------------------------------
        # 4. Facial Landmark Overlays on Detected Face
        # ----------------------------------------------------------------------
        if mesh_res.face_detected and mesh_res.landmarks is not None:
            pts = mesh_res.landmarks

            # Draw Eyes Contours
            for eye_indices in (LEFT_EYE_LANDMARKS_6, RIGHT_EYE_LANDMARKS_6):
                eye_pts = pts[list(eye_indices), :2].astype(np.int32)
                for pt in eye_pts:
                    cv2.circle(canvas, tuple(pt), 2, COLOR_GREEN_CYAN, -1, cv2.LINE_AA)
                cv2.polylines(canvas, [eye_pts], isClosed=True, color=COLOR_GREEN_CYAN, thickness=1, lineType=cv2.LINE_AA)

            # Draw Mouth Contour
            mouth_pts = pts[list(MOUTH_INNER_LANDMARKS_8), :2].astype(np.int32)
            for pt in mouth_pts:
                cv2.circle(canvas, tuple(pt), 2, COLOR_AMBER, -1, cv2.LINE_AA)
            cv2.polylines(canvas, [mouth_pts], isClosed=True, color=COLOR_AMBER, thickness=1, lineType=cv2.LINE_AA)

            # Draw Nose Anchor
            nose_pt = pts[1, :2].astype(np.int32)
            cv2.circle(canvas, tuple(nose_pt), 3, (0, 255, 255), -1, cv2.LINE_AA)

        else:
            # ------------------------------------------------------------------
            # 5. Missing / Lost Face Center Banner
            # ------------------------------------------------------------------
            banner_w, banner_h = 360, 60
            bx1, by1 = (w - banner_w) // 2, (h - banner_h) // 2
            bx2, by2 = bx1 + banner_w, by1 + banner_h

            draw_translucent_panel(
                canvas,
                (bx1, by1),
                (bx2, by2),
                bg_color=(10, 10, 60),
                alpha=0.85,
                border_color=COLOR_RED,
                border_thickness=2,
            )

            cv2.putText(canvas, "[!] NO FACE DETECTED", (bx1 + 35, by1 + 26), self.font, 0.70, COLOR_RED, 2, cv2.LINE_AA)
            dur_str = f"Lost for {risk_res.face_lost_duration_sec:.1f}s"
            cv2.putText(canvas, dur_str, (bx1 + 105, by1 + 48), self.font, 0.48, COLOR_WHITE, 1, cv2.LINE_AA)

        return canvas


class DashboardViewer:
    """Manages highgui GUI window display and user interaction."""

    def __init__(
        self,
        window_name: str = "DriveGuard AI — Live Monitoring Dashboard",
        width: int = 960,
        height: int = 720,
    ) -> None:
        self.window_name = window_name
        self.width = width
        self.height = height
        self._window_created = False
        self._gui_available = True

    def open(self) -> None:
        """Initializes OpenCV HighGUI window."""
        if not self._gui_available or self._window_created:
            return

        try:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, self.width, self.height)
            self._window_created = True
        except cv2.error as exc:
            logger.warning(f"HighGUI window creation failed (headless/unsupported display): {exc}")
            self._gui_available = False

    def show(self, frame: np.ndarray) -> bool:
        """Displays annotated frame in window and polls keyboard events.

        Returns:
            bool: True if monitoring should continue, False if user pressed 'q' or closed window.
        """
        if not self._gui_available:
            return True

        if not self._window_created:
            self.open()

        try:
            cv2.imshow(self.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):  # 'q' or ESC
                logger.info("Window close requested via keypress.")
                return False

            # Check if user clicked window close button ('X')
            if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                logger.info("Window close requested via GUI close button.")
                return False

            return True
        except cv2.error as exc:
            logger.warning(f"cv2.imshow encountered error (disabling GUI viewer): {exc}")
            self._gui_available = False
            return True

    def close(self) -> None:
        """Destroys HighGUI window."""
        if self._window_created:
            try:
                cv2.destroyWindow(self.window_name)
            except Exception:
                pass
            self._window_created = False

    def __enter__(self) -> "DashboardViewer":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
