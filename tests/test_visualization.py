"""Unit test suite for Live Monitoring Dashboard and Visualization Overlay.

Verifies:
- State-to-colour and theme token mapping (BLUE=NORMAL, AMBER=WARNING, RED=HIGH_RISK)
- Accessible text labels and icons ([OK], [!], [CRITICAL])
- Live webcam vs recorded-video playback mode labels
- Facial landmarks and telemetry HUD panel rendering
- Missing/lost face center warning banner display
- Safe handling of empty/corrupted frames
- DashboardViewer HighGUI window lifecycle, keypress termination ('q'/ESC), and 'X' close button detection
- Headless environment cv2.error containment
- CameraStreamPipeline display integration and clean resource teardown
"""

from pathlib import Path
import sys
from typing import List, Optional
import unittest
from unittest.mock import MagicMock, call, patch

import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.classification.temporal_engine import (
    PERCLOSResult,
    RiskLevel,
    StateTransition,
    TemporalFrameResult,
    TriggerReason,
)
from src.detection.face_mesh import FaceLandmarkResult
from src.detection.metrics import HeadPoseResult
from src.pipeline.camera_stream import CameraStreamPipeline, PipelineFrameResult
from src.pipeline.visualization import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_RED,
    EDGE_GLOW_PROFILES,
    DashboardOverlay,
    DashboardViewer,
    EdgeGlowConfig,
    RiskDisplayTheme,
    THEMES,
    draw_screen_edge_glow,
    draw_translucent_panel,
    get_theme_for_risk,
)


def create_dummy_pipeline_result(
    frame_idx: int = 0,
    timestamp: float = 0.0,
    face_detected: bool = True,
    risk_level: RiskLevel = RiskLevel.NORMAL,
    active_reasons: Optional[List[TriggerReason]] = None,
    is_webcam: bool = True,
    is_calibrating: bool = False,
    face_lost_duration_sec: float = 0.0,
) -> PipelineFrameResult:
    """Helper creating structured PipelineFrameResult for testing."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    if face_detected:
        # 468 landmark points with nominal coordinates
        pts = np.full((468, 3), 200.0, dtype=np.float32)
        # Distribute eye & mouth coordinates within frame bounds
        pts[33] = [200.0, 150.0, 0.0]
        pts[263] = [300.0, 150.0, 0.0]
        pts[1] = [250.0, 180.0, 0.0]
        hp = HeadPoseResult(pitch=-2.5, yaw=3.1, roll=0.4, rvec=np.zeros((3, 1)), tvec=np.zeros((3, 1)), success=True)
        mesh_res = FaceLandmarkResult(
            face_detected=True,
            landmarks=pts,
            ear_left=0.32,
            ear_right=0.30,
            ear_mean=0.31,
            mar=0.18,
            head_pose=hp,
        )
    else:
        mesh_res = FaceLandmarkResult(
            face_detected=False,
            landmarks=None,
            ear_left=None,
            ear_right=None,
            ear_mean=None,
            mar=None,
            head_pose=None,
        )

    risk_res = TemporalFrameResult(
        timestamp=timestamp,
        frame_idx=frame_idx,
        risk_level=risk_level,
        active_reasons=active_reasons or [],
        perclos=PERCLOSResult(
            perclos=0.08,
            window_duration_sec=10.0,
            total_samples=300,
            valid_samples=300,
            closed_samples=24,
            closure_criterion="ear < 0.25",
            is_valid=True,
        ),
        eye_closed_duration_sec=0.0,
        is_blinking=False,
        blink_count=5,
        yawn_duration_sec=0.0,
        is_yawning=False,
        head_deviation_duration_sec=0.0,
        is_head_deviated=False,
        face_lost_duration_sec=face_lost_duration_sec,
    )

    return PipelineFrameResult(
        frame_idx=frame_idx,
        timestamp=timestamp,
        frame=frame,
        face_mesh_result=mesh_res,
        risk_result=risk_res,
        is_calibrating=is_calibrating,
        is_webcam=is_webcam,
    )


class TestStateToColourAndThemeMapping(unittest.TestCase):
    """Verifies discrete state-to-colour mapping and accessibility features."""

    def test_normal_state_mapping(self):
        """NORMAL risk state must map to BLUE, '[OK]' icon, and 'NORMAL' label."""
        theme = get_theme_for_risk(RiskLevel.NORMAL)
        self.assertEqual(theme.risk_level, RiskLevel.NORMAL)
        self.assertEqual(theme.color_bgr, COLOR_BLUE)
        self.assertEqual(theme.color_bgr, (255, 128, 0))  # Azure/Blue BGR
        self.assertEqual(theme.icon_text, "[OK]")
        self.assertEqual(theme.badge_text, "NORMAL")
        self.assertIn("Alert", theme.status_desc)

    def test_warning_state_mapping(self):
        """WARNING risk state must map to AMBER, '[!]' icon, and 'WARNING' label."""
        theme = get_theme_for_risk(RiskLevel.WARNING)
        self.assertEqual(theme.risk_level, RiskLevel.WARNING)
        self.assertEqual(theme.color_bgr, COLOR_AMBER)
        self.assertEqual(theme.color_bgr, (0, 165, 255))  # Hazard Amber BGR
        self.assertEqual(theme.icon_text, "[!]")
        self.assertEqual(theme.badge_text, "WARNING")

    def test_high_risk_state_mapping(self):
        """HIGH_RISK risk state must map to RED, '[CRITICAL]' icon, and 'HIGH RISK' label."""
        theme = get_theme_for_risk(RiskLevel.HIGH_RISK)
        self.assertEqual(theme.risk_level, RiskLevel.HIGH_RISK)
        self.assertEqual(theme.color_bgr, COLOR_RED)
        self.assertEqual(theme.color_bgr, (0, 0, 255))  # Red BGR
        self.assertEqual(theme.icon_text, "[CRITICAL]")
        self.assertEqual(theme.badge_text, "HIGH RISK")

    def test_theme_fallback_on_unknown(self):
        """Unknown or invalid risk level returns NORMAL theme as safe default."""
        theme = get_theme_for_risk("INVALID_LEVEL")  # type: ignore
        self.assertEqual(theme.risk_level, RiskLevel.NORMAL)
        self.assertEqual(theme.color_bgr, COLOR_BLUE)


class TestDashboardOverlayRendering(unittest.TestCase):
    """Verifies overlay frame rendering, landmark contours, badges, and missing-face banner."""

    def setUp(self):
        self.overlay = DashboardOverlay()

    def test_render_with_detected_face(self):
        """Rendering with detected face must produce valid annotated frame with non-zero pixels."""
        res = create_dummy_pipeline_result(face_detected=True, risk_level=RiskLevel.NORMAL)
        rendered = self.overlay.render(res.frame, res)

        self.assertIsInstance(rendered, np.ndarray)
        self.assertEqual(rendered.shape, (480, 640, 3))
        self.assertEqual(rendered.dtype, np.uint8)
        # Should have modified pixels (HUD panels, text, landmarks)
        self.assertGreater(np.count_nonzero(rendered), 1000)

    def test_render_missing_face_displays_warning_banner(self):
        """Rendering when face is lost must render missing-face warning banner in center."""
        res = create_dummy_pipeline_result(
            face_detected=False,
            risk_level=RiskLevel.WARNING,
            active_reasons=[TriggerReason.FACE_LOST_WARNING],
            face_lost_duration_sec=3.2,
        )
        rendered = self.overlay.render(res.frame, res)

        self.assertIsInstance(rendered, np.ndarray)
        self.assertEqual(rendered.shape, (480, 640, 3))

        # Center banner coordinates: x ~ (640-360)/2 = 140 to 500, y ~ (480-60)/2 = 210 to 270
        center_crop = rendered[220:260, 200:400]
        self.assertGreater(np.count_nonzero(center_crop), 100)

    @patch("cv2.putText")
    def test_render_mode_labels(self, mock_put_text):
        """Overlay must draw '[LIVE WEBCAM]' in webcam mode and '[VIDEO PLAYBACK]' in video mode."""
        res_webcam = create_dummy_pipeline_result(is_webcam=True)
        self.overlay.render(res_webcam.frame, res_webcam)

        drawn_texts = [call_args[0][1] for call_args in mock_put_text.call_args_list]
        self.assertIn("[LIVE WEBCAM]", drawn_texts)

        mock_put_text.reset_mock()

        res_video = create_dummy_pipeline_result(is_webcam=False)
        self.overlay.render(res_video.frame, res_video)

        drawn_texts_video = [call_args[0][1] for call_args in mock_put_text.call_args_list]
        self.assertIn("[VIDEO PLAYBACK]", drawn_texts_video)

    @patch("cv2.putText")
    def test_render_active_trigger_reasons(self, mock_put_text):
        """Active risk trigger reasons must be drawn beneath the primary risk badge."""
        res = create_dummy_pipeline_result(
            risk_level=RiskLevel.HIGH_RISK,
            active_reasons=[TriggerReason.SUSTAINED_EYE_CLOSURE, TriggerReason.PROLONGED_HEAD_DEVIATION],
        )
        self.overlay.render(res.frame, res)

        drawn_texts = [call_args[0][1] for call_args in mock_put_text.call_args_list]
        # Verify trigger reason text rendered
        has_causes = any("sustained_eye_closure" in txt for txt in drawn_texts)
        self.assertTrue(has_causes, f"Active causes not found in drawn texts: {drawn_texts}")

    @patch("cv2.putText")
    def test_render_simulated_device_status(self, mock_put_text):
        """Simulated hardware device status must be drawn in telemetry panel and clearly labeled SIMULATED."""
        res = create_dummy_pipeline_result(risk_level=RiskLevel.WARNING)
        # Attach simulated device status to pipeline frame result
        res_with_device = PipelineFrameResult(
            frame_idx=res.frame_idx,
            timestamp=res.timestamp,
            frame=res.frame,
            face_mesh_result=res.face_mesh_result,
            risk_result=res.risk_result,
            is_calibrating=res.is_calibrating,
            is_webcam=res.is_webcam,
            simulated_device_status="[SIMULATED ESP32: BUZZER WARN (800Hz)]",
        )
        self.overlay.render(res_with_device.frame, res_with_device)

        drawn_texts = [call_args[0][1] for call_args in mock_put_text.call_args_list]
        self.assertIn("[SIMULATED ESP32: BUZZER WARN (800Hz)]", drawn_texts)

    def test_render_empty_or_none_frame_safety(self):
        """Passing None or zero-sized frame must safely return fallback frame without crashing."""
        res = create_dummy_pipeline_result()
        fallback = self.overlay.render(np.empty((0, 0, 3), dtype=np.uint8), res)
        self.assertEqual(fallback.shape, (480, 640, 3))

        fallback_none = self.overlay.render(None, res)  # type: ignore
        self.assertEqual(fallback_none.shape, (480, 640, 3))

    def test_draw_translucent_panel_clipping(self):
        """Translucent panel with out-of-bounds coordinates must clip safely without error."""
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        # Coordinates extending past borders
        draw_translucent_panel(img, (-50, -50), (150, 150))
        self.assertGreater(np.count_nonzero(img), 0)

        # Inverted coordinates should return safely
        draw_translucent_panel(img, (80, 80), (20, 20))


class TestDashboardViewerAndCleanup(unittest.TestCase):
    """Verifies HighGUI window lifecycle, keypress polling, window close, and cleanup."""

    @patch("cv2.destroyWindow")
    @patch("cv2.getWindowProperty", return_value=1)
    @patch("cv2.waitKey", return_value=-1)
    @patch("cv2.imshow")
    @patch("cv2.resizeWindow")
    @patch("cv2.namedWindow")
    def test_viewer_lifecycle_and_cleanup(
        self,
        mock_named,
        mock_resize,
        mock_imshow,
        mock_wait,
        mock_prop,
        mock_destroy,
    ):
        """Viewer opens window on first show, displays frame, and destroys window on close."""
        viewer = DashboardViewer(window_name="TestWindow", width=800, height=600)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # First show opens window
        continue_stream = viewer.show(frame)
        self.assertTrue(continue_stream)
        mock_named.assert_called_once_with("TestWindow", cv2.WINDOW_NORMAL)
        mock_resize.assert_called_once_with("TestWindow", 800, 600)
        mock_imshow.assert_called_once_with("TestWindow", frame)

        # Close destroys window
        viewer.close()
        mock_destroy.assert_called_once_with("TestWindow")

        # Second close is idempotent
        viewer.close()
        mock_destroy.assert_called_once()  # Still 1 call

    @patch("cv2.destroyWindow")
    @patch("cv2.getWindowProperty", return_value=1)
    @patch("cv2.waitKey", return_value=ord("q"))
    @patch("cv2.imshow")
    @patch("cv2.resizeWindow")
    @patch("cv2.namedWindow")
    def test_viewer_stops_on_q_key(self, *mocks):
        """Pressing 'q' must cause viewer.show() to return False."""
        viewer = DashboardViewer(window_name="TestWindow")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertFalse(viewer.show(frame))

    @patch("cv2.destroyWindow")
    @patch("cv2.getWindowProperty", return_value=1)
    @patch("cv2.waitKey", return_value=27)  # ESC
    @patch("cv2.imshow")
    @patch("cv2.resizeWindow")
    @patch("cv2.namedWindow")
    def test_viewer_stops_on_esc_key(self, *mocks):
        """Pressing ESC must cause viewer.show() to return False."""
        viewer = DashboardViewer(window_name="TestWindow")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertFalse(viewer.show(frame))

    @patch("cv2.destroyWindow")
    @patch("cv2.getWindowProperty", return_value=0)  # Window 'X' clicked
    @patch("cv2.waitKey", return_value=-1)
    @patch("cv2.imshow")
    @patch("cv2.resizeWindow")
    @patch("cv2.namedWindow")
    def test_viewer_stops_on_window_x_click(self, *mocks):
        """Closing window via 'X' button (WND_PROP_VISIBLE < 1) must cause viewer.show() to return False."""
        viewer = DashboardViewer(window_name="TestWindow")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertFalse(viewer.show(frame))

    @patch("cv2.destroyWindow")
    @patch("cv2.namedWindow", side_effect=cv2.error("Headless display not available"))
    def test_viewer_headless_cv2_error_containment(self, mock_named, mock_destroy):
        """In headless environments where namedWindow raises cv2.error, viewer handles error gracefully."""
        viewer = DashboardViewer(window_name="HeadlessWindow")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # open() catches error without raising
        viewer.open()
        self.assertFalse(viewer._gui_available)

        # show() returns True and does not crash
        result = viewer.show(frame)
        self.assertTrue(result)

        # close() does not crash
        viewer.close()

    @patch("cv2.destroyWindow")
    def test_viewer_context_manager(self, mock_destroy):
        """DashboardViewer used as context manager closes on exit."""
        with patch("cv2.namedWindow"), patch("cv2.resizeWindow"):
            with DashboardViewer(window_name="CtxWindow") as viewer:
                self.assertTrue(viewer._window_created)
        mock_destroy.assert_called_once_with("CtxWindow")


class TestPipelineDisplayIntegration(unittest.TestCase):
    """Verifies CameraStreamPipeline integration with DashboardOverlay and DashboardViewer."""

    @patch("cv2.VideoCapture")
    def test_pipeline_with_display_enabled(self, mock_vc_cls):
        """When enable_display=True, pipeline renders overlay and passes to viewer."""
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        from tests.test_camera_stream import MockVideoCapture

        mock_cap = MockVideoCapture([dummy_frame.copy() for _ in range(3)], fps=30.0)
        mock_vc_cls.return_value = mock_cap

        mock_overlay = MagicMock(spec=DashboardOverlay)
        mock_overlay.render.return_value = dummy_frame.copy()

        mock_viewer = MagicMock(spec=DashboardViewer)
        mock_viewer.show.return_value = True

        pipeline = CameraStreamPipeline(
            source=0,
            enable_display=True,
            overlay=mock_overlay,
            viewer=mock_viewer,
            enable_calibration=False,
        )

        results = list(pipeline.stream_frames())
        self.assertEqual(len(results), 3)
        self.assertEqual(mock_overlay.render.call_count, 3)
        self.assertEqual(mock_viewer.show.call_count, 3)

        for res in results:
            self.assertIsNotNone(res.annotated_frame)

        # Check teardown
        mock_viewer.close.assert_called_once()

    @patch("cv2.VideoCapture")
    def test_pipeline_terminates_early_when_viewer_requests_quit(self, mock_vc_cls):
        """Pipeline breaks early from stream_frames when viewer.show() returns False."""
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        from tests.test_camera_stream import MockVideoCapture

        mock_cap = MockVideoCapture([dummy_frame.copy() for _ in range(10)], fps=30.0)
        mock_vc_cls.return_value = mock_cap

        mock_overlay = MagicMock(spec=DashboardOverlay)
        mock_overlay.render.return_value = dummy_frame.copy()

        mock_viewer = MagicMock(spec=DashboardViewer)
        # Returns True on frame 0, False on frame 1 (user pressed 'q')
        mock_viewer.show.side_effect = [True, False]

        pipeline = CameraStreamPipeline(
            source=0,
            enable_display=True,
            overlay=mock_overlay,
            viewer=mock_viewer,
            enable_calibration=False,
        )

        results = list(pipeline.stream_frames())
        # Should stop after frame 1
        self.assertEqual(len(results), 2)
        self.assertEqual(mock_viewer.show.call_count, 2)
        mock_viewer.close.assert_called_once()


class TestScreenEdgeGlow(unittest.TestCase):
    """Verifies risk-responsive perimeter glow, color mapping, blending, and non-obscuration."""

    def test_edge_glow_normal_state_soft_blue(self):
        """NORMAL state renders a subtle blue perimeter glow while leaving the center intact."""
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        draw_screen_edge_glow(canvas, RiskLevel.NORMAL)

        # Outer perimeter border line and edge strip must be tinted blue
        # OpenCV BGR: Blue is channel 0
        self.assertGreater(canvas[0, 0, 0], 200)
        self.assertGreater(canvas[2, 2, 0], 30)

        # Center of the frame must be completely untouched (0% opacity)
        np.testing.assert_array_equal(canvas[240, 320], [0, 0, 0])
        # Entire center driver region [100:380, 100:540] is 100% clean
        self.assertEqual(np.count_nonzero(canvas[100:380, 100:540]), 0)

    def test_edge_glow_warning_state_soft_amber(self):
        """WARNING state renders an amber perimeter glow while leaving the center intact."""
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        draw_screen_edge_glow(canvas, RiskLevel.WARNING)

        # COLOR_AMBER = (0, 165, 255) in BGR: channels 1 (G) and 2 (R) are positive
        self.assertGreater(canvas[0, 0, 1], 100)
        self.assertGreater(canvas[0, 0, 2], 200)

        # Center remains completely clean
        np.testing.assert_array_equal(canvas[240, 320], [0, 0, 0])
        self.assertEqual(np.count_nonzero(canvas[100:380, 100:540]), 0)

    def test_edge_glow_high_risk_state_prominent_red(self):
        """HIGH_RISK state renders a prominent red perimeter glow while leaving the center intact."""
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        draw_screen_edge_glow(canvas, RiskLevel.HIGH_RISK)

        # COLOR_RED = (0, 0, 255) in BGR: channel 2 (R) is vibrant
        self.assertGreater(canvas[0, 0, 2], 200)
        self.assertGreater(canvas[5, 5, 2], 50)

        # Center remains completely clean
        np.testing.assert_array_equal(canvas[240, 320], [0, 0, 0])
        self.assertEqual(np.count_nonzero(canvas[100:380, 100:540]), 0)

    def test_edge_glow_preserves_frame_and_uint8_dtype(self):
        """Edge glow preserves image dimensions, uint8 dtype, and numerical bounds [0, 255]."""
        # Create non-zero background image (simulating video frame)
        frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        original_center = frame[240, 320].copy()

        draw_screen_edge_glow(frame, RiskLevel.HIGH_RISK)

        self.assertEqual(frame.dtype, np.uint8)
        self.assertEqual(frame.shape, (480, 640, 3))
        # Center video is unchanged
        np.testing.assert_array_equal(frame[240, 320], original_center)
        # All pixel values remain valid uint8 without wrap-around artifacts
        self.assertTrue(np.all(frame >= 0) and np.all(frame <= 255))

    def test_edge_glow_with_missing_face_behavior(self):
        """Edge glow and missing-face banner render simultaneously without visual conflict."""
        overlay = DashboardOverlay(enable_edge_glow=True)
        res = create_dummy_pipeline_result(
            face_detected=False,
            risk_level=RiskLevel.HIGH_RISK,
            active_reasons=[TriggerReason.FACE_LOST_HIGH_RISK],
            face_lost_duration_sec=3.5,
        )
        rendered = overlay.render(res.frame, res)

        # Edge glow present on perimeter (right edge outside header/telemetry panels)
        self.assertGreater(rendered[240, 639, 2], 200)
        # Missing face banner present in center crop
        center_crop = rendered[220:260, 200:400]
        self.assertGreater(np.count_nonzero(center_crop), 100)

    def test_overlay_enable_edge_glow_toggle(self):
        """When enable_edge_glow=False, DashboardOverlay renders without perimeter glow."""
        overlay_no_glow = DashboardOverlay(enable_edge_glow=False)
        res = create_dummy_pipeline_result(risk_level=RiskLevel.HIGH_RISK)

        rendered = overlay_no_glow.render(res.frame, res)

        # Bottom-right edge pixel (far from top header or bottom telemetry) remains un-glowed
        # (res.frame starts as pure zeros)
        # Pixel at (478, 638) is at the bottom right corner outside telemetry panel and badges
        np.testing.assert_array_equal(rendered[478, 638], [0, 0, 0])

    def test_edge_glow_empty_and_degraded_frame_safety(self):
        """Edge glow handles None, 0x0, and degraded frames safely without throwing exceptions."""
        draw_screen_edge_glow(None, RiskLevel.NORMAL)  # type: ignore
        draw_screen_edge_glow(np.empty((0, 0, 3), dtype=np.uint8), RiskLevel.WARNING)
        # Small 10x10 frame (thickness clamps safely)
        small_frame = np.zeros((10, 10, 3), dtype=np.uint8)
        draw_screen_edge_glow(small_frame, RiskLevel.HIGH_RISK)
        self.assertEqual(small_frame.shape, (10, 10, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
