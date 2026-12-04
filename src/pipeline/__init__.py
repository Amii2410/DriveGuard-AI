"""Streaming inference, alert dispatch, and live visualization pipeline for DriveGuard AI."""

from src.pipeline.alerts import (
    AudioChimeDispatcher,
    BaseAlertDispatcher,
    CompositeAlertDispatcher,
    ConsoleAlertDispatcher,
    SimulatedESP32AlertDispatcher,
)
from src.pipeline.calibration import CalibrationResult, HeadPoseCalibrator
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
    draw_screen_edge_glow,
    get_theme_for_risk,
)

__all__ = [
    "BaseAlertDispatcher",
    "ConsoleAlertDispatcher",
    "AudioChimeDispatcher",
    "SimulatedESP32AlertDispatcher",
    "CompositeAlertDispatcher",
    "HeadPoseCalibrator",
    "CalibrationResult",
    "CameraStreamPipeline",
    "PipelineFrameResult",
    "DashboardOverlay",
    "DashboardViewer",
    "RiskDisplayTheme",
    "get_theme_for_risk",
    "EdgeGlowConfig",
    "EDGE_GLOW_PROFILES",
    "draw_screen_edge_glow",
    "COLOR_BLUE",
    "COLOR_AMBER",
    "COLOR_RED",
]
