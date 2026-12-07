"""Tests for telemetry, core, gui, and other low-coverage modules."""

import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ═══════════════════════════════════════════════════════════════════════════
# Telemetry modules
# ═══════════════════════════════════════════════════════════════════════════
class TestBehaviorLogger:
    def test_behavior_type_enum(self):
        from telemetry.behavior_logger import BehaviorType

        assert BehaviorType.LANE_LOST != BehaviorType.OFF_TRACK
        assert BehaviorType.LANE_LOST.value == "lane_lost"

    def test_severity_enum(self):
        from telemetry.behavior_logger import Severity

        assert Severity.INFO != Severity.ERROR
        assert Severity.WARNING.value == "warning"

    def test_behavior_logger_init(self, tmp_path):
        from telemetry.behavior_logger import BehaviorLogger

        logger = BehaviorLogger(snapshot_dir=str(tmp_path))
        assert logger is not None


class TestLaneLossDetector:
    def test_lane_loss_init(self):
        from telemetry.lane_loss_detector import LaneLossDetector

        detector = LaneLossDetector()
        assert detector is not None


class TestTelemetryHub:
    def test_telemetry_hub_init(self, tmp_path):
        from telemetry.telemetry_hub import TelemetryHub

        hub = TelemetryHub(
            run_dir=str(tmp_path), enable_carla_sampler=False, enable_context_logger=False
        )
        assert hub is not None


class TestInfluxDBExporter:
    def test_telemetry_exporter_init(self):
        from telemetry.influxdb_exporter import TelemetryExporter

        exporter = TelemetryExporter()
        assert exporter is not None


class TestCarlaDataSampler:
    def test_carla_data_sampler_init(self):
        from telemetry.carla_data_sampler import CarlaDataSampler

        sampler = CarlaDataSampler()
        assert sampler is not None


class TestAIReportGenerator:
    def test_ai_report_generator_init(self):
        from telemetry.ai_report_generator import AiReportGenerator

        gen = AiReportGenerator()
        assert gen is not None


class TestAvoidanceTestReport:
    def test_avoidance_test_report_init(self):
        from telemetry.avoidance_test_report import AvoidanceTestReport

        report = AvoidanceTestReport()
        assert report is not None


class TestBehaviorContextLogger:
    def test_behavior_context_logger_init(self):
        from telemetry.behavior_context_logger import BehaviorContextLogger

        logger = BehaviorContextLogger()
        assert logger is not None


# ═══════════════════════════════════════════════════════════════════════════
# Core modules
# ═══════════════════════════════════════════════════════════════════════════
class TestCoreInit:
    def test_core_imports(self):
        import core

        assert hasattr(core, "__file__")


class TestCarlaInterface:
    def test_carla_interface_init(self):
        from core.carla_interface import CarlaInterface

        iface = CarlaInterface()
        assert iface is not None


class TestMPCRunner:
    def test_perception_thread_init(self):
        import queue

        from core.mpc_runner import PerceptionThread

        pipeline = MagicMock()
        cam_q = queue.Queue()
        result_q = queue.Queue()
        thread = PerceptionThread(pipeline, cam_q, result_q)
        assert thread is not None
        assert not thread.running


# ═══════════════════════════════════════════════════════════════════════════
# GUI modules (testable without Qt display)
# ═══════════════════════════════════════════════════════════════════════════
class TestGUIImports:
    def test_gui_init_imports(self):
        import gui

        assert hasattr(gui, "__file__")

    def test_gui_theme_colors(self):
        from gui.theme import ACCENT_COLOR, BG_COLOR, DARK_THEME

        assert ACCENT_COLOR is not None
        assert BG_COLOR is not None

    def test_gui_models_frame_data(self):
        from gui.models import FrameData

        fd = FrameData(
            rgb=np.zeros((10, 10, 3), dtype=np.uint8),
            speed_kmh=30.0,
            steer=0.0,
            throttle=0.5,
            brake=0.0,
            cte_m=0.1,
            heading_rad=0.0,
            curvature=0.001,
            mode="auto",
            lane_conf=0.8,
        )
        assert fd is not None
        assert fd.speed_kmh == 30.0

    def test_gui_models_compute_weights(self):
        from gui.models import compute_adaptive_weights

        weights = compute_adaptive_weights(confidence=0.8, curvature=0.01)
        assert weights is not None
        assert isinstance(weights, dict)


class TestGUIProcessBridge:
    def test_bridge_init(self):
        from gui.gui_process_bridge import GuiProcessBridge

        bridge = GuiProcessBridge()
        assert bridge is not None


# ═══════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════
class TestMainModule:
    def test_main_module_path(self):
        # main.py is at project root, not in src/
        from pathlib import Path

        main_path = Path("/home/supawich/Desktop/FrontViewPredictiveControl/main.py")
        assert main_path.exists()


# ═══════════════════════════════════════════════════════════════════════════
# Perception modules with low coverage
# ═══════════════════════════════════════════════════════════════════════════
class TestBEVLanePipeline:
    def test_bev_pipeline_import(self):
        from perception.birds_eye_view_lane_pipeline import BEVLanePipeline

        assert BEVLanePipeline is not None


class TestUNetInit:
    def test_unet_import(self):
        from perception.unet import LaneUNet

        assert LaneUNet is not None


class TestClassicalDetector:
    def test_classical_lane_import(self):
        from perception.classical.detector import ClassicalLane

        assert ClassicalLane is not None


# ═══════════════════════════════════════════════════════════════════════════
# Control __init__ additional
# ═══════════════════════════════════════════════════════════════════════════
class TestControlModule:
    def test_control_module_functions(self):
        import control

        # Check if it has expected attributes
        assert hasattr(control, "__file__")


# ═══════════════════════════════════════════════════════════════════════════
# Carla input/output
# ═══════════════════════════════════════════════════════════════════════════
class TestCarlaInputOutput:
    def test_module_imports(self):
        import carla_input_output

        assert hasattr(carla_input_output, "__file__")


# ═══════════════════════════════════════════════════════════════════════════
# Run analyzer with tmp_path
# ═══════════════════════════════════════════════════════════════════════════
class TestRunAnalyzerExtra:
    def test_run_analyzer_with_dir(self, tmp_path):
        from metrics.run_analyzer import RunAnalyzer

        analyzer = RunAnalyzer(str(tmp_path))
        assert analyzer is not None

    def test_run_analyzer_empty_dir(self, tmp_path):
        from metrics.run_analyzer import RunAnalyzer

        analyzer = RunAnalyzer(str(tmp_path))
        # Should handle empty directory gracefully
        assert hasattr(analyzer, "run_dir")


# ═══════════════════════════════════════════════════════════════════════════
# Metrics collector additional
# ═══════════════════════════════════════════════════════════════════════════
class TestMetricsCollector:
    def test_frame_metrics_defaults(self):
        from telemetry.metrics_collector import FrameMetrics

        m = FrameMetrics()
        assert m.frame_idx == 0
        assert m.speed_ms == 0.0

    def test_metrics_collector_init(self):
        from telemetry.metrics_collector import MetricsCollector

        mc = MetricsCollector()
        assert mc is not None
        assert len(mc.frames) == 0

    def test_metrics_collector_record(self):
        from telemetry.metrics_collector import MetricsCollector

        mc = MetricsCollector()
        state = MagicMock()
        state.cte_m = 0.1
        state.heading_rad = 0.0
        state.curvature = 0.001
        state.lane_conf = 0.8
        state.geometry_valid = True
        state.steer = 0.0
        state.throttle = 0.5
        state.brake = 0.0
        state.solver_status = "ok"
        state.mpc_solve_time_ms = 5.0
        state.safety_active = False
        state.final_steer = 0.0
        state.final_throttle = 0.5
        state.final_brake = 0.0
        mc.record_from_frame_state(
            frame_idx=0,
            speed_ms=5.0,
            steer=0.0,
            throttle=0.5,
            brake=0.0,
            frame_state=state,
            mpc_solve_time_ms=5.0,
            mpc_solver_status="ok",
            loop_time_ms=10.0,
            safety_active=False,
        )
        assert len(mc.frames) == 1
        assert mc.frames[0].speed_ms == 5.0


# ═══════════════════════════════════════════════════════════════════════════
# Realtime stats additional
# ═══════════════════════════════════════════════════════════════════════════
class TestRealTimeStats:
    def test_init(self):
        from metrics.realtime_stats import RealTimeStats

        stats = RealTimeStats()
        assert stats is not None

    def test_update(self):
        from metrics.realtime_stats import RealTimeStats

        stats = RealTimeStats()
        state = MagicMock()
        state.cte_m = 0.1
        state.heading_rad = 0.0
        state.curvature = 0.001
        state.lane_conf = 0.8
        state.steer = 0.0
        state.throttle = 0.5
        state.brake = 0.0
        state.final_steer = 0.0
        state.final_throttle = 0.5
        state.final_brake = 0.0
        state.solver_status = "ok"
        state.mpc_solve_time_ms = 5.0
        state.safety_active = False
        state.aeb_active = False
        state.acc_active = False
        state.ldw_state = "IN_LANE"
        state.tja_active = False
        state.stuck_recovery_active = False
        stats.update(state, {"frame_idx": 0, "speed_ms": 5.0, "loop_time_ms": 10.0, "fps": 30.0})
        # Should not crash


# ═══════════════════════════════════════════════════════════════════════════
# Telemetry collector additional
# ═══════════════════════════════════════════════════════════════════════════
class TestTelemetryCollector:
    def test_comprehensive_init(self):
        from metrics.telemetry_collector import ComprehensiveTelemetryCollector

        collector = ComprehensiveTelemetryCollector()
        assert collector is not None

    def test_telemetry_frame_dataclass(self):
        from metrics.telemetry_collector import TelemetryFrame

        frame = TelemetryFrame()
        assert frame is not None

    def test_async_sink_init(self):
        from metrics.telemetry_collector import AsyncTelemetrySink, ComprehensiveTelemetryCollector

        collector = ComprehensiveTelemetryCollector()
        sink = AsyncTelemetrySink(collector)
        assert sink is not None
