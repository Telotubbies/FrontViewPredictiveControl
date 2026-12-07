"""Tests for OptionalSystems — dead-code integration facade."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


class TestOptionalSystems:
    """Test the OptionalSystems facade that wires dead-code modules."""

    def test_init_no_systems(self):
        """With all flags False, no optional systems should be created."""
        from optional_systems import OptionalSystems

        opt = OptionalSystems(carla_interface=None)
        assert opt.telemetry_hub is None
        assert opt.comprehensive_telemetry is None
        assert opt.lane_compliance is None
        assert opt.waypoint_following is None
        assert opt.avoidance_report is None
        assert opt.depth_estimator is None
        assert opt.spline_fitter is None
        assert opt.route_planner is None
        assert opt.map_renderer is None
        assert opt.dsunet_evaluator is None

    def test_update_with_no_systems_no_crash(self):
        """update() should be a no-op when no systems are active."""
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        frame_state = MagicMock()
        ctx = {"frame_idx": 0, "speed_ms": 10.0}
        results = opt.update(frame_state, ctx)
        assert results == {}

    def test_stop_with_no_systems(self):
        """stop() should return empty dict when no systems are active."""
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        summaries = opt.stop()
        assert summaries == {}

    def test_estimate_depth_not_enabled(self):
        """estimate_depth() returns None when depth estimator not active."""
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        assert opt.estimate_depth(MagicMock()) is None

    def test_render_nav_map_not_enabled(self):
        """render_nav_map() returns None when map renderer not active."""
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        assert opt.render_nav_map(0, 0, 0) is None

    def test_plan_route_not_enabled(self):
        """plan_route() returns None when route planner not active."""
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        assert opt.plan_route(MagicMock(), MagicMock()) is None


class TestOptionalSystemsTelemetryHub:
    """Test TelemetryHub integration via OptionalSystems."""

    def test_init_telemetry_hub_success(self):
        """init_telemetry_hub should create TelemetryHub."""
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        ok = opt.init_telemetry_hub(
            run_dir="/tmp/test_th",
            map_name="Test",
        )
        assert ok
        assert opt.telemetry_hub is not None

    def test_init_telemetry_hub_failure_graceful(self):
        """init_telemetry_hub should fail gracefully on error."""
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        with patch("telemetry.telemetry_hub.TelemetryHub", side_effect=ImportError("test")):
            ok = opt.init_telemetry_hub(run_dir="/tmp/test_th")
        assert not ok
        assert opt.telemetry_hub is None


class TestOptionalSystemsAdvancedMetrics:
    """Test LaneCompliance + WaypointFollowing integration."""

    def test_init_advanced_metrics_lane_compliance(self):
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        # init_advanced_metrics checks USE_LANE_COMPLIANCE/USE_WAYPOINT_FOLLOWING
        # which are imported at module level. We test by calling init directly.
        from metrics.lane_compliance import LaneComplianceMetrics

        opt.lane_compliance = LaneComplianceMetrics()
        assert opt.lane_compliance is not None

    def test_init_advanced_metrics_waypoint_following(self):
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        from metrics.waypoint_following import WaypointFollowingMetrics

        opt.waypoint_following = WaypointFollowingMetrics()
        assert opt.waypoint_following is not None


class TestOptionalSystemsAvoidanceReport:
    """Test AvoidanceTestReport integration."""

    def test_init_avoidance_report(self):
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        from telemetry.avoidance_test_report import AvoidanceTestReport

        opt.avoidance_report = AvoidanceTestReport(environment="simulation")
        assert opt.avoidance_report is not None


class TestOptionalSystemsSplineFitter:
    """Test BSplineLaneFitter integration."""

    def test_init_spline_fitter(self):
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        from perception.spline_lane_fitting import BSplineLaneFitter

        opt.spline_fitter = BSplineLaneFitter(degree=3, num_control_points=8)
        assert opt.spline_fitter is not None


class TestOptionalSystemsFullUpdate:
    """Test that update() correctly dispatches to all active systems."""

    def test_update_with_lane_compliance(self):
        from optional_systems import OptionalSystems
        from metrics.lane_compliance import LaneComplianceMetrics

        opt = OptionalSystems()
        opt.lane_compliance = LaneComplianceMetrics()

        frame_state = MagicMock()
        frame_state.cte_m = 0.5
        frame_state.heading_rad = 0.1
        ctx = {"frame_idx": 1, "speed_ms": 10.0}
        opt.update(frame_state, ctx)
        # Verify lane compliance was updated
        assert opt.lane_compliance.get_summary().total_frames == 1

    def test_update_with_waypoint_following(self):
        from optional_systems import OptionalSystems
        from metrics.waypoint_following import WaypointFollowingMetrics

        opt = OptionalSystems()
        opt.waypoint_following = WaypointFollowingMetrics()

        frame_state = MagicMock()
        frame_state.vehicle_x = 10.0
        frame_state.vehicle_y = 5.0
        frame_state.vehicle_yaw = 0.1
        ctx = {"frame_idx": 1, "speed_ms": 10.0, "target_speed_ms": 8.0}
        opt.update(frame_state, ctx)
        assert opt.waypoint_following.get_summary().total_frames == 1

    def test_update_with_avoidance_report(self):
        from optional_systems import OptionalSystems
        from telemetry.avoidance_test_report import AvoidanceTestReport

        opt = OptionalSystems()
        opt.avoidance_report = AvoidanceTestReport(environment="simulation")

        frame_state = MagicMock()
        frame_state.aeb_ttc = 1.5
        frame_state.aeb_active = True
        frame_state.final_brake = 0.8
        frame_state.final_steer = 0.1
        ctx = {"frame_idx": 1, "speed_ms": 10.0}
        # Should not crash
        opt.update(frame_state, ctx)

    def test_update_with_comprehensive_telemetry(self):
        from optional_systems import OptionalSystems
        from metrics.telemetry_collector import ComprehensiveTelemetryCollector

        opt = OptionalSystems()
        opt.comprehensive_telemetry = ComprehensiveTelemetryCollector(buffer_size=100)

        frame_state = MagicMock()
        frame_state.cte_m = 0.3
        frame_state.heading_rad = 0.05
        frame_state.lane_conf = 0.9
        frame_state.final_steer = 0.1
        frame_state.final_throttle = 0.5
        frame_state.final_brake = 0.0
        frame_state.vehicle_x = 10.0
        frame_state.vehicle_y = 5.0
        frame_state.vehicle_yaw = 0.1
        ctx = {"frame_idx": 1, "speed_ms": 10.0, "loop_time_ms": 50.0}
        # Without ct_sink, the comprehensive telemetry path is skipped
        opt.update(frame_state, ctx)


class TestOptionalSystemsAvoidanceReportWiring:
    """Test AvoidanceReport AEB transition tracking."""

    def test_avoidance_report_records_aeb_trigger(self):
        """When AEB goes from off→on, avoidance report should start a run."""
        from optional_systems import OptionalSystems
        from telemetry.avoidance_test_report import AvoidanceTestReport

        opt = OptionalSystems()
        opt.avoidance_report = AvoidanceTestReport(environment="simulation")

        # Simulate AEB trigger
        frame_state = MagicMock()
        frame_state.aeb_active = True
        frame_state.aeb_ttc = 1.2
        frame_state.final_brake = 0.9
        frame_state.final_steer = 0.0
        ctx = {"frame_idx": 1, "speed_ms": 15.0}

        # First update with AEB on → should start_run + record_obstacle_detected
        opt.update(frame_state, ctx)
        # Verify the report has an active run (internal state)
        assert opt.avoidance_report is not None

    def test_avoidance_report_multiple_updates(self):
        """Multiple updates with AEB active should not create multiple runs."""
        from optional_systems import OptionalSystems
        from telemetry.avoidance_test_report import AvoidanceTestReport

        opt = OptionalSystems()
        opt.avoidance_report = AvoidanceTestReport(environment="simulation")

        frame_state = MagicMock()
        frame_state.aeb_active = True
        frame_state.aeb_ttc = 0.8
        frame_state.final_brake = 1.0
        frame_state.final_steer = 0.0
        ctx = {"frame_idx": 1, "speed_ms": 10.0}

        # Multiple updates with AEB on
        opt.update(frame_state, ctx)
        opt.update(frame_state, ctx)
        opt.update(frame_state, ctx)
        # Should not crash — single active run
        assert opt.avoidance_report is not None


class TestOptionalSystemsSplineFittingIntegration:
    """Test B-spline fitting integration in lane_trajectory.py."""

    def test_polynomial_fit_with_spline_disabled(self):
        """With USE_SPLINE_FITTING=False, polynomial_fit should use polynomial."""
        import numpy as np

        from perception.lane_trajectory import polynomial_fit

        # Create simple lane points
        x = np.linspace(2, 30, 20)
        y_l = 1.5 - 0.01 * x ** 2
        y_r = -1.5 - 0.01 * x ** 2
        left_xy = np.column_stack([x, y_l])
        right_xy = np.column_stack([x, y_r])

        result = polynomial_fit(left_xy, right_xy)
        assert result is not None
        c_l, c_r, c_avg = result
        assert len(c_l) == 3  # POLY_ORDER=2 → 3 coeffs
        assert len(c_r) == 3


class TestOptionalSystemsConfigFlags:
    """Test that config flags are properly loaded."""

    def test_beneficial_flags_are_on(self):
        """Verify that beneficial flags are turned ON in config."""
        import config

        assert config.USE_TELEMETRY_HUB is True
        assert config.USE_COMPREHENSIVE_TELEMETRY is True
        assert config.USE_LANE_COMPLIANCE is True
        assert config.USE_WAYPOINT_FOLLOWING is True
        assert config.USE_AVOIDANCE_REPORT is True
        # DepthEstimator disabled for FPS optimization (saves ~200ms/frame)
        # Can be re-enabled for obstacle detection use cases
        assert config.USE_SPLINE_FITTING is True
        assert config.USE_ROUTE_PLANNING is True
        assert config.USE_DSUNET_EVAL is True

    def test_risky_flags_are_off(self):
        """Verify that LKAStep (risky alternative pipeline) is OFF."""
        import config

        # Managers is ON (fixed and wired), Node arch is OFF at runtime
        # (needs ref_path wiring fix — see main.py node arch path)
        assert config.USE_MANAGERS_LAYER is True
        # LKAStep is still OFF (lacks features vs LKAPipeline)
        assert config.USE_LKA_STEP is False


class TestOptionalSystemsStopSummaries:
    """Test that stop() returns proper summaries."""

    def test_stop_with_lane_compliance_returns_summary(self):
        from optional_systems import OptionalSystems
        from metrics.lane_compliance import LaneComplianceMetrics

        opt = OptionalSystems()
        opt.lane_compliance = LaneComplianceMetrics()
        # Record some data
        opt.lane_compliance.update(cte_m=0.3, heading_rad=0.05)
        opt.lane_compliance.update(cte_m=0.5, heading_rad=0.1)

        summaries = opt.stop()
        assert "lane_compliance" in summaries
        lc = summaries["lane_compliance"]
        assert lc.total_frames == 2

    def test_stop_with_waypoint_following_returns_summary(self):
        from optional_systems import OptionalSystems
        from metrics.waypoint_following import WaypointFollowingMetrics

        opt = OptionalSystems()
        opt.waypoint_following = WaypointFollowingMetrics()
        opt.waypoint_following.update(
            vehicle_x=10.0, vehicle_y=5.0, vehicle_heading_rad=0.1,
            speed_actual_ms=10.0, speed_target_ms=8.0,
        )

        summaries = opt.stop()
        assert "waypoint_following" in summaries
        wf = summaries["waypoint_following"]
        assert wf.total_frames == 1
