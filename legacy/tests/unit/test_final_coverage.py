"""Tests for control/__init__, bridge/obstacles, carla_input_output, managers, metrics."""

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ═══════════════════════════════════════════════════════════════════════════
# Control __init__ (re-exports from control.lane_mpc)
# ═══════════════════════════════════════════════════════════════════════════
class TestControlMPC:
    def test_mpc_config_defaults(self):
        from control import MPCConfig

        cfg = MPCConfig()
        assert cfg.N == 15
        assert cfg.L == 2.875
        assert cfg.max_steer == 0.85  # real LaneMPC default (was 0.7 in old dup)

    def test_mpc_init(self):
        from control import LaneMPC, MPCConfig

        cfg = MPCConfig(N=5)  # small horizon for speed
        mpc = LaneMPC(cfg)
        assert mpc is not None
        assert mpc._solver is not None

    def test_mpc_solve_straight(self):
        from control import LaneMPC, MPCConfig

        cfg = MPCConfig(N=5)
        mpc = LaneMPC(cfg)
        # real LaneMPC.solve returns 4 values: (steer, accel, status, trajectory)
        result = mpc.solve(
            x0=0,
            y0=0,
            psi0=0,
            v0=5.0,
            v_ref=5.0,
            cte=0,
            heading_err=0,
            curvature=0,
        )
        steer, accel, status = result[0], result[1], result[2]
        assert status in ("Solve_Succeeded", "Fallback_PP")
        assert abs(steer) <= cfg.max_steer
        assert cfg.min_accel <= accel <= cfg.max_accel

    def test_mpc_solve_with_cte(self):
        from control import LaneMPC, MPCConfig

        cfg = MPCConfig(N=5)
        mpc = LaneMPC(cfg)
        result = mpc.solve(
            x0=0,
            y0=0.5,
            psi0=0,
            v0=5.0,
            v_ref=5.0,
            cte=0.5,
            heading_err=0,
            curvature=0,
        )
        steer, accel, status = result[0], result[1], result[2]
        assert status in ("Solve_Succeeded", "Fallback_PP")
        # Should steer to correct CTE
        assert abs(steer) <= cfg.max_steer

    def test_mpc_steer_to_carla(self):
        from control import LaneMPC, MPCConfig

        cfg = MPCConfig(N=5, max_steer=0.7)
        mpc = LaneMPC(cfg)
        assert mpc.steer_to_carla(0.0) == 0.0
        assert mpc.steer_to_carla(0.7) == pytest.approx(1.0)
        assert mpc.steer_to_carla(-0.7) == pytest.approx(-1.0)
        # Clipping
        assert mpc.steer_to_carla(1.0) == 1.0

    def test_mpc_accel_to_carla_positive(self):
        from control import LaneMPC, MPCConfig

        cfg = MPCConfig(N=5)
        mpc = LaneMPC(cfg)
        throttle, brake = mpc.accel_to_carla(3.0)
        assert throttle > 0
        assert brake == 0.0

    def test_mpc_accel_to_carla_negative(self):
        from control import LaneMPC, MPCConfig

        cfg = MPCConfig(N=5)
        mpc = LaneMPC(cfg)
        throttle, brake = mpc.accel_to_carla(-3.0)
        assert throttle == 0.0
        assert brake > 0

    def test_mpc_accel_to_carla_zero(self):
        from control import LaneMPC, MPCConfig

        cfg = MPCConfig(N=5)
        mpc = LaneMPC(cfg)
        throttle, brake = mpc.accel_to_carla(0.0)
        assert throttle == 0.0
        assert brake == 0.0

    def test_mpc_warm_start(self):
        from control import LaneMPC, MPCConfig

        cfg = MPCConfig(N=5)
        mpc = LaneMPC(cfg)
        # First solve
        mpc.solve(0, 0, 0, 5, 5, 0, 0, 0)
        # Second solve should use warm start
        assert mpc._prev_x0 is not None
        mpc.solve(0, 0.1, 0, 5, 5, 0.1, 0, 0)
        # Should still work


# ═══════════════════════════════════════════════════════════════════════════
# Bridge / obstacles
# ═══════════════════════════════════════════════════════════════════════════
class TestBridgeObstacles:
    def test_get_carla_actor_type_vehicle(self):
        from bridge.obstacles import ObstacleType, _get_carla_actor_type

        actor = MagicMock(type_id="vehicle.tesla.model3")
        assert _get_carla_actor_type(actor) == ObstacleType.VEHICLE

    def test_get_carla_actor_type_bicycle(self):
        from bridge.obstacles import ObstacleType, _get_carla_actor_type

        actor = MagicMock(type_id="vehicle.bh.crossbike")
        assert _get_carla_actor_type(actor) == ObstacleType.BICYCLE

    def test_get_carla_actor_type_pedestrian(self):
        from bridge.obstacles import ObstacleType, _get_carla_actor_type

        actor = MagicMock(type_id="walker.pedestrian.0001")
        assert _get_carla_actor_type(actor) == ObstacleType.PEDESTRIAN

    def test_get_carla_actor_type_unknown(self):
        from bridge.obstacles import ObstacleType, _get_carla_actor_type

        actor = MagicMock(type_id="traffic.traffic_light")
        assert _get_carla_actor_type(actor) == ObstacleType.UNKNOWN

    def test_carla_actor_to_obstacle(self):
        from bridge.obstacles import ObstacleType, carla_actor_to_obstacle

        actor = MagicMock()
        actor.id = 42
        actor.type_id = "vehicle.tesla.model3"
        actor.get_transform.return_value.location = MagicMock(x=10, y=5, z=0)
        actor.get_transform.return_value.rotation = MagicMock(roll=0, pitch=0, yaw=90)
        actor.get_velocity.return_value = MagicMock(x=1, y=0, z=0)
        actor.bounding_box.extent = MagicMock(x=2, y=1, z=0.5)
        obs = carla_actor_to_obstacle(actor)
        assert obs is not None
        assert obs.id == 42
        assert obs.type == ObstacleType.VEHICLE

    def test_carla_actor_to_obstacle_no_transform(self):
        from bridge.obstacles import carla_actor_to_obstacle

        actor = MagicMock()
        actor.get_transform.side_effect = Exception("fail")
        obs = carla_actor_to_obstacle(actor)
        assert obs is None

    def test_get_traffic_obstacles_empty(self):
        from bridge.obstacles import get_traffic_obstacles

        world = MagicMock()
        world.get_actors.return_value = []
        obstacles = get_traffic_obstacles(world)
        assert obstacles == []

    def test_get_traffic_obstacles_with_vehicles(self):
        from bridge.obstacles import ObstacleType, get_traffic_obstacles

        actor = MagicMock()
        actor.id = 1
        actor.type_id = "vehicle.tesla.model3"
        actor.get_transform.return_value.location = MagicMock(x=10, y=5, z=0)
        actor.get_transform.return_value.rotation = MagicMock(roll=0, pitch=0, yaw=0)
        actor.get_velocity.return_value = MagicMock(x=0, y=0, z=0)
        actor.bounding_box.extent = MagicMock(x=2, y=1, z=0.5)
        world = MagicMock()
        world.get_actors.return_value = [actor]
        obstacles = get_traffic_obstacles(world, exclude_actor_id=999)
        assert len(obstacles) == 1
        assert obstacles[0].type == ObstacleType.VEHICLE

    def test_get_traffic_obstacles_exclude_ego(self):
        from bridge.obstacles import get_traffic_obstacles

        actor = MagicMock()
        actor.id = 1
        actor.type_id = "vehicle.tesla.model3"
        world = MagicMock()
        world.get_actors.return_value = [actor]
        obstacles = get_traffic_obstacles(world, exclude_actor_id=1)
        assert len(obstacles) == 0

    def test_obstacle_prediction_dataclass(self):
        from bridge.obstacles import ObstaclePrediction

        pred = ObstaclePrediction(
            obstacle_id=1,
            position=(0, 0, 0),
            velocity=(1, 0, 0),
            timestamp=0.0,
            predicted_positions=[(1, 0, 0), (2, 0, 0)],
        )
        assert pred.obstacle_id == 1
        assert len(pred.predicted_positions) == 2


# ═══════════════════════════════════════════════════════════════════════════
# Carla input/output
# ═══════════════════════════════════════════════════════════════════════════
class TestCarlaInputOutput:
    def test_module_imports(self):
        import carla_input_output

        assert hasattr(carla_input_output, "__file__")

    def test_get_waypoints(self):
        from carla_input_output import get_waypoints

        vehicle = MagicMock()
        vehicle.get_location.return_value = MagicMock(x=0, y=0, z=0)
        wp = MagicMock()
        wp.transform.location = MagicMock(x=10, y=0, z=0)
        wp.transform.rotation = MagicMock(yaw=0, pitch=0, roll=0)
        wp.next.return_value = [MagicMock(transform=wp.transform)]
        map_obj = MagicMock()
        map_obj.get_waypoint.return_value = wp
        wps = get_waypoints(vehicle, map_obj)
        assert isinstance(wps, list)

    def test_waypoints_to_cte_heading(self):
        # Use a simple namespace to avoid MagicMock issues with np.array
        from types import SimpleNamespace

        from carla_input_output import waypoints_to_cte_heading

        vt = SimpleNamespace(
            location=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            rotation=SimpleNamespace(yaw=0.0, pitch=0.0, roll=0.0),
        )
        wps = []
        for i in range(10):
            wp = SimpleNamespace(
                transform=SimpleNamespace(
                    location=SimpleNamespace(x=float(i * 2), y=0.0, z=0.0),
                    rotation=SimpleNamespace(yaw=0.0, pitch=0.0, roll=0.0),
                )
            )
            wps.append(wp)
        result = waypoints_to_cte_heading(vt, wps)
        # Should return (cte, heading, curvature)
        assert len(result) == 3


# ═══════════════════════════════════════════════════════════════════════════
# Managers additional
# ═══════════════════════════════════════════════════════════════════════════
class TestCarlaManager:
    def test_connect_not_connected(self):
        from managers.carla_manager import CarlaManager

        mgr = CarlaManager()
        assert not mgr.connected

    def test_cleanup(self):
        from managers.carla_manager import CarlaManager

        mgr = CarlaManager()
        mgr.cleanup()  # should not crash


class TestControlManager:
    def test_init(self):
        from managers.control_manager import ControlManager

        mgr = ControlManager()
        assert mgr is not None


class TestPerceptionManager:
    def test_init(self):
        from managers.perception_manager import PerceptionManager

        mgr = PerceptionManager()
        assert mgr is not None


# ═══════════════════════════════════════════════════════════════════════════
# Run analyzer with actual data
# ═══════════════════════════════════════════════════════════════════════════
class TestRunAnalyzerWithDir:
    def test_analyze_empty(self, tmp_path):
        from metrics.run_analyzer import RunAnalyzer

        analyzer = RunAnalyzer(str(tmp_path))
        # Should not crash on empty dir
        assert hasattr(analyzer, "run_dir")


# ═══════════════════════════════════════════════════════════════════════════
# Lane trajectory pipeline additional
# ═══════════════════════════════════════════════════════════════════════════
class TestLaneTrajectoryPipeline:
    def test_module_imports(self):
        from perception.lane_trajectory import LaneTrajectoryPipeline

        assert LaneTrajectoryPipeline is not None


# ═══════════════════════════════════════════════════════════════════════════
# BEV lane pipeline
# ═══════════════════════════════════════════════════════════════════════════
class TestBEVLanePipelineImport:
    def test_import(self):
        from perception.birds_eye_view_lane_pipeline import BEVLanePipeline

        assert BEVLanePipeline is not None


# ═══════════════════════════════════════════════════════════════════════════
# Lane detector
# ═══════════════════════════════════════════════════════════════════════════
class TestLaneDetectorImport:
    def test_import(self):
        from perception.lane_detector import LaneDetector

        assert LaneDetector is not None


# ═══════════════════════════════════════════════════════════════════════════
# Ego lane tracker
# ═══════════════════════════════════════════════════════════════════════════
class TestEgoLaneTracker:
    def test_import(self):
        from perception.ego_lane_tracker import EgoLaneTracker

        assert EgoLaneTracker is not None


# ═══════════════════════════════════════════════════════════════════════════
# Kalman lane tracker
# ═══════════════════════════════════════════════════════════════════════════
class TestKalmanLaneTracker:
    def test_import(self):
        from perception.kalman_lane_tracker import KalmanLaneTracker

        assert KalmanLaneTracker is not None


# ═══════════════════════════════════════════════════════════════════════════
# Spline lane fitting
# ═══════════════════════════════════════════════════════════════════════════
class TestSplineLaneFitting:
    def test_import(self):
        from perception.spline_lane_fitting import BSplineLaneFitter

        assert BSplineLaneFitter is not None


# ═══════════════════════════════════════════════════════════════════════════
# Depth estimation
# ═══════════════════════════════════════════════════════════════════════════
class TestDepthEstimation:
    def test_import(self):
        from perception.depth_estimation import DepthEstimator

        assert DepthEstimator is not None


# ═══════════════════════════════════════════════════════════════════════════
# Traffic sign recognition
# ═══════════════════════════════════════════════════════════════════════════
class TestTrafficSignRecognition:
    def test_import(self):
        from perception.traffic_sign_recognition import TrafficSignRecognizer

        assert TrafficSignRecognizer is not None

    def test_traffic_light_controller(self):
        from perception.traffic_sign_recognition import TrafficLightController

        ctrl = TrafficLightController()
        assert ctrl is not None


# ═══════════════════════════════════════════════════════════════════════════
# Planning modules
# ═══════════════════════════════════════════════════════════════════════════
class TestLaneMapFusion:
    def test_import(self):
        from planning.lane_map_fusion import LaneMapFusion

        assert LaneMapFusion is not None


class TestMapRenderer:
    def test_import(self):
        from planning.map_renderer import MapRenderer

        assert MapRenderer is not None


# ═══════════════════════════════════════════════════════════════════════════
# Localization
# ═══════════════════════════════════════════════════════════════════════════
class TestEKF:
    def test_import(self):
        from localization.ekf import EKF

        assert EKF is not None


class TestMapMatcher:
    def test_import(self):
        from localization.map_matcher import MapMatcher

        assert MapMatcher is not None


class TestVisualLocalizer:
    def test_import(self):
        from localization.visual_localizer import VisualLocalizer

        assert VisualLocalizer is not None
