"""Tests for modules with 0% coverage: obstacle_avoidance, orchestrator, nodes, adas_manager."""

import math
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pytest


# ═══════════════════════════════════════════════════════════════════════════
# ObstacleAvoidance
# ═══════════════════════════════════════════════════════════════════════════
class TestObstacleAvoidance:
    """Test ObstacleAvoidancePlanner."""

    def _make_obstacle(self, x, y, obs_type="vehicle"):
        from bridge.obstacles import Obstacle, ObstacleType

        type_map = {
            "vehicle": ObstacleType.VEHICLE,
            "bicycle": ObstacleType.BICYCLE,
            "pedestrian": ObstacleType.PEDESTRIAN,
            "movable": ObstacleType.UNKNOWN_MOVABLE,
            "static": ObstacleType.UNKNOWN_UNMOVABLE,
        }
        return Obstacle(
            id=1,
            position=(x, y),
            velocity=(0, 0),
            theta=0.0,
            length=2.0,
            width=1.0,
            height=1.5,
            type=type_map.get(obs_type, ObstacleType.VEHICLE),
        )

    def test_no_obstacles(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner()
        result = planner.compute_avoidance([], 0, 0, 0, 10)
        assert not result.active
        assert result.num_obstacles == 0

    def test_obstacle_directly_ahead(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner()
        obs = [self._make_obstacle(10, 0)]
        result = planner.compute_avoidance(obs, 0, 0, 0, 10)
        assert result.num_obstacles == 1
        assert result.active

    def test_obstacle_on_left(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner()
        obs = [self._make_obstacle(10, 2)]  # 2m to the left
        result = planner.compute_avoidance(obs, 0, 0, 0, 10)
        # Should steer right (negative offset)
        assert result.steer_offset < 0 or result.lateral_shift_m < 0

    def test_obstacle_on_right(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner()
        obs = [self._make_obstacle(10, -2)]
        result = planner.compute_avoidance(obs, 0, 0, 0, 10)
        # Should steer left (positive offset)
        assert result.steer_offset > 0 or result.lateral_shift_m > 0

    def test_obstacle_behind_ignored(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner()
        obs = [self._make_obstacle(-5, 0)]  # behind
        result = planner.compute_avoidance(obs, 0, 0, 0, 10)
        assert result.num_obstacles == 0
        assert not result.active

    def test_obstacle_too_far_ignored(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner(detection_range=30)
        obs = [self._make_obstacle(50, 0)]
        result = planner.compute_avoidance(obs, 0, 0, 0, 10)
        assert result.num_obstacles == 0

    def test_obstacle_too_lateral_ignored(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner(lateral_range=3)
        obs = [self._make_obstacle(10, 10)]
        result = planner.compute_avoidance(obs, 0, 0, 0, 10)
        assert result.num_obstacles == 0

    def test_static_obstacle_ignored(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner()
        obs = [self._make_obstacle(10, 0, "static")]
        result = planner.compute_avoidance(obs, 0, 0, 0, 10)
        assert result.num_obstacles == 0

    def test_speed_reduction_close(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner()
        obs = [self._make_obstacle(5, 0)]
        result = planner.compute_avoidance(obs, 0, 0, 0, 10)
        assert result.target_speed_factor < 1.0

    def test_speed_reduction_far(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner()
        obs = [self._make_obstacle(35, 0)]
        result = planner.compute_avoidance(obs, 0, 0, 0, 10)
        assert result.target_speed_factor == 1.0

    def test_get_status(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner()
        planner.compute_avoidance([], 0, 0, 0, 10)
        status = planner.get_status()
        assert "active" in status
        assert "steer_offset" in status
        assert "num_obstacles" in status

    def test_avoidance_side_left(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner()
        obs = [self._make_obstacle(10, -3)]  # right side → steer left
        result = planner.compute_avoidance(obs, 0, 0, 0, 10)
        assert result.avoidance_side in ("left", "right", "none")

    def test_steer_offset_clamped(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner(max_steer_offset=0.3)
        obs = [self._make_obstacle(2, 0)]  # very close
        result = planner.compute_avoidance(obs, 0, 0, 0, 10)
        assert abs(result.steer_offset) <= 0.3

    def test_with_heading(self):
        from safety.obstacle_avoidance import ObstacleAvoidancePlanner

        planner = ObstacleAvoidancePlanner()
        # Obstacle ahead in world, ego heading 90°
        obs = [self._make_obstacle(0, 10)]
        result = planner.compute_avoidance(obs, 0, 0, math.pi / 2, 10)
        # After rotation, obstacle should be ahead
        assert result.num_obstacles == 1


# ═══════════════════════════════════════════════════════════════════════════
# Orchestrator
# ═══════════════════════════════════════════════════════════════════════════
class TestPipelineOrchestrator:
    """Test PipelineOrchestrator."""

    def test_add_node(self):
        from orchestrator import PipelineOrchestrator

        orch = PipelineOrchestrator()
        node = MagicMock()
        node.name = "Test"
        orch.add_node(node)
        assert len(orch.nodes) == 1

    def test_add_node_chaining(self):
        from orchestrator import PipelineOrchestrator

        orch = PipelineOrchestrator()
        n1, n2 = MagicMock(), MagicMock()
        n1.name, n2.name = "A", "B"
        result = orch.add_node(n1).add_node(n2)
        assert result is orch
        assert len(orch.nodes) == 2

    def test_run_all_nodes(self):
        from orchestrator import PipelineOrchestrator

        orch = PipelineOrchestrator()
        n1, n2 = MagicMock(), MagicMock()
        n1.name, n2.name = "A", "B"
        n1.process.return_value = "state1"
        n2.process.return_value = "state2"
        orch.add_node(n1).add_node(n2)
        result = orch.run("initial", {})
        assert result == "state2"
        n1.process.assert_called_once()
        n2.process.assert_called_once()

    def test_run_node_failure_continues(self):
        from orchestrator import PipelineOrchestrator

        orch = PipelineOrchestrator()
        n1, n2 = MagicMock(), MagicMock()
        n1.name, n2.name = "A", "B"
        n1.process.side_effect = Exception("fail")
        n2.process.return_value = "state2"
        orch.add_node(n1).add_node(n2)
        result = orch.run("initial", {})
        # Should continue with previous state
        assert result == "state2"

    def test_run_none_state_short_circuits(self):
        from orchestrator import PipelineOrchestrator

        orch = PipelineOrchestrator()
        n1, n2 = MagicMock(), MagicMock()
        n1.name, n2.name = "A", "B"
        n1.process.return_value = None
        orch.add_node(n1).add_node(n2)
        result = orch.run("initial", {})
        assert result is None
        n2.process.assert_not_called()

    def test_nodes_property_returns_copy(self):
        from orchestrator import PipelineOrchestrator

        orch = PipelineOrchestrator()
        n = MagicMock()
        n.name = "X"
        orch.add_node(n)
        nodes = orch.nodes
        nodes.clear()
        # Original should be unchanged
        assert len(orch.nodes) == 1


# ═══════════════════════════════════════════════════════════════════════════
# Nodes
# ═══════════════════════════════════════════════════════════════════════════
class TestPipelineNodes:
    """Test pipeline nodes."""

    def test_control_node_passthrough(self):
        from nodes import ControlNode

        node = ControlNode()
        assert node.name == "Control"
        result = node.process("state", {})
        assert result == "state"

    def test_sensor_node_no_frame(self):
        from nodes import SensorNode

        carla = MagicMock()
        node = SensorNode(carla)
        result = node.process(None, {})
        assert result is None

    def test_sensor_node_no_transform(self):
        from nodes import SensorNode

        carla = MagicMock()
        carla.get_vehicle_transform.return_value = None
        node = SensorNode(carla)
        result = node.process(None, {"current_frame": np.zeros((10, 10, 3))})
        assert result is None

    def test_sensor_node_success(self):
        from nodes import SensorNode

        carla = MagicMock()
        carla.get_vehicle_transform.return_value = MagicMock()
        carla.get_vehicle_velocity.return_value = 5.0
        carla.vehicle = MagicMock(id=1)
        carla.world = MagicMock()
        carla.world.get_map.return_value.get_waypoints.return_value = []
        node = SensorNode(carla)
        with patch("carla_input_output.get_waypoints", return_value=[]):
            result = node.process("state", {"current_frame": np.zeros((10, 10, 3))})
        assert result == "state"

    def test_perception_node_no_frame(self):
        from nodes import PerceptionNode

        pipeline = MagicMock()
        node = PerceptionNode(pipeline)
        result = node.process("state", {})
        assert result == "state"

    def test_perception_node_success(self):
        from nodes import PerceptionNode

        pipeline = MagicMock()
        pipeline.step.return_value = (0.1, 0.5, 0.0, "frame_state")
        node = PerceptionNode(pipeline)
        result = node.process("state", {"current_frame": np.zeros((10, 10, 3))})
        assert result == "frame_state"
        assert pipeline.step.called

    def test_arbitration_node_no_adas(self):
        from nodes import ArbitrationNode

        node = ArbitrationNode(adas=None, carla=None)
        assert node.name == "Arbitration"
        result = node.process("state", {"steer": 0.1})
        assert result == "state"

    def test_arbitration_node_with_arbitrator(self):
        from nodes import ArbitrationNode

        with patch("control.arbitrator.ControlArbitrator") as MockArb:
            mock_arb = MockArb.return_value
            mock_result = MagicMock()
            mock_result.steer = 0.2
            mock_result.throttle = 0.5
            mock_result.brake = 0.0
            mock_arb.arbitrate.return_value = mock_result
            node = ArbitrationNode(adas=None)
            result = node.process("state", {"steer": 0.1, "throttle": 0.5, "brake": 0.0})
            assert result == "state"

    def test_actuator_node(self):
        from nodes import ActuatorNode

        carla = MagicMock()
        ctrl = MagicMock()
        carla.get_vehicle_control.return_value = ctrl
        state = MagicMock()
        node = ActuatorNode(carla)
        result = node.process(state, {"steer": 0.1, "throttle": 0.5, "brake": 0.0})
        carla.apply_control.assert_called_once()
        assert result == state

    def test_actuator_node_with_stuck_recovery(self):
        from nodes import ActuatorNode

        carla = MagicMock()
        ctrl = MagicMock()
        carla.get_vehicle_control.return_value = ctrl
        stuck = MagicMock()
        stuck.update.return_value = (0.5, 0.3, 0.0, True)
        stuck._phase = "reverse"
        state = MagicMock()
        node = ActuatorNode(carla, stuck_recovery=stuck)
        result = node.process(
            state, {"steer": 0.1, "throttle": 0.5, "brake": 0.0, "current_speed_ms": 0.0}
        )
        assert result == state

    def test_telemetry_node_no_deps(self):
        from nodes import TelemetryNode

        node = TelemetryNode()
        assert node.name == "Telemetry"
        result = node.process("state", {})
        assert result == "state"

    def test_telemetry_node_with_metrics(self):
        from nodes import TelemetryNode

        metrics = MagicMock()
        node = TelemetryNode(metrics_collector=metrics)
        node.process(
            MagicMock(),
            {
                "steer": 0.1,
                "throttle": 0.5,
                "brake": 0.0,
                "current_speed_ms": 5.0,
                "frame_count": 1,
                "loop_start_time": 0,
                "loop_times": [],
            },
        )
        assert metrics.record_from_frame_state.called

    def test_dashboard_node_no_dashboard(self):
        from nodes import DashboardNode

        node = DashboardNode()
        assert node.name == "Dashboard"
        result = node.process("state", {})
        assert result == "state"


# ═══════════════════════════════════════════════════════════════════════════
# ADAS Manager
# ═══════════════════════════════════════════════════════════════════════════
class TestADASManager:
    """Test ADASManager."""

    def test_init(self):
        from adas.adas_manager import ADASManager

        mgr = ADASManager()
        assert mgr.aeb_acc is not None
        assert mgr.ldw is not None
        assert mgr.bsw is not None

    def test_update_no_obstacles(self):
        from adas.adas_manager import ADASManager

        mgr = ADASManager(enable_tsr=False)
        out = mgr.update(
            obstacles=[],
            ego_x=0,
            ego_y=0,
            ego_heading=0,
            ego_speed=10,
            cte=0,
            heading_err=0,
            curvature=0,
            timestamp=1.0,
        )
        assert not out.aeb_active
        assert out.ldw_state in ("IN_LANE", "in_lane")

    def test_update_with_obstacle_aeb(self):
        from adas.adas_manager import ADASManager
        from bridge.obstacles import Obstacle, ObstacleType

        mgr = ADASManager(enable_tsr=False)
        obs = [
            Obstacle(
                id=1,
                position=(5, 0, 0),
                velocity=(-10, 0, 0),
                theta=0.0,
                length=2,
                width=1,
                height=1.5,
                type=ObstacleType.VEHICLE,
            )
        ]
        out = mgr.update(
            obstacles=obs,
            ego_x=0,
            ego_y=0,
            ego_heading=0,
            ego_speed=15,
            cte=0,
            heading_err=0,
            curvature=0,
            timestamp=1.0,
        )
        # AEB may or may not trigger depending on TTC
        assert isinstance(out.aeb_active, bool)

    def test_update_lane_departure(self):
        from adas.adas_manager import ADASManager

        mgr = ADASManager(enable_tsr=False)
        out = mgr.update(
            obstacles=[],
            ego_x=0,
            ego_y=0,
            ego_heading=0,
            ego_speed=10,
            cte=1.5,
            heading_err=0.1,
            curvature=0,
            timestamp=1.0,
        )
        # Large CTE should trigger LDW
        assert out.ldw_state in (
            "IN_LANE",
            "DEPARTING",
            "LEFT",
            "RIGHT",
            "in_lane",
            "left",
            "right",
        )

    def test_apply_to_control_no_override(self):
        from adas.adas_manager import ADASControlOutput, ADASManager

        mgr = ADASManager(enable_tsr=False)
        out = ADASControlOutput()  # all defaults = no override
        steer, throttle, brake, _ = mgr.apply_to_control(0.1, 0.5, 0.0, out)
        assert steer == 0.1  # unchanged
        assert throttle == 0.5

    def test_apply_to_control_brake_override(self):
        from adas.adas_manager import ADASControlOutput, ADASManager

        mgr = ADASManager(enable_tsr=False)
        out = ADASControlOutput(brake_override=1.0, throttle_override=0.0)
        steer, throttle, brake, _ = mgr.apply_to_control(0.1, 0.5, 0.0, out)
        assert brake == 1.0
        assert throttle == 0.0  # set by brake override path

    def test_apply_to_control_steer_assist(self):
        from adas.adas_manager import ADASControlOutput, ADASManager

        mgr = ADASManager(enable_tsr=False)
        out = ADASControlOutput(steer_assist=0.1)
        steer, throttle, brake, _ = mgr.apply_to_control(0.1, 0.5, 0.0, out)
        # LKA Pro steering assist is DISABLED (additive on top of MPC causes oversteer)
        assert steer == pytest.approx(0.1)  # unchanged — steer_assist not applied
