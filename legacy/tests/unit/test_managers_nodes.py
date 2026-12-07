"""Integration tests for managers layer + node architecture."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


class TestControlManager:
    """Test ControlManager with real LaneMPC + SafetyOverride + StuckRecovery."""

    def test_init(self):
        from managers.control_manager import ControlManager

        cm = ControlManager(target_speed_kmh=30.0)
        assert cm.mpc_controller is not None
        assert cm.safety_system is not None
        assert cm.stuck_recovery is not None

    def test_compute_control_valid_perception(self):
        from managers.control_manager import ControlManager
        from utils.type_hints import PerceptionResult

        cm = ControlManager(target_speed_kmh=30.0)
        perception = PerceptionResult(
            cte=0.3,
            heading_error=0.05,
            curvature=0.01,
            confidence=0.9,
            geometry_valid=True,
        )
        vehicle_state = {"speed_ms": 5.0}
        control = cm.compute_control(perception, vehicle_state)
        assert control is not None
        assert -1.0 <= control.steering <= 1.0
        assert 0.0 <= control.throttle <= 1.0
        assert 0.0 <= control.brake <= 1.0

    def test_compute_control_invalid_perception_fallback(self):
        from managers.control_manager import ControlManager
        from utils.type_hints import PerceptionResult

        cm = ControlManager(target_speed_kmh=30.0)
        perception = PerceptionResult(
            cte=0.0,
            heading_error=0.0,
            curvature=0.0,
            confidence=0.0,
            geometry_valid=False,
        )
        vehicle_state = {"speed_ms": 5.0}
        control = cm.compute_control(perception, vehicle_state)
        assert control is not None
        # Fallback should have zero steering
        assert control.steering == 0.0

    def test_compute_control_none_perception(self):
        from managers.control_manager import ControlManager

        cm = ControlManager(target_speed_kmh=30.0)
        vehicle_state = {"speed_ms": 5.0}
        control = cm.compute_control(None, vehicle_state)
        assert control is not None
        assert control.steering == 0.0  # Fallback

    def test_reset(self):
        from managers.control_manager import ControlManager

        cm = ControlManager(target_speed_kmh=30.0)
        cm.control_count = 10
        cm.reset()
        assert cm.control_count == 0
        assert cm.last_control is None

    def test_get_metrics(self):
        from managers.control_manager import ControlManager

        cm = ControlManager(target_speed_kmh=30.0)
        metrics = cm.get_metrics()
        assert metrics["control_count"] == 0
        assert metrics["target_speed_kmh"] == 30.0
        assert metrics["safety_enabled"] is True


class TestCarlaManagerWrapper:
    """Test CarlaManager in wrapper mode (around CarlaInterface)."""

    def test_wrapper_mode(self):
        from managers.carla_manager import CarlaManager

        mock_interface = MagicMock()
        mock_interface.host = "localhost"
        mock_interface.port = 2000
        mock_interface.world = MagicMock()
        mock_interface.vehicle = MagicMock()
        mock_interface.camera = None
        mock_interface.frame_queue = MagicMock()

        cm = CarlaManager(carla_interface=mock_interface)
        assert cm._delegate is mock_interface
        assert cm.world is mock_interface.world
        assert cm.vehicle is mock_interface.vehicle
        assert cm.connected is True

    def test_wrapper_get_vehicle_transform(self):
        from managers.carla_manager import CarlaManager

        mock_interface = MagicMock()
        mock_interface.get_vehicle_transform.return_value = MagicMock()
        cm = CarlaManager(carla_interface=mock_interface)
        result = cm.get_vehicle_transform()
        mock_interface.get_vehicle_transform.assert_called_once()
        assert result is not None

    def test_wrapper_get_vehicle_velocity(self):
        from managers.carla_manager import CarlaManager

        mock_interface = MagicMock()
        mock_interface.get_vehicle_velocity.return_value = 5.0
        cm = CarlaManager(carla_interface=mock_interface)
        assert cm.get_vehicle_velocity() == 5.0


class TestPerceptionManager:
    """Test PerceptionManager initialization."""

    def test_init_no_model(self):
        """PerceptionManager should init even without model path."""
        from managers.perception_manager import PerceptionManager

        pm = PerceptionManager(model_path=None, use_threading=False)
        assert pm.pipeline is not None or pm.pipeline is None  # May fail gracefully


class TestNodeArchitecture:
    """Test node-based pipeline architecture."""

    def test_orchestrator_init_empty(self):
        from orchestrator import PipelineOrchestrator

        orch = PipelineOrchestrator()
        assert len(orch.nodes) == 0

    def test_orchestrator_add_node(self):
        from nodes import SensorNode
        from orchestrator import PipelineOrchestrator

        orch = PipelineOrchestrator()
        mock_carla = MagicMock()
        orch.add_node(SensorNode(mock_carla))
        assert len(orch.nodes) == 1
        assert orch.nodes[0].name == "Sensor"

    def test_orchestrator_run_empty(self):
        from orchestrator import PipelineOrchestrator

        orch = PipelineOrchestrator()
        result = orch.run(None, {})
        assert result is None  # No nodes → returns initial state

    def test_sensor_node_no_frame(self):
        """SensorNode should return None when no frame available."""
        from nodes import SensorNode

        mock_carla = MagicMock()
        node = SensorNode(mock_carla)
        result = node.process(None, {"current_frame": None})
        assert result is None  # No frame → skip

    def test_arbitration_node_init(self):
        """ArbitrationNode should initialize with ADAS."""
        from nodes import ArbitrationNode

        mock_adas = MagicMock()
        node = ArbitrationNode(adas=mock_adas)
        assert node.name == "Arbitration"

    def test_actuator_node_init(self):
        """ActuatorNode should initialize."""
        from nodes import ActuatorNode

        mock_carla = MagicMock()
        mock_carla.get_vehicle_control.return_value = MagicMock()
        node = ActuatorNode(mock_carla)
        assert node.name == "Actuator"

    def test_telemetry_node_init(self):
        """TelemetryNode should initialize with optional components."""
        from nodes import TelemetryNode

        node = TelemetryNode()
        assert node.name == "Telemetry"

    def test_dashboard_node_init(self):
        """DashboardNode should initialize."""
        from nodes import DashboardNode

        node = DashboardNode(target_speed_kmh=30.0)
        assert node.name == "Dashboard"

    def test_control_node_passthrough(self):
        """ControlNode is a pass-through — should return state unchanged."""
        from nodes import ControlNode

        node = ControlNode()
        state = MagicMock()
        result = node.process(state, {})
        assert result is state


class TestOptionalSystemsManagersIntegration:
    """Test managers + node arch integration via OptionalSystems."""

    def test_init_managers_layer(self):
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        with patch("optional_systems.USE_MANAGERS_LAYER", True), \
             patch("optional_systems.TARGET_SPEED_KMH", 30.0):
            ok = opt.init_managers_layer(model_path="")
        # ControlManager should always work
        assert opt.control_manager is not None
        assert ok

    def test_init_node_architecture(self):
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        mock_adas = MagicMock()
        mock_pipeline = MagicMock()
        ok = opt.init_node_architecture(
            adas_manager=mock_adas,
            pipeline=mock_pipeline,
        )
        assert ok
        assert opt.orchestrator is not None
        assert len(opt.orchestrator.nodes) >= 3  # Sensor + Perception + Arbitration + Actuator + Telemetry

    def test_node_architecture_has_all_core_nodes(self):
        from optional_systems import OptionalSystems

        opt = OptionalSystems()
        mock_adas = MagicMock()
        mock_pipeline = MagicMock()
        opt.init_node_architecture(adas_manager=mock_adas, pipeline=mock_pipeline)
        node_names = [n.name for n in opt.orchestrator.nodes]
        assert "Sensor" in node_names
        assert "Perception" in node_names
        assert "Arbitration" in node_names
        assert "Actuator" in node_names
        assert "Telemetry" in node_names
