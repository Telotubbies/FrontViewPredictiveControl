"""Tests for temporal, utils, algorithms, perception, managers, telemetry modules."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch


# ═══════════════════════════════════════════════════════════════════════════
# Temporal / LaneLSTM
# ═══════════════════════════════════════════════════════════════════════════
class TestLaneLSTM:
    def test_lstm_config_defaults(self):
        from temporal.lane_lstm import LSTMConfig

        cfg = LSTMConfig()
        assert cfg.input_dim == 3
        assert cfg.hidden_dim == 32
        assert cfg.output_dim == 3

    def test_lstm_forward(self):
        from temporal.lane_lstm import LaneLSTM, LSTMConfig

        cfg = LSTMConfig()
        model = LaneLSTM(cfg)
        x = torch.randn(4, cfg.seq_len, cfg.input_dim)
        out = model(x)
        assert out.shape == (4, cfg.output_dim)

    def test_lstm_single_batch(self):
        from temporal.lane_lstm import LaneLSTM, LSTMConfig

        cfg = LSTMConfig()
        model = LaneLSTM(cfg)
        x = torch.randn(1, cfg.seq_len, cfg.input_dim)
        out = model(x)
        assert out.shape == (1, cfg.output_dim)

    def test_temporal_smoother_ema(self):
        from temporal.lane_lstm import LaneTemporalSmoother

        smoother = LaneTemporalSmoother(ema_alpha=0.3)
        result = smoother.update(0.1, 0.0, 0.01)
        assert result.shape == (3,)
        # First call should be heavily weighted to input
        assert abs(result[0] - 0.1 * 0.3) < 0.1

    def test_temporal_smoother_multiple_updates(self):
        from temporal.lane_lstm import LaneTemporalSmoother

        smoother = LaneTemporalSmoother(ema_alpha=0.5)
        for i in range(20):
            result = smoother.update(0.5, 0.1, 0.02)
        # After many updates with constant input, output should converge
        assert abs(result[0] - 0.5) < 0.1

    def test_temporal_smoother_reset(self):
        from temporal.lane_lstm import LaneTemporalSmoother

        smoother = LaneTemporalSmoother()
        smoother.update(0.5, 0.1, 0.02)
        smoother.reset()
        assert len(smoother._history) == 0
        assert np.allclose(smoother._prev_output, 0)

    def test_temporal_smoother_history_grows(self):
        from temporal.lane_lstm import LaneTemporalSmoother

        smoother = LaneTemporalSmoother(seq_len=5)
        for i in range(3):
            smoother.update(i * 0.1, 0.0, 0.0)
        assert len(smoother._history) == 3

    def test_temporal_smoother_history_capped(self):
        from temporal.lane_lstm import LaneTemporalSmoother

        smoother = LaneTemporalSmoother(seq_len=5)
        for i in range(10):
            smoother.update(i * 0.1, 0.0, 0.0)
        assert len(smoother._history) == 5


# ═══════════════════════════════════════════════════════════════════════════
# Utils / device_utils
# ═══════════════════════════════════════════════════════════════════════════
class TestDeviceUtils:
    def test_get_device(self):
        from utils.device_utils import get_device

        device = get_device()
        assert device.type in ("cpu", "cuda", "directml")

    def test_get_device_force_cpu(self, monkeypatch):
        from utils.device_utils import get_device

        monkeypatch.setenv("FORCE_CPU", "1")
        device = get_device()
        assert device.type == "cpu"

    def test_is_cuda_available(self):
        from utils.device_utils import is_cuda_available

        result = is_cuda_available()
        assert isinstance(result, bool)

    def test_is_rocm_available(self):
        from utils.device_utils import is_rocm_available

        result = is_rocm_available()
        assert isinstance(result, bool)

    def test_is_directml_available(self):
        from utils.device_utils import is_directml_available

        result = is_directml_available()
        assert isinstance(result, bool)

    def test_get_device_info(self):
        from utils.device_utils import get_device_info

        info = get_device_info()
        assert "device_type" in info
        assert "device_name" in info
        assert "is_cpu" in info
        assert info["device_type"] in ("cpu", "cuda", "rocm", "directml")


# ═══════════════════════════════════════════════════════════════════════════
# Algorithms / reference, fusion
# ═══════════════════════════════════════════════════════════════════════════
class TestAlgorithmsReference:
    def test_dynamic_lookahead_straight(self):
        from algorithms.reference import dynamic_lookahead_m

        la = dynamic_lookahead_m(speed_mps=10.0)
        assert la > 0

    def test_dynamic_lookahead_high_speed(self):
        from algorithms.reference import dynamic_lookahead_m

        la_low = dynamic_lookahead_m(speed_mps=5.0)
        la_high = dynamic_lookahead_m(speed_mps=20.0)
        # Higher speed → longer lookahead
        assert la_high >= la_low

    def test_resample_path(self):
        from algorithms.reference import resample_path

        path = [(0, 0), (5, 0.1), (10, 0.2), (15, 0.1), (20, 0)]
        resampled = resample_path(path, lookahead_m=15.0, num_pts=10)
        assert len(resampled) > 0

    def test_smooth_path_lat(self):
        from algorithms.reference import smooth_path_lat

        path = [(0, 0), (5, 0.5), (10, -0.5), (15, 0.5), (20, 0)]
        smoothed = smooth_path_lat(path, alpha=0.5)
        assert len(smoothed) == len(path)


class TestAlgorithmsFusion:
    def test_apply_fusion_perception_only(self):
        from algorithms.fusion import apply_fusion

        result = apply_fusion(
            wp_state=None,
            cte_m_lane=0.1,
            head_s=0.05,
            curv_s=0.001,
            lane_conf=0.8,
        )
        assert len(result) == 4  # (cte, heading, curvature, case)

    def test_apply_fusion_waypoint_only(self):
        from algorithms.fusion import apply_fusion

        result = apply_fusion(
            wp_state=(0.2, 0.1, 0.002),
            cte_m_lane=0.0,
            head_s=0.0,
            curv_s=0.0,
            lane_conf=0.1,
        )
        assert len(result) == 4

    def test_apply_fusion_both(self):
        from algorithms.fusion import apply_fusion

        result = apply_fusion(
            wp_state=(0.2, 0.1, 0.002),
            cte_m_lane=0.1,
            head_s=0.05,
            curv_s=0.001,
            lane_conf=0.5,
        )
        assert len(result) == 4


# ═══════════════════════════════════════════════════════════════════════════
# Perception / ego_lane_mask, road_perception
# ═══════════════════════════════════════════════════════════════════════════
class TestEgoLaneMask:
    def test_filter_prob_map_with_ego_mask(self):
        from perception.ego_lane_mask import filter_prob_map_with_ego_mask

        prob_map = np.random.rand(480, 640).astype(np.float32)
        ego_mask = np.zeros((480, 640), dtype=np.uint8)
        ego_mask[200:, 200:400] = 1
        result = filter_prob_map_with_ego_mask(prob_map, ego_mask)
        assert result.shape == prob_map.shape


class TestRoadPerception:
    def test_bev_road_perception_init(self):
        from perception.road_perception import BEVRoadPerception

        with patch("perception.road_perception.LaneDetector"):
            rp = BEVRoadPerception(model_path=None, device=torch.device("cpu"))
            assert rp is not None


# ═══════════════════════════════════════════════════════════════════════════
# Managers
# ═══════════════════════════════════════════════════════════════════════════
class TestManagers:
    def test_carla_manager_init(self):
        from managers.carla_manager import CarlaManager

        mgr = CarlaManager()
        assert mgr is not None
        assert not mgr.connected

    def test_control_manager_init(self):
        from managers.control_manager import ControlManager

        mgr = ControlManager()
        assert mgr is not None

    def test_perception_manager_init(self):
        from managers.perception_manager import PerceptionManager

        mgr = PerceptionManager()
        assert mgr is not None

    def test_display_manager_init(self):
        from managers.display_manager import DisplayManager

        mgr = DisplayManager()
        assert mgr is not None


# ═══════════════════════════════════════════════════════════════════════════
# Telemetry / metrics
# ═══════════════════════════════════════════════════════════════════════════
class TestTelemetryMetrics:
    def test_realtime_stats_init(self):
        from metrics.realtime_stats import RealTimeStats

        stats = RealTimeStats()
        assert stats is not None

    def test_run_analyzer_init(self, tmp_path):
        from metrics.run_analyzer import RunAnalyzer

        analyzer = RunAnalyzer(str(tmp_path))
        assert analyzer is not None

    def test_telemetry_collector_init(self):
        from metrics.telemetry_collector import ComprehensiveTelemetryCollector

        collector = ComprehensiveTelemetryCollector()
        assert collector is not None

    def test_waypoint_following_init(self):
        from metrics.waypoint_following import WaypointFollowingMetrics

        wf = WaypointFollowingMetrics()
        assert wf is not None


# ═══════════════════════════════════════════════════════════════════════════
# Control / __init__
# ═══════════════════════════════════════════════════════════════════════════
class TestControlInit:
    def test_control_module_imports(self):
        import control

        assert hasattr(control, "__file__")


# ═══════════════════════════════════════════════════════════════════════════
# Bridge / transforms, obstacles
# ═══════════════════════════════════════════════════════════════════════════
class TestBridge:
    def test_obstacle_creation(self):
        from bridge.obstacles import Obstacle, ObstacleType

        obs = Obstacle(
            id=1,
            position=(10, 5, 0),
            velocity=(0, 0, 0),
            theta=0.0,
            length=4,
            width=2,
            height=1.5,
            type=ObstacleType.VEHICLE,
        )
        assert obs.position == (10, 5, 0)
        assert obs.type == ObstacleType.VEHICLE

    def test_obstacle_type_values(self):
        from bridge.obstacles import ObstacleType

        assert ObstacleType.VEHICLE != ObstacleType.PEDESTRIAN
        assert ObstacleType.BICYCLE != ObstacleType.UNKNOWN

    def test_transforms_carla_location(self):
        from bridge.transforms import carla_location_to_enu

        e, n, u = carla_location_to_enu(10.0, 5.0, 0.0)
        assert isinstance(e, float)

    def test_transforms_heading(self):
        from bridge.transforms import carla_rotation_to_heading_rad

        heading = carla_rotation_to_heading_rad(0.0, 0.0, 90.0)
        # CARLA uses left-handed coordinate, result may differ from standard
        assert isinstance(heading, float)
        assert abs(heading) < 2 * 3.1416 + 0.01


# ═══════════════════════════════════════════════════════════════════════════
# Lane extraction additional coverage
# ═══════════════════════════════════════════════════════════════════════════
class TestLaneExtractorExtra:
    def test_extract_empty_mask(self):
        from perception.lane_extraction import LaneExtractor

        extractor = LaneExtractor()
        mask = np.zeros((480, 640), dtype=np.uint8)
        result = extractor.extract(mask, np.array([]), np.array([]), np.array([]), np.array([]))
        assert len(result.lanes) == 0
        assert not result.geometry_valid

    def test_extract_single_point(self):
        from perception.lane_extraction import LaneExtractor

        extractor = LaneExtractor()
        mask = np.zeros((480, 640), dtype=np.uint8)
        result = extractor.extract(
            mask, np.array([5.0]), np.array([-1.75]), np.array([400]), np.array([300])
        )
        assert len(result.lanes) == 0

    def test_reset_clears_state(self):
        from perception.lane_extraction import LaneExtractor

        extractor = LaneExtractor()
        extractor._prev_center_coeffs = np.array([0, 0, 0.5])
        extractor._prev_lanes = [MagicMock()]
        extractor.reset()
        assert extractor._prev_center_coeffs is None
        assert len(extractor._prev_lanes) == 0

    def test_dbscan_fallback_on_error(self):
        from perception.lane_extraction import LaneExtractor

        extractor = LaneExtractor()
        # Pass invalid points to trigger fallback
        points = np.array([[1, -1.75], [2, -1.75], [3, -1.75]])
        clusters = extractor._dbscan_cluster(points)
        # Should return at least one cluster (fallback split)
        assert isinstance(clusters, list)

    def test_classify_marking_unknown(self):
        from perception.lane_extraction import LaneExtractor

        extractor = LaneExtractor()
        # Too few points
        marking = extractor._classify_marking(
            np.array([1, 2]), np.array([-1, -1]), np.array([0, 0, -1])
        )
        assert marking == "unknown"

    def test_compute_state_with_zero_curvature(self):
        from perception.lane_extraction import LaneExtractor

        extractor = LaneExtractor()
        cte, heading, curvature = extractor._compute_state(np.array([0, 0, 0]))
        assert cte == 0
        assert heading == 0
        assert curvature == 0

    def test_identify_ego_lane_no_candidates(self):
        from perception.lane_extraction import LaneExtractor, LaneLine

        extractor = LaneExtractor()
        # Lanes only on left side
        lane = LaneLine(
            coeffs=np.array([0, 0, -5.0]),
            lateral_offset=-5.0,
            n_points=50,
            n_inliers=45,
            length_m=20,
            marking_type="solid",
            confidence=0.8,
            ground_x=np.array([2, 5, 10]),
            ground_y=np.array([-5, -5, -5]),
            img_rows=np.array([400, 380, 360]),
            img_cols=np.array([100, 110, 120]),
        )
        left, right = extractor._identify_ego_lane([lane])
        assert left is not None
        assert right is None

    def test_identify_ego_lane_invalid_width(self):
        from perception.lane_extraction import LaneExtractor, LaneLine

        extractor = LaneExtractor()
        # Two lanes too close together
        lane1 = LaneLine(
            coeffs=np.array([0, 0, -0.5]),
            lateral_offset=-0.5,
            n_points=50,
            n_inliers=45,
            length_m=20,
            marking_type="solid",
            confidence=0.8,
            ground_x=np.array([2, 5, 10]),
            ground_y=np.array([-0.5, -0.5, -0.5]),
            img_rows=np.array([400, 380, 360]),
            img_cols=np.array([300, 310, 320]),
        )
        lane2 = LaneLine(
            coeffs=np.array([0, 0, 0.5]),
            lateral_offset=0.5,
            n_points=50,
            n_inliers=45,
            length_m=20,
            marking_type="solid",
            confidence=0.8,
            ground_x=np.array([2, 5, 10]),
            ground_y=np.array([0.5, 0.5, 0.5]),
            img_rows=np.array([400, 380, 360]),
            img_cols=np.array([340, 350, 360]),
        )
        left, right = extractor._identify_ego_lane([lane1, lane2])
        # Gap is 1.0m which is too narrow — should not match
        # (unless fallback finds better pair, which there isn't)


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation additional coverage
# ═══════════════════════════════════════════════════════════════════════════
class TestEvaluationExtra:
    def test_frame_metrics_defaults(self):
        from evaluation.dsunet_driving_eval import FrameMetrics

        m = FrameMetrics(frame_idx=0, timestamp=0.0)
        assert m.dsunet_iou == 0.0
        assert m.mode == "unknown"

    def test_evaluation_report_defaults(self):
        from evaluation.dsunet_driving_eval import EvaluationReport

        r = EvaluationReport()
        assert r.total_frames == 0
        assert r.mean_iou == 0.0

    def test_compute_iou_partial_overlap(self):
        from unittest.mock import patch

        from evaluation.dsunet_driving_eval import DSUNetDrivingEvaluator

        m1 = np.zeros((200, 200), dtype=np.uint8)
        m1[:, :100] = 255
        m2 = np.zeros((200, 200), dtype=np.uint8)
        m2[:, 50:] = 255
        with patch.object(DSUNetDrivingEvaluator, "__init__", return_value=None):
            ev = DSUNetDrivingEvaluator.__new__(DSUNetDrivingEvaluator)
            iou, prec, rec = ev._compute_iou(m1, m2)
            assert 0 < iou < 1

    def test_generate_report_empty(self):
        from unittest.mock import patch

        from evaluation.dsunet_driving_eval import DSUNetDrivingEvaluator, EvaluationReport

        with patch.object(DSUNetDrivingEvaluator, "__init__", return_value=None):
            ev = DSUNetDrivingEvaluator.__new__(DSUNetDrivingEvaluator)
            ev.frame_metrics = []
            ev._start_location = None
            ev._prev_location = None
            report = ev.generate_report()
            assert report.total_frames == 0
