"""TDD tests for AI perception 2D->3D projection, backend fallback, and multi-object tracker."""
from __future__ import annotations

import numpy as np
import pytest

from adas.perception.ai_detector import (
    AIDetector,
    AIDetectorConfig,
    Detection2D,
    ObjClass,
    PerceivedObj3D,
    _default_detector,
    detect_frame,
    project_box_to_ground,
)
from adas.perception.tracker import TrackerState, tracker_step
from adas.viz.camera_math import intrinsics, world_to_optical


def _cam_pose(x: float = 0.0, y: float = 0.0, z: float = 1.5) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, 3] = [x, y, z]
    return T


def _project_pt(
    pt_w: tuple[float, float, float], K: np.ndarray, cam_to_world: np.ndarray
) -> tuple[float, float]:
    opt = world_to_optical(np.array([pt_w]), cam_to_world)[0]
    uv = K @ opt
    return float(uv[0] / uv[2]), float(uv[1] / uv[2])


def test_project_box_to_ground_accuracy() -> None:
    K = intrinsics(640, 480, 90.0)
    T = _cam_pose(0.0, 0.0, 1.5)
    target = (15.0, -2.0, 0.0)
    u, v = _project_pt(target, K, T)
    box = (u - 20.0, v - 40.0, u + 20.0, v)
    pt = project_box_to_ground(box, K, T, ground_z=0.0)
    assert pt is not None
    assert pt[0] == pytest.approx(15.0, abs=1e-4)
    assert pt[1] == pytest.approx(-2.0, abs=1e-4)
    assert pt[2] == pytest.approx(0.0, abs=1e-4)


def test_project_box_to_ground_lidar_fusion() -> None:
    K = intrinsics(640, 480, 90.0)
    T = _cam_pose(0.0, 0.0, 1.5)
    # Box bottom-center would hit ground at ~30m, but LiDAR points inside box are at x=12m
    u, v = _project_pt((30.0, 1.0, 0.0), K, T)
    box = (u - 30.0, v - 60.0, u + 30.0, v)
    lidar_pts = np.array([
        [12.0, 0.3, 1.2],
        [12.2, 0.4, 1.3],
        [11.8, 0.2, 1.1],
        [50.0, 20.0, 1.0],  # outside box
    ])
    pt = project_box_to_ground(box, K, T, ground_z=0.0, lidar_pts=lidar_pts)
    assert pt is not None
    assert pt[0] == pytest.approx(12.0, abs=0.2)


def test_project_box_rejects_above_horizon_and_out_of_range() -> None:
    K = intrinsics(640, 480, 90.0)
    T = _cam_pose(0.0, 0.0, 1.5)
    # Above horizon (v1 < cy = 240): ray points upward, never hits ground_z=0.0
    assert project_box_to_ground((300.0, 100.0, 340.0, 200.0), K, T, ground_z=0.0) is None
    # Very close to horizon -> > 80m range
    u, v = _project_pt((120.0, 0.0, 0.0), K, T)
    assert project_box_to_ground((u - 5.0, v - 10.0, u + 5.0, v), K, T, ground_z=0.0) is None


@pytest.mark.parametrize("backend", ["auto", "onnx", "ultralytics", "stub"])
def test_backend_fallback_to_stub(backend: str) -> None:
    cfg = AIDetectorConfig(backend=backend, model_path="does_not_exist_model.onnx")
    det = AIDetector(cfg)
    assert det.active_backend == "stub"
    K = intrinsics(640, 480, 90.0)
    T = _cam_pose()
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    objs, latency_ms = detect_frame(rgb, K, T, cfg, detector=det)
    assert objs == ()
    assert latency_ms >= 0.0


def test_detect_frame_filters_conf_and_projects() -> None:
    K = intrinsics(640, 480, 90.0)
    T = _cam_pose(0.0, 0.0, 1.5)
    u, v = _project_pt((10.0, 1.5, 0.0), K, T)
    preds = (
        Detection2D(ObjClass.CAR, (u - 25.0, v - 40.0, u + 25.0, v), conf=0.85),
        Detection2D(ObjClass.PEDESTRIAN, (u - 5.0, v - 20.0, u + 5.0, v), conf=0.20),
    )
    cfg = AIDetectorConfig(backend="stub", conf_min=0.35)
    det = AIDetector(cfg, predict_fn=lambda _rgb: preds)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    objs, _ = detect_frame(rgb, K, T, cfg, detector=det)
    assert len(objs) == 1
    assert objs[0].cls == ObjClass.CAR
    assert objs[0].source == "ai_cam"
    assert objs[0].x == pytest.approx(10.0, abs=1e-3)
    assert objs[0].y == pytest.approx(1.5, abs=1e-3)


def test_tracker_id_persistence_and_velocity() -> None:
    state = TrackerState()
    dt = 0.1
    for i in range(5):
        dets = (
            PerceivedObj3D(ObjClass.CAR, 10.0 + 10.0 * i * dt, 0.0, 0.0, 1.9, 4.5, 0.9),
            PerceivedObj3D(ObjClass.PEDESTRIAN, 8.0, -2.0 + 1.5 * i * dt, 0.0, 0.6, 0.6, 0.8),
        )
        state = tracker_step(state, dets, dt=dt)
    assert len(state.tracks) == 2
    by_cls = {t.cls: t for t in state.tracks}
    car = by_cls[ObjClass.CAR]
    ped = by_cls[ObjClass.PEDESTRIAN]
    assert car.hits == 5
    assert ped.hits == 5
    assert car.track_id != ped.track_id
    assert car.vx == pytest.approx(10.0, abs=0.2)
    assert car.vy == pytest.approx(0.0, abs=0.2)
    assert ped.vx == pytest.approx(0.0, abs=0.2)
    assert ped.vy == pytest.approx(1.5, abs=0.2)


def test_tracker_prunes_after_max_missed() -> None:
    state = TrackerState()
    det = (PerceivedObj3D(ObjClass.CAR, 15.0, 0.0, 0.0, 1.9, 4.5, 0.9),)
    state = tracker_step(state, det, dt=0.1, max_missed=2)
    assert len(state.tracks) == 1
    # Missed 1 and 2: still retained
    state = tracker_step(state, (), dt=0.1, max_missed=2)
    assert len(state.tracks) == 1 and state.tracks[0].missed == 1
    state = tracker_step(state, (), dt=0.1, max_missed=2)
    assert len(state.tracks) == 1 and state.tracks[0].missed == 2
    # Missed 3 (> max_missed): pruned
    state = tracker_step(state, (), dt=0.1, max_missed=2)
    assert len(state.tracks) == 0


def test_project_box_rejects_inverted_box() -> None:
    K = intrinsics(640, 480, 90.0)
    T = _cam_pose(0.0, 0.0, 1.5)
    assert project_box_to_ground((320.0, 260.0, 300.0, 300.0), K, T) is None
    assert project_box_to_ground((300.0, 300.0, 320.0, 260.0), K, T) is None
    assert project_box_to_ground((300.0, 260.0, 300.0, 300.0), K, T) is None


def test_traffic_light_color_classification() -> None:
    K = intrinsics(640, 480, 90.0)
    T = _cam_pose(0.0, 0.0, 1.5)
    u, v = _project_pt((12.0, 0.0, 0.0), K, T)
    box = (u - 10.0, v - 30.0, u + 10.0, v)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    # Dark housing is already 0; place bright red lamp in top third of vertical box
    iv0, iv1 = int(v - 26), int(v - 20)
    iu0, iu1 = int(u - 3), int(u + 3)
    rgb[iv0:iv1, iu0:iu1] = [255, 20, 20]

    cfg = AIDetectorConfig(backend="stub")
    det = AIDetector(cfg)
    d2d = det._make_detection(ObjClass.TRAFFIC_LIGHT, box, 0.9, rgb)
    assert d2d.light_color == "RED"

    det_fn = AIDetector(cfg, predict_fn=lambda _img: (Detection2D(ObjClass.TRAFFIC_LIGHT, box, 0.9),))
    objs, _ = detect_frame(rgb, K, T, cfg, detector=det_fn)
    assert len(objs) == 1
    assert objs[0].light_color == "RED"


def test_default_detector_built_once() -> None:
    cfg = AIDetectorConfig(backend="stub")
    K = intrinsics(640, 480, 90.0)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    before = _default_detector.cache_info().misses
    detect_frame(rgb, K, _cam_pose(), cfg)
    detect_frame(rgb, K, _cam_pose(), cfg)
    assert _default_detector.cache_info().misses <= before + 1
    assert _default_detector(cfg) is _default_detector(cfg)


def test_lidar_once_matches_per_box() -> None:
    K = intrinsics(640, 480, 90.0)
    T = _cam_pose()
    u, v = _project_pt((10.0, 1.5, 0.0), K, T)
    boxes = [(u - 25.0, v - 40.0, u + 25.0, v), (u + 60.0, v - 30.0, u + 100.0, v)]
    lidar = np.array([[12.0, 0.3, 1.2], [12.2, 0.4, 1.3], [11.8, 0.2, 1.1]])
    cfg = AIDetectorConfig(backend="stub", conf_min=0.1)
    preds = tuple(Detection2D(ObjClass.CAR, b, conf=0.9) for b in boxes)
    det = AIDetector(cfg, predict_fn=lambda _rgb: preds)
    objs, _ = detect_frame(np.zeros((480, 640, 3), dtype=np.uint8), K, T, cfg, lidar, det)
    expect = [project_box_to_ground(b, K, T, cfg.ground_z, lidar, cfg.max_range_m) for b in boxes]
    expect = [e for e in expect if e is not None]
    assert len(objs) == len(expect) >= 1
    for o, e in zip(objs, expect):
        assert (o.x, o.y, o.z) == pytest.approx(e)


class _Meta:
    name = "images"
    shape = [1, 3, 32, 64]


class _Sess:
    def __init__(self, out):
        self.out, self.seen = out, None

    def get_inputs(self):
        return [_Meta()]

    def run(self, _, feed):
        self.seen = feed["images"].shape
        return [self.out]


def _onnx_det(out):
    det = AIDetector(AIDetectorConfig(backend="stub"))
    det._model, det.active_backend = _Sess(out), "onnx"
    return det


def test_onnx_resizes_input_and_rescales_boxes_and_drops_unmapped() -> None:
    out = np.array([[8, 4, 16, 8, 0.9, 2], [1, 1, 2, 2, 0.9, 63]], dtype=np.float32)
    det = _onnx_det(out)
    res = det.detect(np.zeros((64, 128, 3), np.uint8))
    assert det._model.seen == (1, 3, 32, 64)
    assert len(res) == 1 and res[0].cls == ObjClass.CAR
    assert res[0].box_px == (16.0, 8.0, 32.0, 16.0)


def test_onnx_wrong_output_shape_raises() -> None:
    with pytest.raises(ValueError, match="shape"):
        _onnx_det(np.zeros((3, 7), np.float32)).detect(np.zeros((32, 64, 3), np.uint8))
