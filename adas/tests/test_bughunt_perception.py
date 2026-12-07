"""Bug-hunt reproducing tests for Perception, CARLA Bridge, Live Link & ROS-Viz.

Each test asserts the expected safe/correct behavior for a concrete bug found
during static & dynamic audit of:
- adas/carla_bridge/sensor_only.py
- adas/perception/pointpillars.py
- adas/perception/bev_fusion.py
- adas/ros/scene3d.py
- adas/ros/live_node.py
"""

from __future__ import annotations

import ast
import math
import tempfile
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from adas.carla_bridge import sensor_only as so
from adas.carla_bridge.run_carla import LoopConfig
from adas.carla_bridge.sensors import SensorFrame
from adas.perception.bev_fusion import FREE, OCC, BevGrid
from adas.road import tracks
from adas.ros import scene3d
from adas.sim.pipeline import StackConfig, StackSetup
from adas.sim.runner import RunLog


def _load_live_node_pure():
    """Compile ROS-free helpers (including _quat_m, pack, play) from adas/ros/live_node.py."""
    src = (Path(__file__).resolve().parents[1] / "ros" / "live_node.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep = [
        n
        for n in tree.body
        if isinstance(n, (ast.Import, ast.FunctionDef, ast.Assign))
        and (getattr(n, "lineno", 0) < 140 or getattr(n, "name", "") == "play")
    ]
    ns: dict = {}
    exec(compile(ast.Module(keep, []), "live_node_pure", "exec"), ns)
    return ns


def _make_drive_args(
    seconds: float = 0.15,
    path_len: float = 200.0,
    gnss_x: float = 10.0,
    imu_seq: list[tuple[float, float]] | None = None,
    lidar_pts: np.ndarray | None = None,
):
    path = tracks.straight(path_len)
    stack_cfg = StackConfig()
    setup = StackSetup(path=path, v0=10.0, v_set=10.0)
    cfg = LoopConfig(seconds=seconds, dt=0.05, seed=0, stack=stack_cfg)
    run_log = RunLog("bughunt", 0, cfg.dt)
    frame_idx = [0]

    class FakeWorldObj:
        def tick(self):
            frame_idx[0] += 1

        def get_snapshot(self):
            return SimpleNamespace(frame=frame_idx[0])

    class FakeSess:
        world = FakeWorldObj()
        max_steer_deg = 30.0
        collided = False

        def apply_control(self, _c):
            pass

        def set_lights(self, *_a):
            pass

        def steer_angle_rad(self):
            return 0.0

    class FakeWorld:
        v0 = 10.0
        signs = ()

        def log_vru(self, _s):
            pass

        def brake_lead(self, *_a):
            pass

        def step_vru(self, _s):
            pass

    class FakeRig:
        def imu(self, f):
            if imu_seq is not None and f < len(imu_seq):
                return imu_seq[f]
            return (0.0, 0.0)

        def gnss_xy(self, _f):
            return np.array([gnss_x, 0.0])

        def wheel_speed_true(self):
            return 20.0

        def radar(self, _f):
            return np.zeros((0, 4), np.float32)

        def take(self, _f):
            pts = lidar_pts if lidar_pts is not None else np.zeros((0, 4), np.float32)
            eye = np.eye(4)
            return SensorFrame(np.zeros((32, 32, 3), np.uint8), pts, eye, eye, math.nan)

    class FakeOracle:
        session = FakeSess()
        collided = False

        def lateral(self, s_hint):
            from adas.control.common import make_lateral_input
            from adas.vehicle.plant import PlantState

            ps = PlantState(gnss_x, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 0.0)
            return SimpleNamespace(truth=ps), make_lateral_input(ps, path, stack_cfg.p, s_hint)

        def actors(self, _s):
            return ()

    return (
        FakeSess(),
        FakeWorld(),
        path,
        setup,
        stack_cfg,
        cfg,
        run_log,
        FakeRig(),
        None,
        FakeOracle(),
        {},
    )


# --------------------------------------------------------------------------- P0 Critical


def test_pointpillars_voxelize_float32_upper_bound_no_oob_crash():
    """P0: float32 point strictly < PC_RANGE upper bound must not produce index y_l=496 / x_l=432."""
    torch = pytest.importorskip("torch")
    from adas.perception.pointpillars import PointPillars, voxelize

    pts = torch.tensor([[69.119995, 39.679996, 0.0, 1.0]], dtype=torch.float32)
    _, coors, _ = voxelize(pts)
    net = PointPillars().eval()
    assert int(coors[:, 0].max()) < net.pillar_encoder.x_l
    assert int(coors[:, 1].max()) < net.pillar_encoder.y_l
    with torch.no_grad():
        out = net([pts])
    assert len(out) == 1


def test_carla_to_kitti_pts_handles_3col_and_empty_scan():
    """P0: carla_to_kitti_pts must accept (N, 3) scans without intensity and empty scans."""
    from adas.perception.pointpillars import GROUND_SHIFT, carla_to_kitti_pts

    scan3 = np.array([[10.0, 2.0, -1.0], [20.0, -3.0, 0.0]], dtype=np.float32)
    out = carla_to_kitti_pts(scan3)
    assert out.shape == (2, 4)
    assert np.allclose(out[:, 1], [-2.0, 3.0])
    assert np.allclose(out[:, 2], [-1.0 + GROUND_SHIFT, GROUND_SHIFT])
    assert np.allclose(out[:, 3], 0.0)

    empty3 = carla_to_kitti_pts(np.zeros((0, 3), dtype=np.float32))
    assert empty3.shape == (0, 4)


def test_live_node_quat_m_4x4_se3_negative_trace_unit_quaternion():
    """P0: _quat_m on 4x4 SE(3) matrix with trace<=0 and m[2,2]<1 must not index m[3,3] / translation."""
    ns = _load_live_node_pure()
    _quat_m = ns["_quat_m"]

    yaw = math.radians(150.0)
    pitch = math.radians(1.0)
    c, s = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    R = np.array(
        [
            [c * cp, -s, c * sp],
            [s * cp, c, s * sp],
            [-sp, 0.0, cp],
        ]
    )
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = [100.0, -50.0, 2.0]

    q = _quat_m(m)
    q_3x3 = _quat_m(R)
    assert math.isclose(math.sqrt(sum(v * v for v in q)), 1.0, rel_tol=1e-6)
    assert np.allclose(q, q_3x3, atol=1e-6)


# --------------------------------------------------------------------------- P1 High


def test_bev_grid_update_clips_straddling_boxes_instead_of_dropping():
    """P1: BevGrid.update must clamp straddling boxes to grid bounds instead of dropping them."""
    for box in (
        np.array([[69.0, 0.0, 1.0, 4.5, 1.8, 1.5, 0.0]]),  # straddles x_max=70
        np.array([[-9.0, 0.0, 1.0, 4.5, 1.8, 1.5, 0.0]]),  # straddles x_min=-10
        np.array([[20.0, 19.5, 1.0, 4.5, 1.8, 1.5, 0.0]]),  # straddles +y_half=20
    ):
        g = BevGrid()
        st = g.update(np.zeros((0, 3)), 0.0, boxes=box)
        assert (st == OCC).sum() > 0


def test_sensor_only_drive_shuts_down_thread_pool_before_return():
    """P1: drive() must join/shutdown its ThreadPoolExecutor before returning (even on path_end)."""
    finished_before_return = threading.Event()

    class SlowLloc:
        def localize(self, _scan, _pose, sigma_hint=1.0):
            time.sleep(0.15)
            finished_before_return.set()
            return SimpleNamespace(ok=False, rmse=math.nan)

    # gnss_x=15.0 -> tick 1 initializes EKF (s=15.0); tick 2 moves to s=16.0, submits async_loc, hits path_end
    args = _make_drive_args(seconds=0.3, path_len=20.0, gnss_x=15.0)
    reason, _ = so.drive(*args, opts=so.SoOptions(async_loc=True, parallel=True), lloc=SlowLloc())
    assert reason == "path_end"
    assert finished_before_return.is_set(), "worker future still running after drive() returned"
    assert not any(t.name.startswith("perc") for t in threading.enumerate()), (
        "perc worker thread leaked"
    )


def test_sensor_only_drive_parallel_uses_deskewed_lidar():
    """P1: opts.parallel=True + opts.deskew=True must run _detect on the deskewed scan, matching parallel=False."""
    g_ang = np.linspace(-0.15, 1.0, 80)
    ground = np.column_stack(
        [10.0 * np.cos(g_ang), 10.0 * np.sin(g_ang), np.full(80, -2.0), np.full(80, 0.5)]
    )
    obs = np.tile([20.0, -2.0, -1.0, 0.5], (10, 1))
    pts = np.vstack([obs, ground]).astype(np.float32)

    _, st_seq = so.drive(
        *_make_drive_args(seconds=0.15, lidar_pts=pts),
        opts=so.SoOptions(deskew=True, parallel=False),
    )
    _, st_par = so.drive(
        *_make_drive_args(seconds=0.15, lidar_pts=pts),
        opts=so.SoOptions(deskew=True, parallel=True),
    )
    assert st_seq.extra["clusters"] and st_par.extra["clusters"] == st_seq.extra["clusters"]


def test_pose_ekf_and_drive_reject_nan_measurements_without_poisoning():
    """P1: NaN GNSS, LiDAR pose, lane, speed, or IMU samples must be rejected rather than poisoning PoseEkf."""
    ekf = so.PoseEkf(1.0, 2.0, 0.1, 5.0, so.EkfConfig(robust=True))
    ekf.update_gnss(np.array([math.nan, 0.0]))
    assert np.all(np.isfinite(ekf.x)) and ekf.n_update["rej"] == 1

    assert ekf.update_pose(math.nan, 0.0, 0.0) is False
    assert np.all(np.isfinite(ekf.x))

    ekf.update_speed(math.nan)
    assert np.all(np.isfinite(ekf.x))

    ekf.update_lane(math.nan, 0.0, tracks.straight(100.0), 1.0)
    assert np.all(np.isfinite(ekf.x))

    _, st = so.drive(
        *_make_drive_args(
            seconds=0.2, imu_seq=[(0.0, 0.0), (0.0, 0.0), (math.nan, 0.0), (0.0, 0.0)]
        )
    )
    assert np.all(np.isfinite(st.ekf.x))


def test_ground_level_and_bev_grid_handle_nan_points_cleanly():
    """P1: sparse scans or radar frames containing NaNs must not return NaN ground_z or emit cast warnings."""
    pts = np.array(
        [
            [1.0, 0.0, 0.0],
            [15.0, 0.0, 0.5],
            [15.2, 0.0, 1.0],
            [15.0, 0.2, 0.8],
            [15.2, 0.2, 1.2],
            [2.0, 0.0, math.nan],
        ]
    )
    gz = so.ground_level(pts)
    assert math.isfinite(gz)
    assert len(so.lidar_objects(pts, gz)) == 1

    pts_bev = np.array(
        [
            [5.0, 0.12, 0.0],
            [25.0, 0.61, 0.0],
            [math.nan, math.nan, 1.0],
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        st = BevGrid().update(pts_bev, 0.0, radar=np.array([[math.nan, 0.0]]))
    assert st[int((10.0 + 10.0) / 0.5), int((0.0 + 20.0) / 0.5)] == FREE


# --------------------------------------------------------------------------- P2 Medium


def test_radar_measurements_and_lane_change_table_handle_nan():
    """P2: NaN radar velocity must not poison ObjectTracker; LaneChangeTable.at(nan) must not raise ValueError."""
    path = tracks.straight(100.0)
    cl = [so.Cluster(20.0, 0.0, 24.5, 1.9, 1.5, 20)]
    radar = np.array([[20.5, 0.0, math.nan]])
    meas = so.corridor_measurements(cl, radar, (0.0, 0.0, 0.0), path, 0.0, v_ego=10.0)
    assert meas[0][5] is None or math.isfinite(meas[0][5])

    far_det = np.array([[math.nan, 0.0, 0.0, 45.0], [-2.0, 0.01, 0.0, 45.5]], dtype=np.float32)
    far_meas = so.radar_far_measurements(far_det, [], (0.0, 0.0, 0.0), path, 0.0, v_ego=10.0)
    assert all(m[5] is None or math.isfinite(m[5]) for m in far_meas)

    table = so.LaneChangeTable(2.0, [(False, False), (True, True)])
    assert table.at(math.nan) == (True, True)


def test_scene3d_parse_objects_nonnumeric_id_does_not_drop_id0():
    """P2: non-numeric object id falling back to idx must not collide with and drop id=0."""
    h = {
        "ai_objects": [
            {"id": "abc", "x": 10.0, "y": 0.0, "cls": "vehicle"},
            {"id": 0, "x": 15.0, "y": 1.0, "cls": "vehicle"},
        ],
    }
    specs, _ = scene3d.ai_specs(h, (0.0, 0.0, 0.0, 0.0), scene3d.ObjectTracker())
    labels = [s for s in specs if s["ns"] == "ai_label"]
    assert len(labels) == 2


def test_live_node_play_handles_none_timestamp():
    """P2: live_node.play must tolerate recorded headers where 't' is None without TypeError."""
    ns = _load_live_node_pure()
    with tempfile.NamedTemporaryFile("wb", delete=False) as tf:
        tf.write(ns["pack"]({"seq": 0, "t": None, "ego": [0.0, 0.0, 0.0, 0.0]}, []))
        rec_path = tf.name

    class FakeNode:
        received = 0

        def publish(self, _h, _b):
            pass

    node = FakeNode()
    ns["play"](node, rec_path)
    assert node.received == 1
