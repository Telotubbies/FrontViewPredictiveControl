"""Config R (--sensor-only): leak guard, noise models, EKF, LiDAR/radar objects, light filter."""
import inspect
import math

import numpy as np
import pytest

from adas.carla_bridge import sensor_only as so
from adas.core.types import ObjectKind
from adas.planning.signals import LightColor
from adas.road.path import Path

PATH = Path.from_curvature(lambda s: 0.0, 400.0)


# ---------------------------------------------------------------- R0 leak guard
class _Sess:
    vehicle = object()
    map = object()
    collided = True
    max_steer_deg = 70.0

    def apply_control(self, c):
        return c


def test_loop_session_blocks_truth_but_allows_actuation():
    ls = so.LoopSession(_Sess())
    assert ls.apply_control(1) == 1
    for name in ("vehicle", "map", "collided", "world_truth"):
        with pytest.raises(so.TruthLeakError):
            getattr(ls, name)


def test_guarded_world_blocks_obs_and_actor_lists():
    class W:
        v0, signs = 0.0, ()

        def brake_lead(self, *a):
            return "ok"
    gw = so.GuardedWorld(W())
    assert gw.brake_lead(1) == "ok" and gw.signs == ()
    with pytest.raises(so.TruthLeakError):
        gw.obs(0.0, 0, None, None)
    for name in ("_truth", "_all_actors", "_solid_lines", "session"):
        with pytest.raises(so.TruthLeakError):
            getattr(gw, name)


def test_forbidden_truth_placeholder_raises_on_any_use():
    f = so.ForbiddenTruth("x")
    for use in (lambda: f.e_y, lambda: float(f), lambda: len(f), lambda: f[0], lambda: f()):
        with pytest.raises(so.TruthLeakError):
            use()


def test_drive_source_has_no_truth_calls():
    """The loop function may not name a truth reader; truth goes through TruthOracle only."""
    src = inspect.getsource(so.drive)
    metrics_part = src.split("# ---- metrics only")[0]
    for bad in ("get_actors", "get_transform", "get_velocity", "get_waypoint", "get_state",
                "read_ego", "world.obs(", "get_acceleration", "_all_actors", "semantic"):
        assert bad not in metrics_part, bad
    assert "oracle." in src.split("# ---- metrics only")[1]


def test_sensor_rig_take_does_not_read_vehicle_pose():
    assert "get_transform" not in inspect.getsource(so.SensorOnlyRig.take)


# ------------------------------------------------------------------ noise models
def test_gnss_noise_statistics_and_rate():
    n = so.SensorNoise()
    g = so.Gnss(n, 0.05, np.random.default_rng(1))
    errs, fresh = [], 0
    for _ in range(4000):
        z, new = g.fix(0.0, 0.0)
        fresh += new
        errs.append(z)
    e = np.array(errs)
    assert fresh == 2000                                     # 10 Hz at 20 Hz ticks
    assert 1.0 < e.std() < 2.6                               # white 1.5 + bias 1.0
    assert abs(e.mean()) < 1.5


def test_wheel_speed_quantised_and_scaled():
    w = so.WheelSpeed(so.SensorNoise(), np.random.default_rng(0))
    v = w.read(10.0)
    assert abs(v - 10.0) < 0.2 and abs(v / 0.02 - round(v / 0.02)) < 1e-6


# ------------------------------------------------------------------------- EKF
def test_ekf_lane_update_pulls_lateral_to_camera():
    ekf = so.PoseEkf(50.0, 2.0, 0.0, 10.0)          # 2 m right of the straight path (y right)
    for _ in range(40):
        ekf.predict(0.0, 0.0, 0.05)
        ekf.update_speed(10.0)
        ekf.update_lane(0.5, 0.0, PATH, 50.0)       # camera says 0.5 m right of centre
    assert abs(ekf.x[1] - 0.5) < 0.2


def test_ekf_gnss_bounds_longitudinal_drift():
    ekf = so.PoseEkf(0.0, 0.0, 0.0, 10.0)
    rng = np.random.default_rng(3)
    for k in range(400):                              # wheel scale error 2 %, gnss fixes
        ekf.predict(0.0, 0.0, 0.05)
        ekf.update_speed(10.2)
        if k % 2 == 0:
            ekf.update_gnss(np.array([ekf.x[0] * 0 + 10.0 * 0.05 * (k + 1), 0.0])
                            + rng.normal(0, 1.5, 2))
    assert abs(ekf.x[0] - 10.0 * 0.05 * 400) < 6.0


def test_ekf_rejects_gnss_outlier():
    ekf = so.PoseEkf(0.0, 0.0, 0.0, 0.0)
    ekf.update_gnss(np.array([80.0, 80.0]))
    assert ekf.n_update["rej"] == 1 and abs(ekf.x[0]) < 1.0


# ------------------------------------------------------------ LiDAR / radar objects
def _box(x0, x1, y0, y1, z0, z1, n=400, seed=0):
    r = np.random.default_rng(seed)
    return np.c_[r.uniform(x0, x1, n), r.uniform(y0, y1, n), r.uniform(z0, z1, n)]


def test_lidar_cluster_finds_car_and_drops_curb_and_wall():
    car = _box(20, 24.5, -0.9, 0.9, 0.3, 1.5)
    curb = _box(5, 40, 2.9, 3.0, 0.0, 0.15, seed=1)
    wall = _box(10, 60, 2.5, 2.7, 0.3, 3.0, seed=2)       # 50 m long
    ground = _box(2, 60, -3, 3, -0.02, 0.02, n=3000, seed=3)
    cl = so.lidar_objects(np.vstack([car, curb, wall, ground]), 0.0)
    assert len(cl) == 1
    assert 19.5 < cl[0].x < 21 and 1.5 < cl[0].width < 2.0


def test_pedestrian_cluster_is_classified_pedestrian():
    ped = _box(15, 15.4, 0.0, 0.4, 0.2, 1.7, n=120)
    cl = so.lidar_objects(ped, 0.0)
    m = so.corridor_measurements(cl, np.zeros((0, 3)), (0.0, 0.0, 0.0), PATH, 0.0, 0.0)
    assert len(m) == 1 and m[0][4] is ObjectKind.PEDESTRIAN


def test_radar_gives_absolute_speed():
    cl = so.lidar_objects(_box(30, 34.5, -0.9, 0.9, 0.3, 1.5), 0.0)
    det = so.radar_xyv(np.array([[-2.0, 0.0, 0.0, 30.5]], dtype=np.float32))   # closing 2 m/s
    m = so.corridor_measurements(cl, det, (0.0, 0.0, 0.0), PATH, 0.0, v_ego=10.0)
    assert m[0][5] == pytest.approx(8.0)                  # lead drives 8 m/s


def test_tracker_confirms_and_estimates_speed():
    tr = so.ObjectTracker(0.05)
    out = ()
    for k in range(30):
        s = 40.0 + 8.0 * 0.05 * k
        out = tr.update([(s, 0.1, 4.5, 1.9, ObjectKind.VEHICLE, None)])
    assert len(out) == 1 and out[0].v == pytest.approx(8.0, abs=1.0)
    assert out[0].track_id == 1


# ------------------------------------------------------------------------ lights
def test_light_filter_red_immediate_green_needs_three():
    f = so.LightFilter()
    G, R, U = LightColor.GREEN, LightColor.RED, LightColor.UNKNOWN
    assert f.step(R) is R
    assert f.step(G) is R and f.step(G) is R and f.step(G) is G
    assert f.step(R) is R
    for _ in range(10):
        assert f.step(U) is R                         # holds, then unknown
    assert f.step(U) is U


def test_light_head_projects_in_front_of_camera():
    from adas.perception.light_cam import head_box
    from adas.viz.camera_math import intrinsics
    c2w = so.cam_to_world_from_pose(0.0, 0.0, 0.0, 0.0, 1.5, 1.6)
    box = head_box(so.head_corners(np.array([30.0, 0.0, 5.0])), c2w, intrinsics(1280, 720, 90.0),
                   1280, 720)
    assert box is not None and 560 < (box[0] + box[2]) / 2 < 720 and (box[1] + box[3]) / 2 < 360


def test_sensor_only_flag_defaults_off():
    from adas.carla_bridge.run_carla import LoopConfig, parse_args
    assert LoopConfig().sensor_only is False and parse_args([]).sensor_only is False
    assert parse_args(["--sensor-only"]).sensor_only is True
    assert not math.isnan(0.0)


def test_tracker_ignores_static_roadside_post_but_keeps_moving_pedestrian():
    tr = so.ObjectTracker(0.05)
    out = ()
    for _ in range(10):
        out = tr.update([(30.0, 2.1, 0.5, 0.5, ObjectKind.PEDESTRIAN, None)])
    assert out == ()
    tr = so.ObjectTracker(0.05)
    for k in range(10):
        out = tr.update([(30.0, 2.1 - 0.1 * k, 0.5, 0.5, ObjectKind.PEDESTRIAN, None)])
    assert len(out) == 1


def test_pole_is_dropped_by_lidar_clustering():
    pole = _box(13, 13.3, 1.7, 2.0, 0.0, 3.4, n=60)
    car = _box(30, 34.5, -0.9, 0.9, 0.3, 1.5)
    cl = so.lidar_objects(np.vstack([pole, car]), 0.0)
    assert len(cl) == 1 and cl[0].x > 29


def test_static_vehicle_sized_object_at_lane_edge_is_not_a_hazard():
    tr = so.ObjectTracker(0.05)
    out = ()
    for _ in range(10):
        out = tr.update([(30.0, 2.2, 4.5, 1.8, ObjectKind.VEHICLE, None)])
    assert out == ()


def test_ekf_zupt_holds_heading_and_learns_gyro_bias_at_standstill():
    ekf = so.PoseEkf(0.0, 0.0, 0.3, 0.0)
    bias = 0.004                                   # true gyro bias; the car does not rotate
    for _ in range(400):
        ekf.zupt(bias)
        ekf.predict(bias, 0.0, 0.05, standstill=True)
    assert abs(ekf.x[2] - 0.3) < 1e-9              # heading frozen
    assert abs(ekf.x[4] - bias) < 5e-4             # bias learned from the gyro


def test_ekf_gnss_bias_state_keeps_lateral_accurate_when_camera_is_blind():
    rng = np.random.default_rng(1)
    cfg = so.EkfConfig(gnss_bias=True)
    ekf, plain = so.PoseEkf(0.0, 0.0, 0.0, 10.0, cfg), so.PoseEkf(0.0, 0.0, 0.0, 10.0)
    bias = np.array([0.0, 1.5])                      # GNSS reads 1.5 m to the right of the truth (path y = 0)
    for k in range(600):                             # 30 s: camera sees the lane for the first 15 s
        for f in (ekf, plain):
            f.predict(0.0, 0.0, 0.05)
            f.update_speed(10.0)
        if k % 2 == 0:
            z = np.array([10.0 * 0.05 * k, 0.0]) + bias + rng.normal(0.0, 0.3, 2)
            ekf.update_gnss(z)
            plain.update_gnss(z)
        if k < 300:
            for f in (ekf, plain):
                f.update_lane(0.0, 0.0, PATH, 10.0 * 0.05 * k)
    assert abs(ekf.x[1]) < 0.35 < abs(plain.x[1])    # the bias-free filter slides to the GNSS error
    assert abs(ekf.x[6] - 1.5) < 0.4                 # the lateral bias was learned


def test_radar_far_groups_returns_into_a_lead_vehicle_and_drops_overhead_and_explained():
    # radar raw: [vel_towards, azimuth, altitude, depth]; a lead 60 m ahead closing at -2 m/s (v_ego 10 -> lead 8)
    det = np.array([[-2.0, 0.00, 0.00, 58.0], [-2.0, 0.01, 0.00, 58.5], [-2.1, -0.01, 0.00, 58.2],
                    [-9.0, 0.00, 0.12, 60.0]])                   # last: overhead gantry (z ~ 7 m)
    m = so.radar_far_measurements(det, [], (0.0, 0.0, 0.0), PATH, 0.0, 10.0)
    assert len(m) == 1 and abs(m[0][5] - 7.95) < 0.2 and abs(m[0][1]) < 0.6
    # explained by a LiDAR cluster nearby: nothing new
    assert so.radar_far_measurements(det, [(60.0, 0.0)], (0.0, 0.0, 0.0), PATH, 0.0, 10.0) == []
    # a static return off the lane (guard rail) is not a lead
    rail = np.array([[-10.0, 0.04, 0.0, 60.0], [-10.0, 0.04, 0.0, 61.0]])
    assert so.radar_far_measurements(rail, [], (0.0, 0.0, 0.0), PATH, 0.0, 10.0) == []
