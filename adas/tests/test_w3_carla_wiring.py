import math
import time

import numpy as np

from adas.carla_bridge import route_adapter
from adas.carla_bridge.route_adapter import lane_graph_from_topology, plan_lane_route
from adas.perception.ai_detector import ObjClass, PerceivedObj3D
from adas.perception.geom_frame import GeomConfig, geom_step
from adas.perception.lift import CamPose, intrinsics
from adas.perception.occupancy import OCCUPIED, cell_state, corridor_false_free_rate, new_grid
from adas.planning.route import a_star
from adas.sim.twin_hook import TwinConfig, twin_init, twin_step


# ---- twin IMM option
def _det(x, y):
    return PerceivedObj3D(cls=ObjClass.CAR, x=x, y=y, z=0.0, width=1.8, length=4.5, conf=0.9)


def _run(tracker):
    cfg = TwinConfig(enabled=True, tracker=tracker)
    st, pay = twin_init(cfg), None
    for k in range(8):
        st, pay = twin_step(st, t=k * 0.05, dt=0.05, delta_cmd=0.0, a_cmd=0.0, v=10.0,
                            e_y=0.0, kappa=0.0, ai_objs=[_det(20.0 + 0.5 * k, 1.0)],
                            active_backend="stub", cfg=cfg)
    return pay


def test_twin_default_is_legacy_without_imm_keys():
    pay = _run("legacy")
    assert pay["ai_objects"] and "yaw_rate" not in pay["ai_objects"][0]


def test_twin_imm_tracks_and_adds_keys():
    obj = _run("imm")["ai_objects"]
    assert len(obj) == 1 and {"yaw_rate", "p_ctrv", "id", "x", "y"} <= set(obj[0])
    assert abs(obj[0]["x"] - 23.5) < 1.0


# ---- route adapter
SEGS = [
    ("A", 10.0, ("B",), None, None, (0.0, 0.0)),
    ("B", 10.0, ("X",), None, None, (10.0, 0.0)),
    ("C", 10.0, ("D",), "A", None, (0.0, 3.0)),
    ("D", 10.0, ("X",), None, None, (10.0, 3.0)),
    ("X", 0.0, (), None, None, (20.0, 0.0)),
]


def test_graph_from_topology_routes_with_lane_change():
    route = a_star(lane_graph_from_topology(SEGS), "C", "X", 5.0)
    assert route.lanes == ("C", "D", "X") or route.lanes == ("C", "A", "B", "X")
    assert a_star(lane_graph_from_topology(SEGS), "A", "X").lanes == ("A", "B", "X")


def test_plan_lane_route_snaps_xy_to_nearest_segment(monkeypatch):
    monkeypatch.setattr(route_adapter, "carla_segments", lambda m, sampling_m=2.0: SEGS)
    r = plan_lane_route(object(), (0.5, 0.2), (19.0, 0.0))
    assert r.lanes == ("A", "B", "X")


# ---- geometry frame
K = intrinsics(640, 480, 90.0)
POSE = CamPose(cam_x=3.1, cam_z=1.6, pitch=0.0)


def _depth():
    d = np.full((480, 640), np.nan)
    v = np.arange(241, 480)
    d[241:, :] = (POSE.cam_z * K[1, 1] / (v - K[1, 2]))[:, None]
    d[268:314, 274:367] = 6.9   # wall at x = 10, z 0..1, |y| < 1
    return d


def test_geom_step_plane_obstacle_and_speed():
    depth, g = _depth(), new_grid()
    boxes = [(274, 268, 367, 314)]
    cfg = GeomConfig()
    times = []
    for k in range(15):
        t0 = time.perf_counter()
        g, plane, objs = geom_step(g, depth, K, POSE, (0.0, 0.0, 0.0), boxes, cfg, k)
        times.append(time.perf_counter() - t0)
    n, _ = plane
    assert n[2] > 0.99
    x = -10 + (np.arange(200) + 0.5) * 0.2
    y = -10 + (np.arange(100) + 0.5) * 0.2
    truth = ((abs(x - 10.1) < 0.05)[:, None] & (abs(y) < 0.8)[None, :])
    assert (cell_state(g)[truth] == OCCUPIED).mean() > 0.9
    assert corridor_false_free_rate(g, truth, (5, 15, -0.8, 0.8)) < 0.01
    assert len(objs) == 1 and abs(objs[0][0] - 10.0) < 0.5
    print("geom_step median ms", 1e3 * float(np.median(times)))
    assert float(np.median(times)) < 0.015 * 3   # generous: shared CI box, target 15 ms


def test_geom_step_deterministic():
    d = _depth()
    a = geom_step(new_grid(), d, K, POSE, (0.0, 0.0, 0.0), [], GeomConfig(), 3)[0].logodds
    b = geom_step(new_grid(), d, K, POSE, (0.0, 0.0, 0.0), [], GeomConfig(), 3)[0].logodds
    assert np.array_equal(a, b) and math.isfinite(a.sum())
