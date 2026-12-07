"""Exhaustive overtaking & lane-change perception/safety tests [SIM-SURROGATE].

Regression coverage for the lane-change blindness bug where `corridor_measurements`,
`radar_far_measurements`, and `detections_to_clusters` filtered objects relative to
lane 0 (l = 0) instead of the ego car's current lane (`ego_l`), causing post-overtake
collisions in lane +/-1 and dropping 360-deg blind-spot vehicles.
"""

from __future__ import annotations

import numpy as np
import pytest

from adas.carla_bridge.sensor_only import (
    OBJ_LAT_GATE_WIDE,
    Cluster,
    ObjectTracker,
    corridor_measurements,
    detections_to_clusters,
    radar_far_measurements,
)
from adas.core.types import ActuatorCmd
from adas.road.path import Path
from adas.safety.rss import RssObject, RssParams, proper_response


def _straight_path(length: float = 300.0) -> Path:
    return Path.from_curvature(lambda _s: 0.0, length)


@pytest.mark.parametrize("ego_l", [0.0, 3.5, -3.5])
def test_corridor_detects_lead_car_in_current_lane(ego_l: float) -> None:
    """Ego in lane 0, +1 (+3.5 m), or -1 (-3.5 m) must detect a lead car directly ahead."""
    path = _straight_path()
    # Ego pose in CARLA frame (x forward, y right = +e_y), heading psi = 0
    pose = (50.0, ego_l, 0.0)
    # Cluster 10 m directly ahead in ego frame (cl.x=10, cl.y=0 -> world y = ego_l)
    cls = [Cluster(x=10.0, y=0.0, x_far=14.5, width=1.9, height=1.5, n=80)]
    radar = np.zeros((0, 3))
    meas = corridor_measurements(cls, radar, pose, path, s_hint=50.0, v_ego=12.0, ego_l=ego_l)
    assert len(meas) == 1, f"Lead car in lane ego_l={ego_l} was dropped!"
    s_obj, l_obj = meas[0][0], meas[0][1]
    assert abs(s_obj - 60.0) < 0.2
    assert abs(l_obj - ego_l) < 0.2


def test_wide_objects_detects_adjacent_lanes_for_overtaking() -> None:
    """With wide-objects (l_max=OBJ_LAT_GATE_WIDE), adjacent-lane vehicles at +/-3.5 m are kept."""
    path = _straight_path()
    pose = (50.0, 0.0, 0.0)
    cls = [
        Cluster(x=15.0, y=3.5, x_far=19.5, width=1.9, height=1.5, n=60),
        Cluster(x=18.0, y=-3.5, x_far=22.5, width=1.9, height=1.5, n=60),
    ]
    meas = corridor_measurements(
        cls,
        np.zeros((0, 3)),
        pose,
        path,
        s_hint=50.0,
        v_ego=15.0,
        l_max=OBJ_LAT_GATE_WIDE,
        ego_l=0.0,
    )
    assert len(meas) == 2
    ls = sorted(m[1] for m in meas)
    assert abs(ls[0] - (-3.5)) < 0.2
    assert abs(ls[1] - 3.5) < 0.2


def test_detections_to_clusters_keeps_adjacent_and_blindspot_360() -> None:
    """With wide-objects + pp-surround, PointPillars detections in adjacent & rear blind-spot survive."""
    # Rows: (x, y, z, l, w, h, yaw, score, cls)
    det = np.array(
        [
            [12.0, 3.5, 0.8, 4.5, 1.9, 1.5, 0.0, 0.9, 2.0],  # adjacent right ahead
            [-6.0, 3.5, 0.8, 4.5, 1.9, 1.5, 0.0, 0.85, 2.0],  # rear-right blind spot
            [-8.0, -3.5, 0.8, 4.5, 1.9, 1.5, 0.0, 0.8, 2.0],  # rear-left blind spot
        ],
        dtype=np.float32,
    )
    cls = detections_to_clusters(det, y_max=6.5, x_min=-15.0)
    assert len(cls) == 3


def test_radar_far_detects_lead_car_in_right_lane() -> None:
    """Radar-only far measurements beyond 30 m must work when ego is in lane +1 (+3.5 m)."""
    path = _straight_path()
    pose = (50.0, 3.5, 0.0)
    # 3 radar returns at depth ~40 m directly ahead (az=0, alt=0, rel_v=-4 m/s)
    raw = np.array(
        [
            [-4.0, 0.0, 0.0, 38.0],
            [-4.1, 0.005, 0.0, 38.5],
            [-3.9, -0.005, 0.0, 38.2],
        ],
        dtype=np.float64,
    )
    meas = radar_far_measurements(raw, [], pose, path, s_hint=50.0, v_ego=14.0, ego_l=3.5)
    assert len(meas) == 1
    assert abs(meas[0][1] - 3.5) < 0.5


def test_run3_crash_replay_tracker_and_rss_brake_in_right_lane() -> None:
    """Replays RUN3 collision geometry: ego at l=+3.54 m, v=12.6 m/s, lead at ds=+4 m, l=+3.50 m.

    Tracker must confirm the lead vehicle in lane +1 and RSS must command hard braking.
    """
    path = _straight_path()
    tracker = ObjectTracker(dt=0.05)
    radar = np.array([[6.0, 0.0, -4.7]])
    confirmed = ()
    for k in range(3):
        s_ego = 100.0 + k * 0.6
        pose = (s_ego, 3.54, 0.0)
        cls = [Cluster(x=6.0 - k * 0.2, y=-0.04, x_far=10.5 - k * 0.2, width=1.9, height=1.5, n=90)]
        meas = corridor_measurements(
            cls, radar, pose, path, s_hint=s_ego, v_ego=12.6, l_max=OBJ_LAT_GATE_WIDE, ego_l=3.54
        )
        confirmed = tracker.update(meas, ego_l=3.54)
    assert len(confirmed) == 1, "Tracker failed to confirm lead vehicle in right lane +1"
    lead = confirmed[0]
    res = proper_response(
        ActuatorCmd(delta=0.0, accel=1.0),
        103.5,
        3.54,
        1.9,
        12.6,
        [RssObject(lead.s_rear, lead.l, lead.v, lead.length, lead.width, lead.v_l)],
        RssParams(),
    )
    assert res.lon_unsafe is True
    assert res.cmd.accel < 0.0
