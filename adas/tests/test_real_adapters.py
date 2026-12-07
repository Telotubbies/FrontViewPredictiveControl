import math

import numpy as np

from adas.carla_bridge import sensor_only as so


def test_so_options_accept_real_opts_and_reject_unknown():
    o = so.SoOptions.from_names(["ekf-robust", "lidar-loc", "rss", "pp-det", "lane-net", "wide-objects", "map-lane-change"])
    assert o.ekf_robust and o.lidar_loc and o.rss and o.pp_det and o.lane_net and o.wide_objects and o.map_lane_change
    try:
        so.SoOptions.from_names(["nope"])
    except ValueError:
        return
    raise AssertionError("unknown option accepted")


def test_detections_to_clusters_corridor_and_geometry():
    det = np.array([[20.0, 0.5, -1.0, 4.5, 1.9, 1.5, 0.0, 0.9, 2],
                    [20.0, 30.0, -1.0, 4.5, 1.9, 1.5, 0.0, 0.9, 2],     # far to the side: outside the corridor
                    [-5.0, 0.0, -1.0, 4.5, 1.9, 1.5, 0.0, 0.9, 2]])     # behind
    cl = so.detections_to_clusters(det)
    assert len(cl) == 1
    c = cl[0]
    assert math.isclose(c.x, 20.0 - 2.25) and math.isclose(c.x_far, 20.0 + 2.25) and math.isclose(c.width, 1.9)


def test_lane_change_table_lookup():
    t = so.LaneChangeTable(2.0, [(True, True), (False, True), (True, False)])
    assert t.at(0.0) == (True, True) and t.at(2.5) == (False, True) and t.at(99.0) == (True, False)


def test_ekf_robust_option_flows_into_config():
    cfg = so.EkfConfig(robust=True)
    e = so.PoseEkf(0, 0, 0, 0, cfg)
    assert e.cfg.robust and e.n_update["reseed"] == 0
