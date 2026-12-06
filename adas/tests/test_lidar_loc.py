import math

import numpy as np
import pytest

from adas.carla_bridge.sensor_only import EkfConfig, PoseEkf
from adas.localization import lidar_loc as ll


def _city(rng):
    """Wall-like structures on both sides of a street plus ground, in the world frame."""
    pts = []
    for x0 in np.arange(-100, 100, 25.0):
        for side in (-1.0, 1.0):
            w = np.column_stack([rng.uniform(x0, x0 + 12, 4000), np.full(4000, side * (6 + (x0 % 7))),
                                 rng.uniform(0, 6, 4000)])
            pts.append(w)
    for xs in np.arange(-100, 100, 40.0):             # cross walls give longitudinal observability
        pts.append(np.column_stack([np.full(3000, xs + 3.0), rng.uniform(-8, 8, 3000), rng.uniform(0, 5, 3000)]))
    pts.append(np.column_stack([rng.uniform(-100, 100, 40000), rng.uniform(-9, 9, 40000), np.zeros(40000)]))
    return np.concatenate(pts).astype(np.float32)


@pytest.mark.skipif(not ll.have_small_gicp(), reason="small_gicp not installed")
def test_scan_to_map_recovers_pose():
    rng = np.random.default_rng(0)
    m = ll.LidarMap(_city(rng))
    true = (3.0, 0.5, 0.05)
    T = ll.yaw_matrix(true[0], true[1], ll.LIDAR_H, true[2])
    near = m.crop(true[0], true[1], 45.0)
    src = (np.linalg.inv(T) @ np.column_stack([near, np.ones(len(near))]).T).T[:, :3]
    s2m = ll.ScanToMap(m, async_refresh=False, min_inlier=0.2)
    res = s2m.localize(src, (true[0] + 0.8, true[1] - 0.6, true[2] + 0.04), sigma_hint=3.0)
    assert res.ok
    assert math.hypot(res.x - true[0], res.y - true[1]) < 0.15
    assert abs(res.psi - true[2]) < 0.01


def test_voxel_downsample_and_map_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 10, (5000, 3))
    d = ll.voxel_downsample(p, 1.0)
    assert len(d) <= 1000
    m = ll.LidarMap(d)
    m.save(tmp_path / "m.npz")
    m2 = ll.LidarMap.load(tmp_path / "m.npz")
    assert len(m2.crop(5, 5, 100)) == len(d)


def test_ekf_pose_update_and_gate():
    e = PoseEkf(0.0, 0.0, 0.0, 5.0, EkfConfig(robust=True))
    assert e.update_pose(1.0, 0.5, 0.01)
    assert abs(e.x[0]) > 0.3
    assert not e.update_pose(60.0, 0.0, 0.0)          # far outside the gate


def test_ekf_reseeds_after_rejected_gnss():
    e = PoseEkf(0.0, 0.0, 0.0, 5.0, EkfConfig(robust=True))
    e.P[:] = np.diag([0.01, 0.01, 0.01, 0.01, 1e-6])   # over-confident and wrong
    for _ in range(40):
        e.predict(0.0, 0.0, 0.05)
        e.update_gnss(np.array([300.0, 40.0]))
    assert e.n_update["reseed"] >= 1
    assert abs(e.x[0] - 300.0) < 20.0
