import math

import numpy as np

from adas.perception.lift import CamPose, box_to_3d, depth_to_cloud, intrinsics, unproject

W, H = 640, 480
K = intrinsics(W, H, 90.0)
POSE = CamPose()


def render(box_x=20.0, box_y=(-1.0, 1.0), box_h=1.5):
    """Analytic z-depth of a flat ground plus a frontal box face at x = box_x."""
    vv, uu = np.mgrid[0:H, 0:W]
    r, dn = (uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1]
    c, s = math.cos(POSE.pitch), math.sin(POSE.pitch)
    fwd, up = c + s * dn, s - c * dn           # ego direction of the ray with unit z-depth
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(up < 0, -POSE.cam_z / up, np.inf)
        tb = (box_x - POSE.cam_x) / fwd
    yb, zb = r * tb, POSE.cam_z + up * tb
    hit = (tb > 0) & (yb >= box_y[0]) & (yb <= box_y[1]) & (zb >= 0) & (zb <= box_h) & (tb < tg)
    return np.where(hit, tb, tg), hit


def test_unproject_ground_pixel_lands_on_ground():
    depth, _ = render()
    p = unproject(320, 400, depth[400, 320], K, POSE)
    assert abs(p[2]) < 1e-6 and abs(p[1]) < 1e-6 and p[0] > POSE.cam_x


def test_box_position_error_below_5cm():
    depth, hit = render()
    vs, us = np.nonzero(hit)
    box = (us.min(), vs.min(), us.max() + 1, vs.max() + 1)
    for mask in (None, hit):
        x, y, z, w = box_to_3d(box, depth, mask, K, POSE)
        assert abs(x - 20.0) < 0.05 and abs(y) < 0.05 and abs(z - 0.75) < 0.05
        assert abs(w - 2.0) < 0.1


def test_invalid_depth_uses_box_bottom_contact():
    depth, hit = render()
    vs, us = np.nonzero(hit)
    box = (us.min(), vs.min(), us.max() + 1, vs.max() + 1)
    x, y, z, w = box_to_3d(box, np.zeros_like(depth), None, K, POSE)
    assert abs(x - 20.0) < 0.3 and abs(y) < 0.05 and z == 0.0 and abs(w - 2.0) < 0.2


def test_box_above_horizon_without_depth_is_none():
    assert box_to_3d((10, 10, 50, 50), np.zeros((H, W)), None, K, POSE) is None


def test_cloud_stride_and_ground_height():
    depth, _ = render(box_x=1e6)
    pts, uv = depth_to_cloud(np.where(np.isinf(depth), 0, depth), K, POSE, stride=4)
    assert len(pts) == len(uv) > 1000
    assert np.abs(pts[:, 2]).max() < 1e-6
