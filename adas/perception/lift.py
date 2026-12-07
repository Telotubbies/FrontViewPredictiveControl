"""Pixel + depth -> ego-frame 3D (x forward, y right, z up, metres). Pure numpy.

Pose convention matches lane_cam: camera cam_x ahead of the rear axle, cam_z above ground,
pitch < 0 is nose-down. depth is the optical z-depth. No roll/yaw, no lens distortion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from adas.viz.camera_math import intrinsics  # noqa: F401  (re-exported: intrinsics(w, h, fov_deg))


__all__ = ["CamPose", "intrinsics", "unproject", "box_to_3d", "depth_to_cloud"]


@dataclass(frozen=True, slots=True)
class CamPose:
    cam_x: float = 3.1
    cam_z: float = 1.6
    pitch: float = -0.0038


def _to_ego(r: np.ndarray, d: np.ndarray, f: np.ndarray, pose: CamPose) -> np.ndarray:
    """Optical (right, down, forward) -> ego (x, y, z)."""
    c, s = math.cos(pose.pitch), math.sin(pose.pitch)
    return np.stack([pose.cam_x + c * f + s * d, r, pose.cam_z + s * f - c * d], axis=-1)


def unproject(u, v, depth, K: np.ndarray, pose: CamPose) -> np.ndarray:
    u, v, depth = (np.asarray(a, dtype=float) for a in (u, v, depth))
    return _to_ego((u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth, pose)


def _contact(u: float, v: float, K: np.ndarray, pose: CamPose) -> np.ndarray | None:
    """Ground (z=0) intersection of the pixel ray; None at or above the horizon."""
    unit = unproject(u, v, 1.0, K, pose) - np.array([pose.cam_x, 0.0, pose.cam_z])
    if unit[2] >= -1e-9:
        return None
    return unproject(u, v, -pose.cam_z / unit[2], K, pose)


def box_to_3d(box_xyxy, depth_map: np.ndarray, mask: np.ndarray | None, K: np.ndarray,
              pose: CamPose) -> tuple[float, float, float, float] | None:
    """(x, y, z, width): per-axis median of the unprojected valid pixels in mask or box.

    Falls back to the box-bottom ground contact point (z=0) when no depth is valid; None if
    the contact ray never hits the ground.
    """
    x1, y1, x2, y2 = (int(round(b)) for b in box_xyxy)
    h, w = depth_map.shape
    x1, x2, y1, y2 = max(x1, 0), min(x2, w), max(y1, 0), min(y2, h)
    if x2 <= x1 or y2 <= y1:
        return None
    d = depth_map[y1:y2, x1:x2]
    ok = np.isfinite(d) & (d > 0)
    if mask is not None:
        ok &= mask[y1:y2, x1:x2].astype(bool)
    if ok.any():
        vv, uu = np.nonzero(ok)
        p = unproject(uu + x1, vv + y1, d[ok], K, pose)
        return (float(np.median(p[:, 0])), float(np.median(p[:, 1])), float(np.median(p[:, 2])),
                float(p[:, 1].max() - p[:, 1].min()))
    g = _contact((x1 + x2) / 2.0, float(y2 - 1), K, pose)
    if g is None:
        return None
    depth = (g[0] - pose.cam_x) * math.cos(pose.pitch) - (g[2] - pose.cam_z) * math.sin(pose.pitch)
    return float(g[0]), float(g[1]), 0.0, float((x2 - x1) * depth / K[0, 0])


def depth_to_cloud(depth: np.ndarray, K: np.ndarray, pose: CamPose, stride: int = 4):
    """(n, 3) ego points and (n, 2) int pixel (u, v) of every valid sampled pixel."""
    d = depth[::stride, ::stride]
    vv, uu = np.nonzero(np.isfinite(d) & (d > 0))
    u, v = uu * stride, vv * stride
    return unproject(u, v, depth[v, u], K, pose), np.stack([u, v], axis=1)
