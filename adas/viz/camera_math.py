"""Pinhole projection of CARLA world points into a camera image.

Adapted from PriorEye (navsim/visualization/camera.py, _transform_points_to_image), Apache-2.0,
https://github.com/ori-mrg/PriorEye — licence copy in adas/third_party/PRIOREYE_LICENSE.
Changed: pinhole intrinsics from fov, CARLA-to-optical axes, near-plane clipping of segments,
no cv2/nuplan/navsim dependency, no np.int.
"""
from __future__ import annotations

import math

import numpy as np


def intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def world_to_optical(pts: np.ndarray, cam_to_world: np.ndarray) -> np.ndarray:
    """(n,3) CARLA world -> optical frame (x right, y down, z forward)."""
    p = np.asarray(pts, dtype=float).reshape(-1, 3)
    c = (np.linalg.inv(cam_to_world) @ np.c_[p, np.ones(len(p))].T).T[:, :3]
    return np.column_stack([c[:, 1], -c[:, 2], c[:, 0]])


def project_polyline(pts_optical: np.ndarray, K: np.ndarray, near: float = 0.1) -> list[np.ndarray]:
    """Pixel segments (each (2,2)); segments are clipped at z = near, never mirrored."""
    out = []
    for a, b in zip(pts_optical[:-1], pts_optical[1:]):
        if a[2] < near and b[2] < near:
            continue
        if a[2] < near:
            a = a + (b - a) * (near - a[2]) / (b[2] - a[2])
        elif b[2] < near:
            b = b + (a - b) * (near - b[2]) / (a[2] - b[2])
        uv = (K @ np.stack([a, b]).T).T
        out.append(uv[:, :2] / uv[:, 2:3])
    return out
