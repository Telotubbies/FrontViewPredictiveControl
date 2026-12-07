"""Ground plane by RANSAC on a depth cloud, plus ground / obstacle labelling. numpy only."""
from __future__ import annotations

import numpy as np

GROUND, OBSTACLE = 0, 1


def fit_ground_ransac(points: np.ndarray, iters: int = 100, thresh: float = 0.05, seed: int = 0):
    """((n, d), inlier mask) with n a unit normal pointing up and n.p + d = 0 on the plane."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        raise ValueError("need at least 3 points")
    idx = np.random.default_rng(seed).integers(0, len(pts), size=(iters, 3))
    a, b, c = pts[idx[:, 0]], pts[idx[:, 1]], pts[idx[:, 2]]
    n = np.cross(b - a, c - a)
    norm = np.linalg.norm(n, axis=1)
    good = norm > 1e-9
    if not good.any():
        raise ValueError("degenerate points")
    n, a = n[good] / norm[good, None], a[good]
    dist = np.abs(n @ pts.T - np.einsum("ij,ij->i", n, a)[:, None])
    best = int(np.argmax((dist < thresh).sum(axis=1)))
    inl = dist[best] < thresh
    # least-squares refit on the inliers: normal = smallest singular vector
    mean = pts[inl].mean(axis=0)
    nrm = np.linalg.svd(pts[inl] - mean, full_matrices=False)[2][-1]
    nrm = nrm if nrm[2] >= 0 else -nrm
    d = -float(nrm @ mean)
    return (nrm, d), np.abs(pts @ nrm + d) < thresh


def classify(points: np.ndarray, plane, h_obst: float = 0.25) -> np.ndarray:
    """GROUND within h_obst of the plane, else OBSTACLE (holes below it are not drivable either)."""
    n, d = plane
    return np.where(np.abs(np.asarray(points) @ n + d) <= h_obst, GROUND, OBSTACLE).astype(np.int8)


def drivable_mask(points: np.ndarray, plane, pix_uv: np.ndarray | None = None,
                  obj_masks=(), h_obst: float = 0.25) -> np.ndarray:
    """Free = on the plane and not inside any object mask (HxW bool, indexed by pix_uv (u, v))."""
    free = classify(points, plane, h_obst) == GROUND
    if len(obj_masks) and pix_uv is not None:
        any_obj = np.any(np.asarray(obj_masks, dtype=bool), axis=0)
        free &= ~any_obj[pix_uv[:, 1], pix_uv[:, 0]]
    return free
