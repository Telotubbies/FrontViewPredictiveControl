"""One geometry frame: warp grid -> depth cloud -> ground RANSAC -> occupancy update. Pure numpy."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adas.perception.ground import GROUND, classify, fit_ground_ransac
from adas.perception.lift import box_to_3d, depth_to_cloud
from adas.perception.occupancy import update, warp


@dataclass(frozen=True, slots=True)
class GeomConfig:
    stride: int = 4
    ground_subsample: int = 2000
    ransac_iters: int = 100
    h_obst: float = 0.25


def geom_step(grid, depth_m, K, pose, ego_motion, boxes, cfg: GeomConfig = GeomConfig(),
              rng_seed: int = 0):
    """-> (new grid, plane (n, d) or None, objects_3d [(x, y, z, width)] for boxes with a 3D fix)."""
    grid = warp(grid, *ego_motion)
    pts, _ = depth_to_cloud(depth_m, K, pose, cfg.stride)
    if len(pts) < 3:
        return grid, None, []
    if len(pts) > cfg.ground_subsample:
        pts = pts[np.random.default_rng(rng_seed).choice(len(pts), cfg.ground_subsample, replace=False)]
    plane, _ = fit_ground_ransac(pts, cfg.ransac_iters, seed=rng_seed)
    lab = classify(pts, plane, cfg.h_obst)
    grid = update(grid, pts[lab == GROUND][:, :2], pts[lab != GROUND][:, :2])
    objs = [o for o in (box_to_3d(b, depth_m, None, K, pose) for b in boxes) if o is not None]
    return grid, plane, objs
