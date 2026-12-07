"""Late-fusion BEV occupancy / free-space grid (LiDAR + radar + 3D detections, camera lane corridor prior) [SIM-CARLA].

Scope note: this is the cheap, honest variant of "BEV fusion". A learned camera+LiDAR BEV network (BEVFusion /
lift-splat) was NOT built; the grid fuses (1) LiDAR obstacle points (0.2-3.2 m above the ground, ray-cast free
space from the per-azimuth first obstacle return), (2) PointPillars boxes rasterised as occupied, (3) radar
returns as occupied evidence, and (4) the camera lane corridor (learned lane detector) is used by the consumer to
restrict the free-distance query to the ego corridor. It feeds the lattice / AEB with obstacles the tracker does not
explain (static objects of unknown class). Ego frame: x forward, y right.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

UNKNOWN, FREE, OCC = 0, 1, 2


@dataclass(frozen=True, slots=True)
class BevConfig:
    x_min: float = -10.0
    x_max: float = 70.0
    y_half: float = 20.0
    res: float = 0.5
    h_min: float = 0.25          # [m] above the ground: an obstacle return
    h_max: float = 3.2
    min_pts: int = 2             # LiDAR points per cell for occupied
    az_bins: int = 720


class BevGrid:
    def __init__(self, cfg: BevConfig = BevConfig()) -> None:
        self.cfg = cfg
        self.nx = int((cfg.x_max - cfg.x_min) / cfg.res)
        self.ny = int(2 * cfg.y_half / cfg.res)
        xs = cfg.x_min + (np.arange(self.nx) + 0.5) * cfg.res
        ys = -cfg.y_half + (np.arange(self.ny) + 0.5) * cfg.res
        self.xx, self.yy = np.meshgrid(xs, ys, indexing="ij")
        self.rng = np.hypot(self.xx, self.yy)
        self.az = ((np.arctan2(self.yy, self.xx) + np.pi) / (2 * np.pi) * cfg.az_bins).astype(int) % cfg.az_bins
        self.state = np.zeros((self.nx, self.ny), np.uint8)

    def _cell(self, x, y):
        c = self.cfg
        fin = np.isfinite(x) & np.isfinite(y)
        x_f, y_f = x[fin], y[fin]
        i = np.floor((x_f - c.x_min) / c.res).astype(int)
        j = np.floor((y_f + c.y_half) / c.res).astype(int)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return i[ok], j[ok]

    def update(self, pts_ego: np.ndarray, ground_z: float, boxes: np.ndarray | None = None,
               radar: np.ndarray | None = None) -> np.ndarray:
        """pts_ego (n, >=3) ego frame (z up from the actor origin plane); boxes rows (x, y, z, l, w, h, yaw, ...);
        radar (m, >=2) ego-frame x, y. Returns the state grid (UNKNOWN / FREE / OCC)."""
        c = self.cfg
        pts = pts_ego[np.isfinite(pts_ego[:, :3]).all(axis=1)] if len(pts_ego) else pts_ego
        h = pts[:, 2] - ground_z
        r = np.hypot(pts[:, 0], pts[:, 1])
        az = ((np.arctan2(pts[:, 1], pts[:, 0]) + np.pi) / (2 * np.pi) * c.az_bins).astype(int) % c.az_bins
        obs = (h > c.h_min) & (h < c.h_max)
        first_obs = np.full(c.az_bins, np.inf)
        np.minimum.at(first_obs, az[obs], r[obs])
        any_ret = np.zeros(c.az_bins)
        np.maximum.at(any_ret, az, r)
        free = self.rng < np.minimum(first_obs[self.az] - c.res, any_ret[self.az])
        occ_cnt = np.zeros((self.nx, self.ny), np.int32)
        i, j = self._cell(pts[obs, 0], pts[obs, 1])
        np.add.at(occ_cnt, (i, j), 1)
        occ = occ_cnt >= c.min_pts
        if boxes is not None and len(boxes):
            for b in boxes:
                if not np.all(np.isfinite(b[:7])):
                    continue
                ex = 0.5 * (abs(b[3] * math.cos(b[6])) + abs(b[4] * math.sin(b[6])))
                ey = 0.5 * (abs(b[3] * math.sin(b[6])) + abs(b[4] * math.cos(b[6])))
                if (b[0] + ex < c.x_min or b[0] - ex >= c.x_max
                        or b[1] + ey < -c.y_half or b[1] - ey >= c.y_half):
                    continue
                i0 = max(0, min(self.nx - 1, int(math.floor((b[0] - ex - c.x_min) / c.res))))
                i1 = max(0, min(self.nx - 1, int(math.floor((b[0] + ex - c.x_min) / c.res))))
                j0 = max(0, min(self.ny - 1, int(math.floor((b[1] - ey + c.y_half) / c.res))))
                j1 = max(0, min(self.ny - 1, int(math.floor((b[1] + ey + c.y_half) / c.res))))
                occ[i0:i1 + 1, j0:j1 + 1] = True
        if radar is not None and len(radar):
            i, j = self._cell(radar[:, 0], radar[:, 1])
            occ[i, j] = True
        st = np.zeros((self.nx, self.ny), np.uint8)
        st[free] = FREE
        st[occ] = OCC
        self.state = st
        return st

    def free_distance(self, path_xy: np.ndarray, half_width: float = 1.0) -> tuple[float, float]:
        """Distance along the ego-frame polyline `path_xy` (n, 2) to the first occupied cell within half_width of
        it (nan = none). Returns (distance_m, lateral_offset_m of that cell from the polyline)."""
        c = self.cfg
        occ = np.argwhere(self.state == OCC)
        if len(occ) == 0 or len(path_xy) < 2:
            return math.nan, math.nan
        cx = c.x_min + (occ[:, 0] + 0.5) * c.res
        cy = -c.y_half + (occ[:, 1] + 0.5) * c.res
        seg = np.diff(path_xy, axis=0)
        L = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-9)
        cum = np.concatenate([[0.0], np.cumsum(L)])
        best_d, best_l = math.inf, math.nan
        for k in range(len(seg)):
            u = np.clip(((cx - path_xy[k, 0]) * seg[k, 0] + (cy - path_xy[k, 1]) * seg[k, 1]) / L[k] ** 2, 0.0, 1.0)
            qx, qy = path_xy[k, 0] + u * seg[k, 0], path_xy[k, 1] + u * seg[k, 1]
            lat = np.hypot(cx - qx, cy - qy)
            ok = (lat < half_width) & (cx > 1.0)
            if ok.any():
                d = cum[k] + u[ok] * L[k]
                m = int(np.argmin(d))
                if d[m] < best_d:
                    best_d, best_l = float(d[m]), float(lat[ok][m])
        return (best_d, best_l) if math.isfinite(best_d) else (math.nan, math.nan)
