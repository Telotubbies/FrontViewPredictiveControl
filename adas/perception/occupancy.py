"""Log-odds occupancy grid in the ego frame (x forward, y right), 0.2 m cells. numpy only.

All functions return new grids; the input is never mutated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

UNKNOWN, FREE, OCCUPIED = 0, 1, 2


@dataclass(frozen=True, slots=True)
class OccConfig:
    x_min: float = -10.0
    x_max: float = 30.0
    y_min: float = -10.0
    y_max: float = 10.0
    res: float = 0.2

    @property
    def shape(self) -> tuple[int, int]:
        return round((self.x_max - self.x_min) / self.res), round((self.y_max - self.y_min) / self.res)


@dataclass(frozen=True, slots=True)
class OccGrid:
    cfg: OccConfig
    logodds: np.ndarray


def new_grid(cfg: OccConfig = OccConfig()) -> OccGrid:
    return OccGrid(cfg, np.zeros(cfg.shape))


def _cells(grid: OccGrid, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c, (nx, ny) = grid.cfg, grid.logodds.shape
    p = np.asarray(pts, dtype=float)
    if p.size == 0:
        return np.empty(0, int), np.empty(0, int)
    p = p.reshape(-1, p.shape[-1])
    i = np.floor((p[:, 0] - c.x_min) / c.res).astype(int)
    j = np.floor((p[:, 1] - c.y_min) / c.res).astype(int)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    return i[ok], j[ok]


def update(grid: OccGrid, free_pts, occ_pts, p_hit: float = 0.7, p_miss: float = 0.4,
           clamp: float = 5.0) -> OccGrid:
    """One evidence step per cell (many points in a cell count once); occupied beats free."""
    hit = np.zeros(grid.logodds.shape, bool)
    miss = np.zeros_like(hit)
    miss[_cells(grid, free_pts)] = True
    hit[_cells(grid, occ_pts)] = True
    inc = np.where(hit, math.log(p_hit / (1 - p_hit)), np.where(miss, math.log(p_miss / (1 - p_miss)), 0.0))
    return replace(grid, logodds=np.clip(grid.logodds + inc, -clamp, clamp))


def decay(grid: OccGrid, factor: float) -> OccGrid:
    return replace(grid, logodds=grid.logodds * factor)


def warp(grid: OccGrid, dx: float, dy: float, dyaw: float) -> OccGrid:
    """Ego moved by (dx, dy, dyaw) expressed in the old ego frame; nearest-neighbour resample.

    New cells that fall outside the old grid become unknown (0).
    """
    c, (nx, ny) = grid.cfg, grid.logodds.shape
    X, Y = np.meshgrid(c.x_min + (np.arange(nx) + 0.5) * c.res,
                       c.y_min + (np.arange(ny) + 0.5) * c.res, indexing="ij")
    cs, sn = math.cos(dyaw), math.sin(dyaw)
    i = np.floor((cs * X - sn * Y + dx - c.x_min) / c.res).astype(int)
    j = np.floor((sn * X + cs * Y + dy - c.y_min) / c.res).astype(int)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    out = np.where(ok, grid.logodds[np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1)], 0.0)
    return replace(grid, logodds=out)


def cell_state(grid: OccGrid, thresh: float = 1.0) -> np.ndarray:
    """int8 UNKNOWN / FREE / OCCUPIED: |log-odds| must reach thresh (2 hits, 3 misses at defaults)."""
    L = grid.logodds
    return np.where(L >= thresh, OCCUPIED, np.where(L <= -thresh, FREE, UNKNOWN)).astype(np.int8)


def corridor_false_free_rate(grid: OccGrid, truth_occ: np.ndarray, corridor, thresh: float = 1.0) -> float:
    """Share of truly occupied corridor cells the grid calls FREE. corridor = (x0, x1, y0, y1) m."""
    c, (nx, ny) = grid.cfg, grid.logodds.shape
    x = c.x_min + (np.arange(nx) + 0.5) * c.res
    y = c.y_min + (np.arange(ny) + 0.5) * c.res
    box = ((x >= corridor[0]) & (x <= corridor[1]))[:, None] & ((y >= corridor[2]) & (y <= corridor[3]))[None, :]
    truth = np.asarray(truth_occ, bool) & box
    n = int(truth.sum())
    return 0.0 if n == 0 else float((truth & (cell_state(grid, thresh) == FREE)).sum() / n)
