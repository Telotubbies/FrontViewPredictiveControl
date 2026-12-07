"""Lane markings in one RGB image -> LaneEstimate [SIM-CARLA, not validated].

Flat-ground inverse perspective with the fixed camera mounting, a bright-ridge filter (white and
yellow paint) and a robust joint fit of both boundaries y = c0 + c1 x + c2 x^2 + c3 x^3 -+ w/2. It reads
neither the map nor the truth, so a map/camera comparison is independent. Each image is fitted
on its own; sim.sensors.track_lane does the smoothing.

shortcut: body pitch and road slope are ignored, upgrade when the error over hills matters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter1d

from adas.core.types import LaneEstimate
from adas.viz.camera_math import intrinsics


@dataclass(frozen=True, slots=True)
class LaneCamConfig:
    cam_x: float = 3.1              # [m] camera ahead of the REAR AXLE
    cam_z: float = 1.6              # [m] camera above the ground
    pitch: float = -0.0038          # [rad] nose-down, calibrated at steady speed (-0.22 deg)
    fov: float = 90.0               # [deg]
    x_min: float = 7.0              # [m] from the rear axle
    x_max: float = 32.0
    dx: float = 0.25
    y_max: float = 6.0              # [m] each side
    dy: float = 0.05
    paint: float = 0.10             # a marking is this much brighter than both its sides
    side: float = 0.25              # [m] where the sides are sampled
    width0: float = 3.5             # [m] lane width prior
    sigma_width: float = 0.15
    sigma_pt: float = 0.3           # [m] one point; large because the points of a line correlate
    prior_free: tuple[float, ...] = (10.0, 2.0, 0.2, 1e-4)          # sigma of c0, c1, c2, c3
    prior_tracked: tuple[float, ...] = (0.15, 0.02, 0.002, 1e-4)
    starts_c0: tuple[float, ...] = (-1.2, -0.6, 0.0, 0.6, 1.2)
    starts_kappa: tuple[float, ...] = (-0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04)
    gates: tuple[float, ...] = (0.6, 0.4, 0.25, 0.15)   # [m] shrinking inlier gates
    min_rows: int = 30              # image rows with an inlier, both sides together
    min_rows_side: int = 6
    width_cost: float = 4.0         # rows lost per (width error / sigma_width)^2: curbs are wide
    jump_ey: float = 0.5            # [m] largest step from the tracked lane
    jump_epsi: float = 0.08         # [rad]
    jump_kappa: float = 0.02        # [1/m]


@lru_cache(maxsize=4)
def _grid(h: int, w: int, cfg: LaneCamConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ground grid x, y and the (2, n) image coordinates (row, col) of its points."""
    x = np.arange(cfg.x_min, cfg.x_max, cfg.dx)
    y = np.arange(-cfg.y_max, cfg.y_max + cfg.dy / 2, cfg.dy)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    K = intrinsics(w, h, cfg.fov)
    fwd, (c, s) = xx - cfg.cam_x, (math.cos(cfg.pitch), math.sin(cfg.pitch))
    z, down = c * fwd - s * cfg.cam_z, s * fwd + c * cfg.cam_z
    return x, y, np.stack([K[1, 1] * down / z + K[1, 2], K[0, 0] * yy / z + K[0, 2]])


def marking_points(rgb: np.ndarray, cfg: LaneCamConfig) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) of the paint-like ridge centres on the ground, rear-axle frame, y > 0 right."""
    h, w = rgb.shape[:2]
    x, y, rc = _grid(h, w, cfg)
    gray = rgb[:, :, :2].max(axis=2).astype(np.float32)         # yellow keeps R and G
    bev = map_coordinates(gray, rc, order=1, mode="constant", cval=np.nan)
    bev = uniform_filter1d(bev, 3, axis=1)
    n = max(1, round(cfg.side / cfg.dy))
    ridge = np.zeros_like(bev)
    edge = np.maximum(bev[:, :-2 * n], bev[:, 2 * n:])
    ridge[:, n:-n] = bev[:, n:-n] / np.maximum(edge, 20.0) - 1.0
    ridge = np.nan_to_num(ridge)
    peak = (ridge > cfg.paint) & (ridge >= np.roll(ridge, 1, 1)) & (ridge > np.roll(ridge, -1, 1))
    i, j = np.nonzero(peak)
    return x[i], y[j]


def _fit(px: np.ndarray, py: np.ndarray, start: tuple[float, float, float],
         sigma: tuple[float, ...], cfg: LaneCamConfig
         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust fit from one start: parameters (c0, c1, c2, c3, w), inlier mask, side of each point."""
    p = np.array([start[0], start[1], 0.5 * start[2], 0.0, cfg.width0])
    prior_w = cfg.sigma_pt / np.array([*sigma, cfg.sigma_width])
    prior = p * prior_w
    for gate in cfg.gates:
        centre = p[0] + p[1] * px + p[2] * px ** 2 + p[3] * px ** 3
        side = np.where(py > centre, 0.5, -0.5)
        ok = np.abs(py - centre - side * p[4]) < gate
        A = np.column_stack([np.ones(ok.sum()), px[ok], px[ok] ** 2, px[ok] ** 3, side[ok]])
        p = np.linalg.lstsq(np.vstack([A, np.diag(prior_w)]), np.r_[py[ok], prior], rcond=None)[0]
    return p, ok, side


def _estimate(p: np.ndarray, rows: int, t: float, cfg: LaneCamConfig) -> LaneEstimate:
    c0, c1, c2, _c3, width = (float(v) for v in p)
    cos = 1.0 / math.sqrt(1.0 + c1 * c1)
    all_rows = 2 * len(np.arange(cfg.x_min, cfg.x_max, cfg.dx))
    return LaneEstimate(e_y=-c0 * cos, e_psi=-math.atan(c1), kappa=2.0 * c2 * cos ** 3,
                        width=width * cos, confidence=min(0.95, 0.5 + rows / all_rows), t_meas=t)


def _near(e: LaneEstimate, ref: LaneEstimate, cfg: LaneCamConfig) -> bool:
    return abs(e.e_y - ref.e_y) < cfg.jump_ey and abs(e.e_psi - ref.e_psi) < cfg.jump_epsi \
        and abs(e.kappa - ref.kappa) < cfg.jump_kappa


def detect_lane(rgb: np.ndarray, t: float, cfg: LaneCamConfig = LaneCamConfig(),
                tracked: LaneEstimate | None = None, points_fn=None) -> LaneEstimate | None:
    """The lane around the vehicle at the rear axle, None when the markings do not support one.
    With a tracked lane the fit starts from it and a result that jumps away is rejected."""
    px, py = (points_fn or marking_points)(rgb, cfg)
    starts = [(c0, 0.0, k) for c0 in cfg.starts_c0 for k in cfg.starts_kappa]
    if tracked is not None:
        starts = [(-tracked.e_y, -math.tan(tracked.e_psi), tracked.kappa)]
    best, score = None, -math.inf
    for start in starts:
        p, ok, side = _fit(px, py, start,
                           cfg.prior_free if tracked is None else cfg.prior_tracked, cfg)
        left, right = (len(np.unique(px[ok & (side == s)])) for s in (-0.5, 0.5))
        rows = left + right
        if min(left, right) < cfg.min_rows_side or rows < cfg.min_rows \
                or abs(p[0]) >= 0.5 * p[4]:
            continue
        e = _estimate(p, rows, t, cfg)
        value = rows - cfg.width_cost * ((e.width - cfg.width0) / cfg.sigma_width) ** 2
        if value > max(score, 0.0) and (tracked is None or _near(e, tracked, cfg)):
            best, score = e, value
    return best
