"""Geometry helpers shared by the video and Rerun exporters.

World frame is CARLA left-handed (x forward, y right, psi clockwise). The chase view maps a world
point to (right, forward) metres relative to the ego, so the ego heads "up" and its right side is
on the screen's right.
"""
from __future__ import annotations

import math

import numpy as np

from adas.road.path import Path

LANE_WIDTH = 3.5                       # [m] drawing only (matches the scenario lane offsets)
BOUNDARY_OFFSETS = (-0.5 * LANE_WIDTH, 0.5 * LANE_WIDTH, 1.5 * LANE_WIDTH)  # l, y right
EGO_LENGTH, EGO_WIDTH = 4.7, 1.85


def offset_point(path: Path, s: float, l: float) -> tuple[float, float, float]:
    """World (x, y, psi) of station s with lateral offset l (right positive)."""
    pt = path.point_at(s)
    return pt.x - l * math.sin(pt.psi), pt.y + l * math.cos(pt.psi), pt.psi


def boundary_polylines(path: Path, ds: float = 1.0) -> list[np.ndarray]:
    """One (n, 2) world polyline per lane boundary."""
    stations = np.arange(0.0, path.length, ds)
    return [np.array([offset_point(path, s, l)[:2] for s in stations]) for l in BOUNDARY_OFFSETS]


def box_corners(x: float, y: float, psi: float, length: float, width: float) -> np.ndarray:
    """(4, 2) world corners of a box centred at (x, y) with heading psi."""
    c, s = math.cos(psi), math.sin(psi)
    half = np.array([[0.5, 0.5], [0.5, -0.5], [-0.5, -0.5], [-0.5, 0.5]]) * [length, width]
    fwd, right = np.array([c, s]), np.array([-s, c])
    return np.array([x, y]) + half[:, :1] * fwd + half[:, 1:] * right


def actor_box(path: Path, s_rear: float, l: float, length: float, width: float) -> np.ndarray:
    x, y, psi = offset_point(path, s_rear + 0.5 * length, l)
    return box_corners(x, y, psi, length, width)


def to_chase(pts: np.ndarray, ego_x: float, ego_y: float, ego_psi: float) -> np.ndarray:
    """World (n, 2) -> chase-view (n, 2) columns (right, forward)."""
    d = np.asarray(pts, dtype=float) - [ego_x, ego_y]
    c, s = math.cos(ego_psi), math.sin(ego_psi)
    return np.column_stack([-d[:, 0] * s + d[:, 1] * c, d[:, 0] * c + d[:, 1] * s])
