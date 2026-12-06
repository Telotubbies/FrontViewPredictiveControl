"""Comfort bounds on a RunLog.

Adapted from PriorEye (navsim/planning/simulation/planner/pdm_planner/scoring/
pdm_comfort_metrics.py), Apache-2.0. Changed: bounds and the Savitzky-Golay
approach kept; nuPlan state arrays, batching and the extended-comfort part
removed; windows are defined in seconds; inputs are the logged a, a_y, r;
non-finite input fails instead of passing. Simulation evidence only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from adas.sim.metrics import Check
from adas.sim.runner import RunLog


@dataclass(frozen=True)
class ComfortConfig:
    a_lon_min: float = -4.05    # [m/s^2]
    a_lon_max: float = 2.40
    a_lat_max: float = 4.89
    jerk_mag_max: float = 8.37  # [m/s^3]
    jerk_lon_max: float = 4.13
    yaw_rate_max: float = 0.95  # [rad/s]
    yaw_accel_max: float = 1.93  # [rad/s^2]
    window_s: float = 0.35      # 7 samples at 20 Hz


def _smooth(x: np.ndarray, win: int, deriv: int = 0, dt: float = 1.0) -> np.ndarray:
    return savgol_filter(x, win, 2, deriv=deriv, delta=dt)


def check_comfort(log: RunLog, cfg: ComfortConfig = ComfortConfig()) -> list[Check]:
    a, ay, r = log.col("a"), log.col("a_y"), log.col("r")
    names = ("a_lon", "a_lat", "jerk_mag", "jerk_lon", "yaw_rate", "yaw_accel")
    win = max(3, int(round(cfg.window_s / log.dt)) | 1)  # odd
    n = min(len(a), len(ay), len(r))
    if n < win:
        return [Check(k, False, f"{n} rows < window {win}", inconclusive=True) for k in names]
    a, ay, r = a[:n].astype(float), ay[:n].astype(float), r[:n].astype(float)
    finite = np.isfinite(a) & np.isfinite(ay) & np.isfinite(r)
    if not finite.all():
        return [Check(k, False, "non-finite input") for k in names]
    dt = log.dt
    a_s, ay_s = _smooth(a, win), _smooth(ay, win)
    # as PriorEye: jerk_mag is d|a|/dt, so a pure change of direction of the acceleration is not seen
    mag = _smooth(np.hypot(a, ay), win)
    sig = (
        (a_s, cfg.a_lon_min, cfg.a_lon_max),
        (ay_s, -cfg.a_lat_max, cfg.a_lat_max),
        (_smooth(mag, win, 1, dt), -cfg.jerk_mag_max, cfg.jerk_mag_max),
        (_smooth(a_s, win, 1, dt), -cfg.jerk_lon_max, cfg.jerk_lon_max),
        (r, -cfg.yaw_rate_max, cfg.yaw_rate_max),
        (_smooth(r, win, 1, dt), -cfg.yaw_accel_max, cfg.yaw_accel_max),
    )
    out = []
    for name, (x, lo, hi) in zip(names, sig):
        ok = bool(np.all((x > lo) & (x < hi)))
        out.append(Check(name, ok, f"min {x.min():.2f} max {x.max():.2f} bound [{lo:.2f}, {hi:.2f}]"))
    return out
