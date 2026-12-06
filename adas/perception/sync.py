"""Sensor synchronisation helpers: LiDAR motion de-skew, pose history for delayed measurements,
extrinsics from the SensorConfig [SIM-CARLA, not validated].

A rotating LiDAR needs one rotation period (here one tick) to sweep 360 degrees, so at speed the ego moves
v*T (0.7 m at 14 m/s) while the scan is taken. Point i was measured at time fraction f_i of the sweep (the
points are emitted in time order, so f follows the unwrapped azimuth); `deskew` expresses all points in the
sensor frame of the END of the sweep with the speed and yaw rate of the IMU / wheel odometry (no truth).
"""
from __future__ import annotations

from collections import deque

import numpy as np


def sweep_fraction(scan: np.ndarray) -> np.ndarray:
    """Time fraction in [0, 1] of every point from the unwrapped azimuth (monotone along the emission order)."""
    az = np.unwrap(np.arctan2(scan[:, 1], scan[:, 0]))
    span = az[-1] - az[0]
    if len(scan) < 2 or abs(span) < 1e-3:
        return np.zeros(len(scan))
    return np.clip((az - az[0]) / span, 0.0, 1.0)


def deskew(scan: np.ndarray, v: float, r: float, period: float, sign: float = 1.0) -> np.ndarray:
    """Motion-compensate to the end of the sweep. The sensor moved forward v*(1-f)*period and turned
    r*(1-f)*period since point i was taken; sign flips the convention (`sign=-1`) when the scan transform is
    stamped at the START of the sweep. Constant-velocity, constant-yaw-rate model."""
    if abs(v) < 0.2 and abs(r) < 0.01:
        return scan
    f = sweep_fraction(scan)
    tau = sign * (1.0 - f) * period                    # time between the measurement and the reference
    dpsi = r * tau
    # sensor pose at measurement time in the reference frame: back by v*tau along x (+ y drift from the turn)
    dx = -v * tau * np.cos(0.5 * dpsi)
    dy = v * tau * np.sin(0.5 * dpsi)
    c, s = np.cos(-dpsi), np.sin(-dpsi)                # yaw-right is + in the stack frame: undo the heading change
    out = scan.copy()
    out[:, 0] = c * scan[:, 0] - s * scan[:, 1] + dx
    out[:, 1] = s * scan[:, 0] + c * scan[:, 1] + dy
    return out


class PoseHistory:
    """Short history of the EKF pose per tick, to apply a measurement that arrives k ticks late: the innovation
    is taken against the pose the filter had when the sensor data was taken, then added to the current state."""

    def __init__(self, n: int = 16) -> None:
        self._h: deque = deque(maxlen=n)

    def push(self, k: int, x: float, y: float, psi: float) -> None:
        self._h.append((k, x, y, psi))

    def at(self, k: int):
        for e in reversed(self._h):
            if e[0] == k:
                return e[1:]
        return None


def extrinsics(cfg) -> dict:
    """Mounting of the rig from SensorConfig (actor origin frame; x forward, y right, z up)."""
    return {"camera": (cfg.cam_x, 0.0, cfg.cam_z), "lidar": (0.0, 0.0, cfg.lidar_z)}


__all__ = ["sweep_fraction", "deskew", "PoseHistory", "extrinsics"]
