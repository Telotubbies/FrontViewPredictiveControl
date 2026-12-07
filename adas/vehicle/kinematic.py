"""Controller-side vehicle model: kinematic bicycle and the exact ZOH lateral error model.

Error model (ALGORITHM_AND_MATHEMATICAL_FOUNDATIONS §2.2 v2), state x = [e_y, e_psi, delta]:
    e_y'   = v e_psi
    e_psi' = -kappa^2 v e_y + b (delta - delta_ff),   b = v / (L cos^2 delta_ff),  delta_ff = atan(L kappa)
    delta' = (u - delta) / tau
Discretised exactly (ZOH on u and on the affine term) with one matrix exponential.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from adas.core.mathutil import require_finite


def kinematic_yaw_rate(v: float, delta: float, wheelbase: float) -> float:
    return v * math.tan(delta) / wheelbase


def feedforward_steer(kappa: float, wheelbase: float) -> float:
    return math.atan(wheelbase * kappa)


@dataclass(frozen=True)
class ErrorModel:
    Ac: np.ndarray
    Bc: np.ndarray
    wc: np.ndarray
    A: np.ndarray
    B: np.ndarray
    w: np.ndarray
    delta_ff: float


def lateral_error_model(v: float, kappa: float, wheelbase: float, tau_delta: float,
                        dt: float) -> ErrorModel:
    require_finite("lateral_error_model", v, kappa, wheelbase, tau_delta, dt)
    if wheelbase <= 0 or tau_delta <= 0 or dt <= 0:
        raise ValueError("lateral_error_model: wheelbase, tau_delta, dt must be > 0")
    d_ff = feedforward_steer(kappa, wheelbase)
    b = v / (wheelbase * math.cos(d_ff) ** 2)
    Ac = np.array([[0.0, v, 0.0],
                   [-(kappa ** 2) * v, 0.0, b],
                   [0.0, 0.0, -1.0 / tau_delta]])
    Bc = np.array([0.0, 0.0, 1.0 / tau_delta])
    wc = np.array([0.0, -b * d_ff, 0.0])
    M = np.zeros((5, 5))
    M[:3, :3] = Ac
    M[:3, 3] = Bc
    M[:3, 4] = wc
    E = expm(M * dt)
    return ErrorModel(Ac, Bc, wc, E[:3, :3], E[:3, 3].copy(), E[:3, 4].copy(), d_ff)
