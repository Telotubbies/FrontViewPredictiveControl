"""Discrete LQR on the exact-ZOH lateral error model (unit-test oracle for the MPC, §4.3).

Deviation coordinates about the curvature equilibrium x_eq = [0, 0, delta_ff], u_eq = delta_ff.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are

from adas.control.common import LateralInput
from adas.core.mathutil import clamp
from adas.core.types import LateralCmd, LatSource, VehicleParams
from adas.vehicle.kinematic import ErrorModel, lateral_error_model
from adas.vehicle.plant import effective_wheelbase, rear_slip_drift

V_MIN_MODEL = 1.0  # [m/s] below this the error model is degenerate (b -> 0)
NUMERIC_ERRORS = (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError,
                  ZeroDivisionError)  # what a degenerate model/weight can throw at us


@dataclass(frozen=True, slots=True)
class LqrConfig:
    q_ey: float = 1.0 / 0.25 ** 2      # Bryson: 0.25 m acceptable lateral error
    q_epsi: float = 1.0 / 0.05 ** 2    # 0.05 rad (~3 deg) acceptable heading error
    q_delta: float = 0.0
    r_u: float = 1.0 / 0.1 ** 2        # 0.1 rad acceptable steering deviation
    dt: float = 0.05
    understeer_comp: bool = True       # model uses L_eff = L + K v^2

    def Q(self) -> np.ndarray:
        return np.diag([self.q_ey, self.q_epsi, self.q_delta])


def lqr_gain(m: ErrorModel, cfg: LqrConfig) -> tuple[np.ndarray, np.ndarray]:
    """Returns (K [1x3], P [3x3]) for u~ = -K x~."""
    B = m.B.reshape(3, 1)
    P = solve_discrete_are(m.A, B, cfg.Q(), np.array([[cfg.r_u]]))
    K = np.linalg.solve(cfg.r_u + B.T @ P @ B, B.T @ P @ m.A)
    return K, P


def lqr_step(inp: LateralInput, p: VehicleParams, cfg: LqrConfig) -> LateralCmd:
    """One gain-scheduled step. Never raises: a failed model/solve returns ok=False + hold."""
    u_hold = clamp(inp.delta_meas if math.isfinite(inp.delta_meas) else 0.0,
                   -p.delta_max, p.delta_max)
    try:
        v = max(inp.v, V_MIN_MODEL)
        m = lateral_error_model(v, inp.rear.kappa, effective_wheelbase(v, p, cfg.understeer_comp),
                                p.tau_delta, cfg.dt)
        K, _ = lqr_gain(m, cfg)
        e_psi_ss = -rear_slip_drift(v, inp.rear.kappa, p, cfg.understeer_comp) / v  # as MPC
        x_dev = np.array([inp.rear.e_y, inp.rear.e_psi - e_psi_ss, inp.delta_meas - m.delta_ff])
        u = m.delta_ff - float((K @ x_dev).item())
    except NUMERIC_ERRORS as exc:
        return LateralCmd(u_hold, LatSource.LQR, ok=False, diag=f"lqr {exc!r}")
    if not math.isfinite(u):
        return LateralCmd(u_hold, LatSource.LQR, ok=False, diag="lqr non-finite command")
    return LateralCmd(clamp(u, -p.delta_max, p.delta_max), LatSource.LQR)
