"""Surrogate plant: dynamic single-track model with deliberate mismatch vs the controller model.

Mismatch vs the kinematic controller model: tyre slip (linear cornering stiffness), yaw inertia,
steering first-order lag + rate limit + saturation, longitudinal lag, drag, rolling resistance,
friction-limited braking, no reverse. Below v_kinematic the lateral motion is kinematic to avoid
the 1/v singularity of the slip-angle model [R02].

[SIM-SURROGATE] This is NOT CARLA Chaos physics; parameters are not identified.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from adas.core.mathutil import clamp, require_finite
from adas.core.types import ActuatorCmd, VehicleParams

G = 9.81
MAX_SUBSTEP = 0.005  # [s] internal integration step


@dataclass(frozen=True, slots=True)
class PlantState:
    x: float = 0.0       # CoG position [m]
    y: float = 0.0
    psi: float = 0.0     # yaw [rad]
    v: float = 0.0       # longitudinal body speed v_x [m/s]
    v_y: float = 0.0     # lateral body speed [m/s], > 0 right
    r: float = 0.0       # yaw rate [rad/s], > 0 clockwise (right turn)
    delta: float = 0.0   # actual road-wheel angle [rad]
    a: float = 0.0       # actual longitudinal drive/brake acceleration [m/s^2]
    t: float = 0.0


def understeer_gradient(p: VehicleParams) -> float:
    """K [rad s^2/m]: steady state r = v delta / (L + K v^2)."""
    return p.mass / p.wheelbase * (p.l_r / p.c_front - p.l_f / p.c_rear)


def effective_wheelbase(v: float, p: VehicleParams, enabled: bool = True) -> float:
    """Understeer-corrected wheelbase L_eff = L + K v^2 for KINEMATIC control models: the
    kinematic model with L_eff reproduces the dynamic bicycle's steady-state yaw rate
    r = v delta / (L + K v^2). Transient yaw dynamics are still NOT modelled (TDR, M8 a_y).
    K comes from VehicleParams, i.e. nominal - to be identified on the real plant (M9)."""
    if not enabled:
        return p.wheelbase
    return p.wheelbase + max(0.0, understeer_gradient(p)) * v * v


def rear_slip_drift(v: float, kappa: float, p: VehicleParams, enabled: bool = True) -> float:
    """Steady-state rear-axle lateral drift rate [m/s] (y right) while cornering at curvature
    kappa: the rear tyres carry F_yr = m a_y l_f / L at slip alpha_r = F_yr / C_r, so the rear
    axle crabs OUTWARD at v alpha_r. Kinematic models assume zero rear slip; this is the known
    part of their e_y disturbance (the observer estimates only the residual). Nominal params."""
    if not enabled:
        return 0.0
    return -v * p.mass * p.l_f * v * v * kappa / (p.wheelbase * p.c_rear)


def rear_axle_pose(s: PlantState, p: VehicleParams) -> tuple[float, float, float]:
    return s.x - p.l_r * math.cos(s.psi), s.y - p.l_r * math.sin(s.psi), s.psi


def front_axle_pose(s: PlantState, p: VehicleParams) -> tuple[float, float, float]:
    return s.x + p.l_f * math.cos(s.psi), s.y + p.l_f * math.sin(s.psi), s.psi


def _resistance(v: float, p: VehicleParams) -> float:
    return p.drag_coeff * v * v + (p.rolling_accel if v > 0.0 else 0.0)


def _deriv(z: np.ndarray, d_cmd: float, a_cmd: float, p: VehicleParams, kin: bool) -> np.ndarray:
    x, y, psi, v, v_y, r, delta, a = z
    d_delta = clamp((d_cmd - delta) / p.tau_delta, -p.delta_rate_max, p.delta_rate_max)
    d_a = (a_cmd - a) / p.tau_accel
    if kin:
        r = v * math.tan(delta) / p.wheelbase
        v_y = p.l_r * r
        dv, dv_y, dr = a - _resistance(v, p), 0.0, 0.0
    else:
        alpha_f = delta - (v_y + p.l_f * r) / v
        alpha_r = -(v_y - p.l_r * r) / v
        f_yf = p.c_front * alpha_f
        f_yr = p.c_rear * alpha_r
        dv = a - _resistance(v, p) + v_y * r - f_yf * math.sin(delta) / p.mass
        dv_y = (f_yf * math.cos(delta) + f_yr) / p.mass - v * r
        dr = (p.l_f * f_yf * math.cos(delta) - p.l_r * f_yr) / p.i_z
    dx = v * math.cos(psi) - v_y * math.sin(psi)
    dy = v * math.sin(psi) + v_y * math.cos(psi)
    return np.array([dx, dy, r, dv, dv_y, dr, d_delta, d_a])


def _substep(z: np.ndarray, d_cmd: float, a_cmd: float, p: VehicleParams, h: float) -> np.ndarray:
    kin = z[3] < p.v_kinematic
    if kin:  # algebraic lateral states in kinematic mode
        z = z.copy()
        z[5] = z[3] * math.tan(z[6]) / p.wheelbase
        z[4] = p.l_r * z[5]
    k1 = _deriv(z, d_cmd, a_cmd, p, kin)
    k2 = _deriv(z + 0.5 * h * k1, d_cmd, a_cmd, p, kin)
    k3 = _deriv(z + 0.5 * h * k2, d_cmd, a_cmd, p, kin)
    k4 = _deriv(z + h * k3, d_cmd, a_cmd, p, kin)
    z = z + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    if z[3] <= 0.0:  # no reverse: hold at standstill
        z[3], z[4], z[5] = 0.0, 0.0, 0.0
        z[7] = min(z[7], 0.0) if a_cmd <= 0.0 else z[7]
    if kin and z[3] < p.v_kinematic:
        z[5] = z[3] * math.tan(z[6]) / p.wheelbase
        z[4] = p.l_r * z[5]
    return z


def plant_step(s: PlantState, cmd: ActuatorCmd, p: VehicleParams, dt: float) -> PlantState:
    """Advance the plant by dt under a constant (ZOH) actuator command."""
    require_finite("plant_step command", cmd.delta, cmd.accel)
    if dt <= 0.0:
        raise ValueError("plant_step: dt must be > 0")
    d_cmd = clamp(cmd.delta, -p.delta_max, p.delta_max)
    a_cmd = clamp(cmd.accel, -p.mu * G, p.a_max)
    if cmd.hand_brake:
        a_cmd = -p.mu * G
    z = np.array([s.x, s.y, s.psi, s.v, s.v_y, s.r, s.delta, s.a], dtype=float)
    n = max(1, int(math.ceil(dt / MAX_SUBSTEP - 1e-9)))
    h = dt / n
    for _ in range(n):
        z = _substep(z, d_cmd, a_cmd, p, h)
    if not np.all(np.isfinite(z)):
        raise FloatingPointError("plant_step: state diverged")
    return replace(s, x=z[0], y=z[1], psi=z[2], v=z[3], v_y=z[4], r=z[5], delta=z[6], a=z[7],
                   t=s.t + dt)
