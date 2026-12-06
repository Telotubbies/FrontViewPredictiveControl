"""Geometric fallback controllers (ALGORITHM §4.1, §4.2), in the CARLA sign convention.

Pure Pursuit [R-Coulter1992]: delta = atan(2 L_eff y_g / l_d^2), goal point y_g > 0 to the right,
with the understeer-corrected wheelbase L_eff = L + K v^2 and a rear-slip heading bias.
Stanley [R-Hoffmann2007], mirrored to our convention, with curvature feed-forward:
    delta = atan(L kappa) - (e_psi + atan(k e_y / (k_s + v)))      (front-axle errors)

[SIM-SURROGATE] Controller laws only; the vehicle, lane estimate and disturbances are surrogate
models, not identified hardware.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from adas.control.common import LateralInput
from adas.core.mathutil import clamp
from adas.core.types import LateralCmd, LatSource, VehicleParams
from adas.vehicle.kinematic import feedforward_steer
from adas.vehicle.plant import effective_wheelbase, rear_slip_drift


@dataclass(frozen=True, slots=True)
class PurePursuitConfig:
    k_lookahead: float = 0.6     # [s]
    ld_min: float = 4.0          # [m]
    ld_max: float = 25.0         # [m]


@dataclass(frozen=True, slots=True)
class StanleyConfig:
    k_gain: float = 1.5          # [1/s]
    k_soft: float = 1.0          # [m/s]
    use_feedforward: bool = True


def lookahead_distance(v: float, cfg: PurePursuitConfig) -> float:
    return clamp(cfg.k_lookahead * v + cfg.ld_min, cfg.ld_min, cfg.ld_max)


def pure_pursuit_step(inp: LateralInput, p: VehicleParams, cfg: PurePursuitConfig) -> LateralCmd:
    ld = lookahead_distance(inp.v, cfg)
    goal = inp.path.point_at(inp.rear.s + ld)
    dx, dy = goal.x - inp.x_rear, goal.y - inp.y_rear
    c, s = math.cos(inp.psi), math.sin(inp.psi)
    x_g, y_g = c * dx + s * dy, -s * dx + c * dy
    d2 = x_g * x_g + y_g * y_g
    if d2 < 1e-6:
        return LateralCmd(0.0, LatSource.PURE_PURSUIT, ok=False, diag="goal at vehicle")
    delta = math.atan(2.0 * p.wheelbase * y_g / d2)
    return LateralCmd(clamp(delta, -p.delta_max, p.delta_max), LatSource.PURE_PURSUIT)


def stanley_step(inp: LateralInput, p: VehicleParams, cfg: StanleyConfig) -> LateralCmd:
    f = inp.front
    ff = feedforward_steer(f.kappa, p.wheelbase) if cfg.use_feedforward else 0.0
    delta = ff - (f.e_psi + math.atan(cfg.k_gain * f.e_y / (cfg.k_soft + inp.v)))
    return LateralCmd(clamp(delta, -p.delta_max, p.delta_max), LatSource.STANLEY)


def pure_pursuit_lane(e_y: float, e_psi: float, kappa: float, v: float, p: VehicleParams,
                      cfg: PurePursuitConfig) -> LateralCmd:
    """Pure Pursuit on a LANE ESTIMATE only (no map, no absolute pose) - the DEGRADED/MRM fallback
    that can run on a dead-reckoned estimate (SAF-05). Lane centre in the vehicle frame
    (x forward, y right, rear axle), small-angle second-order expansion:
        y_c(x) ~= -e_y - e_psi x + kappa x^2 / 2
    goal point at arc length l_d ~= x_g; delta = atan(2 L y_g / (x_g^2 + y_g^2)).

    Steady-state feed-forward: L is the understeer-corrected wheelbase L_eff = L + K v^2 (the
    kinematic law then matches the dynamic plant's steady yaw) and the heading term carries the
    rear-axle slip drift, e_psi_ff = e_psi + v_y_rear / v. Without either term the fallback
    understeers wide in a curve: measured [SIM-SURROGATE] steady |e_y| 0.66 m on R100 at 60 km/h
    falls to 0.03 m, which removes the a_y spike when the MPC takes back over."""
    if not all(math.isfinite(z) for z in (e_y, e_psi, kappa, v)):
        return LateralCmd(0.0, LatSource.PURE_PURSUIT, ok=False, diag="non-finite lane")
    x_g = lookahead_distance(v, cfg)
    slip = rear_slip_drift(v, kappa, p, True) / v if v > 0.0 else 0.0
    y_g = -e_y - (e_psi + slip) * x_g + 0.5 * kappa * x_g * x_g
    wb = effective_wheelbase(v, p, True)
    delta = math.atan(2.0 * wb * y_g / (x_g * x_g + y_g * y_g))
    return LateralCmd(clamp(delta, -p.delta_max, p.delta_max), LatSource.PURE_PURSUIT)
