"""Safety envelope (STATE_CONTROL_DESIGN §5.1 priority 4) - pure clamps.

Two layers, applied in this order by the arbiter:
  comfort   : nominal + ACC longitudinal demand only: a in [a_comf_min, a_comf_max],
              da/dt in [-j_brake, j_max] relative to the previous command. AEB / FAULT bypass it.
  physical  : always, last: a in [-mu g, a_max]; |delta| <= delta_max * g(v);
              |d delta| <= delta_rate_max dt (the FAULT hold keeps delta_prev).
  comfort_delta (nominal steering only, before physical): |d a_y/dt| <= j_lat_max.
Speed-dependent steering bound g(v): road-wheel angle whose steady kinematic lateral
acceleration v^2 tan(delta)/L equals a_y_env (well above the planner's 2.5 m/s^2 comfort cap,
below mu g):   delta_lim(v) = min(delta_max, atan(a_y_env L / v^2)).

What the jerk fields limit (checked, not assumed):
  j_max / j_brake bound the LONGITUDINAL command rate in comfort_accel (rising / falling).
  They do NOT bound lateral jerk: a_y = v^2 tan(delta)/L, and the actuator rate alone allows
  |d a_y/dt| ~ 190 m/s^3 at 30 m/s. j_lat_max = 5.0 m/s^3 is the UN R79 rev4 / UN R171 lateral-jerk
  target (as read, NOT certified), which limits the MOVING AVERAGE over t_jerk_window = 0.5 s.
  The mean jerk over a window is (a_y(t) - a_y(t - 0.5 s)) / 0.5, so the exact discrete form is
      |a_y(delta_t) - a_y(delta_{t-W})| <= j_lat_max * t_jerk_window   (W = 0.5 s / dt ticks),
  checked against every window that ends at the current tick. comfort_delta() enforces it in
  tan(delta) (exact for the kinematic a_y). A per-tick rate bound at 5 m/s^3 would be ~10x
  stricter than the rule and was measured to make the MPC ring/leave the lane on step-curvature
  roads (STR-*-step, test_observer_removes_understeer_bias_on_arc).
  The window bound is a COMFORT-layer limit for nominal system steering only (ENGAGED / DEGRADED,
  not an emergency manoeuvre): the driver's own steering, EVADE, MRM and FAULT bypass it, like AEB
  bypasses comfort_accel. Holding delta_prev is always allowed, so the bound never forces motion.
  It is NOT in the physical layer: a last-resort clamp must never stop the vehicle following the
  road. Only the kinematic term is bounded (the a_y change from speed change is not). [SIM-SURROGATE]
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from adas.core.mathutil import clamp, rate_limit
from adas.core.types import VehicleParams

G = 9.81


@dataclass(frozen=True, slots=True)
class EnvelopeConfig:
    a_comf_min: float = -3.5
    a_comf_max: float = 2.0
    j_max: float = 2.5              # [m/s^3] comfort jerk, rising accel (nominal only)
    j_brake: float = 5.0            # [m/s^3] falling accel: braking onset is not slowed as much
    a_y_env: float = 6.0            # [m/s^2] steering envelope (above comfort, below mu g)
    j_lat_max: float = 5.0          # [m/s^3] mean lateral jerk target (UN R79/R171, as read)
    t_jerk_window: float = 0.5      # [s] averaging window of j_lat_max (UN R79/R171, as read)


def delta_limit(v: float, p: VehicleParams, cfg: EnvelopeConfig) -> float:
    wheelbase = p.l_f + p.l_r
    if v <= 1e-3:
        return p.delta_max
    return min(p.delta_max, math.atan(cfg.a_y_env * wheelbase / (v * v)))


def lateral_delta_rate(v: float, p: VehicleParams, cfg: EnvelopeConfig,
                       delta_abs: float | None = None) -> float:
    """Max |d delta/dt| [rad/s] keeping the kinematic |d a_y/dt| <= cfg.j_lat_max.

    From a_y = v^2 tan(delta)/L: |d a_y/dt| = v^2 |delta_dot| / (L cos^2 delta). delta_abs is the
    largest |delta| over the step (default delta_max, the worst case over every command).
    Infinite at standstill; there the actuator delta_rate_max applies.
    """
    if v <= 1e-3:
        return math.inf
    d = p.delta_max if delta_abs is None else min(abs(delta_abs), p.delta_max)
    return cfg.j_lat_max * (p.l_f + p.l_r) * math.cos(d) ** 2 / (v * v)


def jerk_window_ticks(dt: float, cfg: EnvelopeConfig) -> int:
    """Number of control ticks W in the lateral-jerk averaging window (>= 1)."""
    return max(1, round(cfg.t_jerk_window / dt))


def comfort_delta(delta: float, delta_prev: float, delta_window_start: float | None, v: float,
                  p: VehicleParams, cfg: EnvelopeConfig) -> float:
    """Clamp a nominal steering target so the 0.5 s mean lateral jerk stays <= j_lat_max.

    delta_window_start is the APPLIED steering W ticks ago (None: not enough history -> no bound).
    Kinematic a_y = v^2 tan(delta)/L, so the bound is |tan(delta) - tan(delta_window_start)| <=
    j_lat_max t_jerk_window L / v^2; the interval is widened to include delta_prev (hold allowed).
    """
    if delta_window_start is None or v <= 1e-3:
        return delta
    half = cfg.j_lat_max * cfg.t_jerk_window * (p.l_f + p.l_r) / (v * v)
    t0 = math.tan(clamp(delta_window_start, -p.delta_max, p.delta_max))
    lo = min(math.atan(t0 - half), delta_prev)
    hi = max(math.atan(t0 + half), delta_prev)
    return clamp(delta, lo, hi)


def comfort_accel(a: float, a_prev: float, dt: float, cfg: EnvelopeConfig) -> float:
    a = clamp(a, cfg.a_comf_min, cfg.a_comf_max)
    step = (cfg.j_max if a > a_prev else cfg.j_brake) * dt
    return rate_limit(a_prev, a, step)


def physical_accel(a: float, p: VehicleParams) -> float:
    return clamp(a, -p.mu * G, p.a_max)


def physical_delta(delta: float, delta_prev: float, v: float, dt: float, p: VehicleParams,
                   cfg: EnvelopeConfig) -> float:
    stepped = rate_limit(delta_prev, delta, p.delta_rate_max * dt)
    lim = delta_limit(v, p, cfg)
    return clamp(stepped, -lim, lim)
