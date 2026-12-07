"""[SIM-SURROGATE] Quintic (minimum-jerk) lateral reference for lane changes and evasions.

The reference offset is a function of elapsed time (reparameterise with s = s0 + v (t - t0) on a
constant-speed segment):

    e_y_ref(t) = e0 + (e1 - e0) p5(tau),   tau = clamp((t - t0) / T, 0, 1)
    p5(tau)    = 10 tau^3 - 15 tau^4 + 6 tau^5

p5 has zero first and second derivative at both ends, so position, lateral speed and lateral
acceleration are continuous at the manoeuvre boundaries. Its peak second derivative is
10 sqrt(3)/3 / T^2 ~= 5.7735 / T^2, hence the duration is chosen as

    T = max(t_min, sqrt(PEAK * |e1 - e0| / a_y_max))

so the planned peak lateral acceleration is <= a_y_max. This module only generates a reference;
whether the plant tracks it is the MPC's job (the MPC tracks e_y - e_y_ref). Every number here is
a PROPOSED surrogate value, not a validated comfort calibration.

Lane-change lateral-acceleration budget (design target, NOT certified): UN R79 Category C allows
at most 1.0 m/s^2 of additional lateral acceleration on top of the acceleration needed to follow
the lane curvature. lane_curvature_ay() is that curvature demand, v^2 |kappa|, and

    lane_change_ay_limit(v, kappa) = v^2 |kappa| + cfg.a_y_lc     (a_y_lc = 1.0 m/s^2, PROPOSED)

is the total budget, with kappa the path curvature at the manoeuvre. The quintic manoeuvre is the
*additional* component, so its peak stays at cfg.a_y_lc and plan_lane_change_checked() verifies
the total |a_y| stays inside the budget: the vehicle never spends more than 1.0 m/s^2 on the lane
change itself, whatever the lane curvature. Evasions use the separate, higher a_y_evade limit
(PROPOSED 4.0 m/s^2) and are not bound by the lane-change budget.

Timing envelope (design target, NOT certified): UN R79 Category C requires the lateral movement to
complete in less than 5 s, so plan_lane_change_checked() returns None when the shortest duration
that meets the a_y budget exceeds cfg.t_max (PROPOSED 5.0 s) and the caller must refuse the
change.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

PEAK_QUINTIC_ACCEL = 10.0 * math.sqrt(3.0) / 3.0   # ~= 5.7735, max |p5''| for |delta| = 1

_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class LaneChangeConfig:
    lane_width: float = 3.5      # [m] PROPOSED lane width (road model)
    a_y_lc: float = 1.0          # [m/s^2] PROPOSED lane change allowance ADDED to v^2|kappa|
    a_y_evade: float = 4.0       # [m/s^2] PROPOSED emergency limit (below envelope a_y_env=6)
    a_y_abort: float = 2.0       # [m/s^2] PROPOSED abort-return limit (see plan_lane_change)
    k_track: float = 0.85        # [-] share of a_y_lc planned; the rest covers tracking overshoot
                                 #     (measured 1.09-1.13x on the LC-* runs) [SIM-SURROGATE]
    t_min: float = 2.0           # [s] PROPOSED minimum manoeuvre duration
    t_max: float = 5.0           # [s] PROPOSED maximum manoeuvre duration (UN R79 Cat C: < 5 s)


@dataclass(frozen=True, slots=True)
class LaneChangePlan:
    """One lateral manoeuvre: offset0 at t0 -> offset1 at t0 + duration."""
    t0: float
    duration: float
    offset0: float
    offset1: float
    peak_ay: float               # planned max |d^2 e_y_ref / dt^2| [m/s^2]
    rate0: float = 0.0           # d e_y_ref/dt at t0 [m/s] (replan from a moving reference)
    accel0: float = 0.0          # d^2 e_y_ref/dt^2 at t0 [m/s^2]


def _check_ay(a_y_max: float) -> None:
    if not (math.isfinite(a_y_max) and a_y_max > 0.0):
        raise ValueError(f"a_y_max must be finite and > 0, got {a_y_max!r}")


def lane_curvature_ay(v: float, kappa: float) -> float:
    """v^2 |kappa| [m/s^2]: the lateral acceleration needed just to follow the lane."""
    return max(0.0, v) ** 2 * abs(kappa)


def lane_change_ay_limit(v: float, kappa: float,
                         cfg: LaneChangeConfig) -> float:
    """Total lane-change |a_y| budget: v^2 |kappa| (lane) + a_y_lc (additional) [m/s^2].

    Aligned with UN R79 Category C, which allows at most 1.0 m/s^2 of additional lateral
    acceleration on top of the lane-curvature demand (not certified). `kappa` is the path
    curvature at the manoeuvre [1/m] in the y-right / clockwise-positive convention.
    """
    return lane_curvature_ay(v, kappa) + cfg.a_y_lc


def manoeuvre_duration(delta: float, a_y_max: float,
                       cfg: LaneChangeConfig) -> float:
    """Shortest quintic duration whose peak lateral acceleration is <= a_y_max."""
    _check_ay(a_y_max)
    if not math.isfinite(delta):
        raise ValueError(f"delta must be finite, got {delta!r}")
    return max(cfg.t_min, math.sqrt(PEAK_QUINTIC_ACCEL * abs(delta) / a_y_max))


def planned_lc_ay(delta: float, cfg: LaneChangeConfig) -> float:
    """Planned lane-change peak a_y: k_track * a_y_lc, raised only as far as t_max needs."""
    return min(cfg.a_y_lc, max(cfg.k_track * cfg.a_y_lc,
                               PEAK_QUINTIC_ACCEL * abs(delta) / (cfg.t_max * cfg.t_max)))


def feasible_duration(delta: float, a_y_max: float,
                      cfg: LaneChangeConfig) -> float | None:
    """Duration in [t_min, t_max] meeting the a_y bound, or None when the change must be refused.

    A longer duration always lowers the peak, so the shortest duration above is also the smallest
    one; if it already exceeds t_max no admissible duration exists (aligned with UN R79 Cat C's
    "complete in less than 5 s" for lane changes, not certified).
    """
    duration = manoeuvre_duration(delta, a_y_max, cfg)
    return duration if duration <= cfg.t_max + _EPS else None


_PEAK_SAMPLES = 201          # tau grid for the peak |accel| of a general quintic
_DURATION_STEP = 1.05        # duration growth factor while searching a feasible general quintic
_DURATION_CAP = 4.0          # search limit as a multiple of t_max


def plan_lane_change(t0: float, offset0: float, offset1: float, a_y_max: float,
                     cfg: LaneChangeConfig, rate0: float = 0.0,
                     accel0: float = 0.0) -> LaneChangePlan:
    """Build a plan between two lateral offsets (metres, y right).

    rate0/accel0 are the reference's lateral speed and acceleration at t0 when an active plan is
    REPLANNED (abort, retarget). The quintic then starts continuous in offset, rate and accel
    (previously it restarted at rest, a reference-rate step that the tracker turned into a
    3.4-3.7 m/s^2 a_y peak on LC-abort-straight-90 [SIM-SURROGATE measured]). The duration is the
    shortest (>= t_min, 5 % steps) whose sampled peak |accel| <= max(a_y_max, |accel0|).

    An abort mid-change carries the lateral speed toward the target lane, so the return
    overshoots before it reverses; only a higher limit shrinks the overshoot. Measured on
    LC-abort-straight-90 at the abort (offset 1.32 m, rate 1.41 m/s) [SIM-SURROGATE]: peak
    reference offset 3.40 m at 1.0 m/s^2, 2.29 m at 2.0, 1.81 m at 4.0. The pipeline therefore
    replans an abort with cfg.a_y_abort (PROPOSED, not a regulatory value), not a_y_lc."""
    delta = offset1 - offset0
    duration = manoeuvre_duration(delta, a_y_max, cfg)
    if rate0 == 0.0 and accel0 == 0.0:
        peak_ay = PEAK_QUINTIC_ACCEL * abs(delta) / (duration * duration)
        return LaneChangePlan(t0, duration, offset0, offset1, peak_ay)
    if not (math.isfinite(rate0) and math.isfinite(accel0)):
        raise ValueError(f"rate0/accel0 must be finite, got {rate0!r}, {accel0!r}")
    limit = max(a_y_max, abs(accel0)) + _EPS
    while True:
        plan = LaneChangePlan(t0, duration, offset0, offset1, 0.0, rate0, accel0)
        peak = max(abs(accel_at(plan, t0 + duration * i / (_PEAK_SAMPLES - 1)))
                   for i in range(_PEAK_SAMPLES))
        if peak <= limit or duration >= _DURATION_CAP * cfg.t_max:
            return replace(plan, peak_ay=peak)
        duration *= _DURATION_STEP


def total_lateral_accel(plan: LaneChangePlan, v: float, kappa: float) -> float:
    """|a_y| the manoeuvre asks of the vehicle: v^2 |kappa| (lane) + |plan peak| [m/s^2]."""
    return lane_curvature_ay(v, kappa) + abs(plan.peak_ay)


def plan_lane_change_checked(t0: float, offset0: float, offset1: float, v: float, kappa: float,
                             cfg: LaneChangeConfig) -> LaneChangePlan | None:
    """Plan a lane change whose TOTAL |a_y| stays inside v^2|kappa| + a_y_lc, else None.

    The manoeuvre component gets at most the a_y_lc additional allowance (planned_lc_ay) and the lane-curvature
    demand v^2|kappa| is accounted separately, so the total is bounded by lane_change_ay_limit()
    (aligned with UN R79 Cat C, not certified). None means the change must be refused: the
    shortest admissible duration exceeds cfg.t_max (< 5 s for a lane change, UN R79 Cat C).
    """
    if not (math.isfinite(v) and math.isfinite(kappa)):
        return None
    if feasible_duration(offset1 - offset0, cfg.a_y_lc, cfg) is None:
        return None
    plan = plan_lane_change(t0, offset0, offset1, planned_lc_ay(offset1 - offset0, cfg), cfg)
    total = total_lateral_accel(plan, v, kappa)
    if not math.isfinite(total) or total > lane_change_ay_limit(v, kappa, cfg) + _EPS:
        return None
    return plan


def _tau(plan: LaneChangePlan, t: float) -> float:
    return min(1.0, max(0.0, (t - plan.t0) / plan.duration))


def _general(plan: LaneChangePlan) -> bool:
    return plan.rate0 != 0.0 or plan.accel0 != 0.0


def _coeffs(plan: LaneChangePlan) -> tuple[float, float, float, float, float]:
    """p(tau) = c1 tau + .. + c5 tau^5 (metres) with p(0)=0, p'(0)=V, p''(0)=A, p(1)=D,
    p'(1)=p''(1)=0, where V = rate0 T and A = accel0 T^2 (tau = (t - t0)/T)."""
    big_t = plan.duration
    d, v, a = plan.offset1 - plan.offset0, plan.rate0 * big_t, plan.accel0 * big_t * big_t
    return (v, 0.5 * a, 10.0 * d - 6.0 * v - 1.5 * a, -15.0 * d + 8.0 * v + 1.5 * a,
            6.0 * d - 3.0 * v - 0.5 * a)


def offset_at(plan: LaneChangePlan, t: float) -> float:
    tau = _tau(plan, t)
    if _general(plan):
        c1, c2, c3, c4, c5 = _coeffs(plan)
        return plan.offset0 + tau * (c1 + tau * (c2 + tau * (c3 + tau * (c4 + tau * c5))))
    p = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))   # Horner form of p5
    return plan.offset0 + (plan.offset1 - plan.offset0) * p


def rate_at(plan: LaneChangePlan, t: float) -> float:
    """d e_y_ref / dt [m/s] (feed-forward lateral speed; 0 outside the manoeuvre)."""
    tau = _tau(plan, t)
    if _general(plan):
        if tau >= 1.0:
            return 0.0
        c1, c2, c3, c4, c5 = _coeffs(plan)
        return (c1 + tau * (2 * c2 + tau * (3 * c3 + tau * (4 * c4 + tau * 5 * c5)))) / plan.duration
    dp = 30.0 * tau * tau * (1.0 - 2.0 * tau + tau * tau) / plan.duration
    return (plan.offset1 - plan.offset0) * dp


def accel_at(plan: LaneChangePlan, t: float) -> float:
    """d^2 e_y_ref / dt^2 [m/s^2] (feed-forward lateral acceleration)."""
    tau = _tau(plan, t)
    if _general(plan):
        if tau >= 1.0:
            return 0.0
        _, c2, c3, c4, c5 = _coeffs(plan)
        return (2 * c2 + tau * (6 * c3 + tau * (12 * c4 + tau * 20 * c5))) / plan.duration ** 2
    ddp = 60.0 * tau * (1.0 - 3.0 * tau + 2.0 * tau * tau) / (plan.duration * plan.duration)
    return (plan.offset1 - plan.offset0) * ddp
