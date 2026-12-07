"""Speed reference (ALGORITHM §5.1, review H6): map-preview curve cap + braking envelope + jerk limit.

v_cap(s) = min_{s' in [s, s+d_prev]} sqrt( v_curve(s')^2 + 2 a_plan (s' - s) ),
v_curve(s') = sqrt(a_y_max / max(|kappa(s')|, eps)),  d_prev = v^2 / (2 a_plan) + v T_p + d_extra.
The braking envelope makes the reference start slowing early enough to reach v_curve AT the
curve entry with deceleration a_plan (< a_dec, the remainder absorbs the jerk-limit lag).
v_legal_max (optional) is a hard legal cap on v_ref. [SIM-SURROGATE]
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from adas.core.mathutil import clamp, require_finite
from adas.road.path import Path

_JERK_WINDOW = 0.5     # [s] averaging window of the lateral-jerk check (UN R79/R171, as read)
V_CAMERA_ONLY = 13.4   # cap when no map preview is available (review H6) [m/s]


@dataclass(frozen=True, slots=True)
class SpeedPlannerConfig:
    a_y_max: float = 2.3          # planned steady a_y [m/s^2]; 0.7 margin to the 3.0 CTL-09
                                  # limit for tracking + noise transients (M8: 2.5 -> 10-seed
                                  # peak 3.00 on R100 at 60 km/h; 2.3 -> 2.67) [SIM-SURROGATE]
    a_dec: float = 2.0            # comfort decel of the reference [m/s^2]
    a_plan_ratio: float = 0.75    # envelope uses a_plan = ratio * a_dec
    a_acc: float = 1.5            # comfort accel of the reference [m/s^2]
    j_max: float = 2.0            # reference jerk limit [m/s^3]
    k_v: float = 1.0              # reference speed-error gain [1/s]
    t_preview: float = 2.0        # T_p [s]
    d_extra: float = 10.0         # extra preview [m]
    preview_ds: float = 1.0       # preview sampling [m]
    eps_kappa: float = 1e-4
    v_camera_only: float = V_CAMERA_ONLY
    v_legal_max: float | None = None   # [m/s] hard legal cap on v_ref (None = no cap)
    j_kappa_cap: float | None = None   # [m/s^3] PROPOSED 2.5: |kappa(s+0.5 v)-kappa(s)| v^2/0.5 <=
                                       # this (map curvature steps; None = off, envelope unchanged)


@dataclass(frozen=True, slots=True)
class SpeedRef:
    v_ref: float
    a_ref: float
    v_target: float               # unfiltered min(v_set, v_limit, v_cap)


def _curvature_step_sq(path: Path, s: float, v: float, n: int, cfg: SpeedPlannerConfig) -> np.ndarray:
    """v^2 bound per preview sample from j_kappa_cap: the largest kappa change inside the 0.5 s
    window ahead of the sample (window length v * 0.5 at the current speed; shortcut: a slower
    car sees a shorter window, so the current-speed window is the conservative one)."""
    steps = int(math.ceil(_JERK_WINDOW * v / cfg.preview_ds))
    kk = path.kappa_profile(s, cfg.preview_ds, n + steps)   # signed: a sign flip is a full step
    dk = np.zeros(n)
    for j in range(1, steps + 1):
        dk = np.maximum(dk, np.abs(kk[j:j + n] - kk[:n]))
    return cfg.j_kappa_cap * _JERK_WINDOW / np.maximum(dk, cfg.eps_kappa)


def curve_speed_envelope(path: Path, s: float, v: float,
                         cfg: SpeedPlannerConfig) -> tuple[float, float]:
    """Return (v_cap, a_ff). a_ff = d(v_cap)/dt along the motion at the binding preview point,
    = -a_plan v / v_cap while the braking envelope binds (0 once inside the curve). Without this
    feed-forward a first-order reference lags the falling cap by ~ a_plan / k_v (measured
    1.5 m/s at R=50 m -> a_y 3.2 > 2.5 m/s^2). Preview samples are taken every preview_ds and
    each is credited one sample LESS distance, so the curve start is never seen late.
    Jerk lead: the jerk-limited reference needs t_j = a_plan / j_max to build up a_plan, so each
    sample is also credited v * t_j less distance (measured: without it v entered an R=100
    clothoid 0.5 m/s above the cap at 60 km/h -> a_y 3.2-3.3 > 3.0 m/s^2)."""
    require_finite("curve_speed_envelope", s, v)
    a_plan = cfg.a_plan_ratio * cfg.a_dec
    d_lead = v * a_plan / cfg.j_max
    d_prev = v * v / (2.0 * a_plan) + v * cfg.t_preview + cfg.d_extra + d_lead
    n = max(2, int(math.ceil(d_prev / cfg.preview_ds)) + 1)
    k = np.abs(path.kappa_profile(s, cfg.preview_ds, n))
    v_curve_sq = cfg.a_y_max / np.maximum(k, cfg.eps_kappa)
    if cfg.j_kappa_cap is not None:
        v_curve_sq = np.minimum(v_curve_sq, _curvature_step_sq(path, s, v, n, cfg))
    dist = np.maximum(cfg.preview_ds * (np.arange(n) - 1.0) - d_lead, 0.0)
    env = v_curve_sq + 2.0 * a_plan * dist
    i = int(np.argmin(env))
    cap = float(np.sqrt(env[i]))
    a_ff = -a_plan * v / cap if dist[i] > 0.0 and cap > 0.0 else 0.0
    return cap, a_ff


def curve_speed_cap(path: Path, s: float, v: float, cfg: SpeedPlannerConfig) -> float:
    return curve_speed_envelope(path, s, v, cfg)[0]


def target_speed(v_set: float, v_limit: float | None, v_cap: float | None,
                 v_camera_only: float = V_CAMERA_ONLY) -> float:
    """v_cap=None means no map preview -> camera-only cap applies (review H6)."""
    cands = [v_set, v_camera_only if v_cap is None else v_cap]
    if v_limit is not None:
        cands.append(v_limit)
    return max(0.0, min(cands))


def speed_ref_step(prev: SpeedRef, v_target: float, dt: float, cfg: SpeedPlannerConfig,
                   a_ff: float = 0.0) -> SpeedRef:
    """Jerk- and acceleration-limited tracking of v_target (never negative). a_ff (<= 0) is the
    target's own rate of change (curve_speed_envelope) - pass it only when the curve cap binds.
    v_legal_max, when set, is a hard cap on v_ref: it overrides the comfort jerk limit (a legal
    limit is not a comfort target), so a_ref is recomputed to match the clamped v_ref."""
    if cfg.v_legal_max is not None and cfg.v_legal_max < 0.0:
        raise ValueError("speed_ref_step: v_legal_max must be >= 0")
    a_des = clamp(min(a_ff, 0.0) + cfg.k_v * (v_target - prev.v_ref), -cfg.a_dec, cfg.a_acc)
    a = clamp(a_des, prev.a_ref - cfg.j_max * dt, prev.a_ref + cfg.j_max * dt)
    v = prev.v_ref + a * dt
    if v < 0.0:
        v, a = 0.0, 0.0
    if cfg.v_legal_max is not None and v > cfg.v_legal_max:
        # A hard legal cap wins over the comfort rate; a_ref stays inside the comfort band so a
        # downstream controller never sees an unphysical feed-forward (the reference position
        # jumps only if the caller started above the cap, which is a configuration error).
        v = cfg.v_legal_max
        a = clamp((v - prev.v_ref) / dt if dt > 0.0 else 0.0, -cfg.a_dec, cfg.a_acc)
    return SpeedRef(v_ref=v, a_ref=a, v_target=v_target)
