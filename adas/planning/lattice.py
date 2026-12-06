"""Frenet lattice planner (Werling et al. 2010): quintic d(t), quartic/quintic s(t).

Frame: s along the reference path, l = lateral offset, positive to the right (matches the
rest of adas). All derivatives are w.r.t. time unless stated. Pure math, no training.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class LatticeConfig:
    d_ends: tuple = tuple(np.arange(-3.5, 3.51, 0.5))
    horizons: tuple = (2.0, 3.0, 4.0, 5.0)
    speed_fracs: tuple = (1.0, 0.75, 0.5, 0.25)   # of ref_speed (velocity keeping)
    dt: float = 0.1
    a_max: float = 3.0
    jerk_max: float = 4.0
    kappa_max: float = 0.2
    kappa_min_speed: float = 1.0                  # kappa is ill-conditioned below this speed
    ego_half_length: float = 2.35
    ego_half_width: float = 0.925
    margin: float = 0.5
    lane_half_width: float = 1.75
    s_stop: float | None = None                   # explicit stop point; else auto from obstacles
    stop_buffer: float = 3.0
    kappa_ref: Callable[[np.ndarray], np.ndarray] | None = None
    ttc_threshold: float = 4.0
    w_jerk: float = 0.1
    w_lat: float = 1.0
    w_speed: float = 1.0
    w_risk: float = 50.0
    w_progress: float = 0.5


@dataclass(frozen=True)
class State0:
    s: float
    v: float
    a: float
    d: float
    dd: float      # d'(t)
    ddd: float     # d''(t)


@dataclass(frozen=True)
class ObsMode:
    t: np.ndarray
    s: np.ndarray
    l: np.ndarray
    half_length: float
    half_width: float


@dataclass(frozen=True)
class Obstacle:
    modes: tuple    # tuple[ObsMode, ...]; collision with any mode counts


@dataclass(frozen=True)
class Trajectory:
    t: np.ndarray
    s: np.ndarray
    l: np.ndarray
    v: np.ndarray
    a: np.ndarray
    jerk: np.ndarray       # longitudinal jerk
    lat_jerk: np.ndarray
    kappa: np.ndarray
    d_end: float
    T: float
    stop: bool
    cost: float


@dataclass(frozen=True)
class LatticeResult:
    best: Trajectory | None
    n_candidates: int
    n_feasible: int
    reason: str = ""
    rejected: dict = field(default_factory=dict)


def _poly(x0, v0, a0, x1, v1, a1, T):
    """Quintic coefficients c0..c5 (c0..c2 from start, c3..c5 solved from end state)."""
    c0, c1, c2 = x0, v0, a0 / 2.0
    A = np.array([[T**3, T**4, T**5], [3 * T**2, 4 * T**3, 5 * T**4], [6 * T, 12 * T**2, 20 * T**3]])
    b = np.array([x1 - c0 - c1 * T - c2 * T**2, v1 - c1 - 2 * c2 * T, a1 - 2 * c2])
    return np.concatenate([[c0, c1, c2], np.linalg.solve(A, b)])


def _quartic(x0, v0, a0, v1, T):
    c0, c1, c2 = x0, v0, a0 / 2.0
    A = np.array([[3 * T**2, 4 * T**3], [6 * T, 12 * T**2]])
    c3, c4 = np.linalg.solve(A, [v1 - c1 - 2 * c2 * T, -2 * c2])
    return np.array([c0, c1, c2, c3, c4, 0.0])


def _basis(tt):
    """Rows: position, velocity, accel, jerk bases for a 6-coefficient polynomial."""
    p = np.vander(tt, 6, increasing=True)
    z = np.zeros_like(tt)
    v = np.stack([z, np.ones_like(tt), 2 * tt, 3 * tt**2, 4 * tt**3, 5 * tt**4], 1)
    a = np.stack([z, z, 2 * np.ones_like(tt), 6 * tt, 12 * tt**2, 20 * tt**3], 1)
    j = np.stack([z, z, z, 6 * np.ones_like(tt), 24 * tt, 60 * tt**2], 1)
    return p, v, a, j


def _obs_arrays(obstacles, grid, cfg):
    """Per mode: s, l on the global time grid + half extents inflated by ego footprint + margin."""
    out = []
    for ob in obstacles:
        for m in ob.modes:
            out.append((np.interp(grid, m.t, m.s), np.interp(grid, m.t, m.l),
                        m.half_length + cfg.ego_half_length + cfg.margin,
                        m.half_width + cfg.ego_half_width + cfg.margin,
                        m.half_length))
    return out


def _auto_stop(state0, obs, cfg):
    if cfg.s_stop is not None:
        return cfg.s_stop
    best = None
    for so, lo, hl, hw, _ in obs:
        if abs(lo[0] - state0.d) < hw and so[0] - hl > state0.s:
            cand = so[0] - hl - cfg.stop_buffer + cfg.margin
            best = cand if best is None else min(best, cand)
    return best


def _collides(s, l, tt, obs, occupied, cfg):
    n = len(tt)
    for so, lo, hl, hw, _ in obs:
        if np.any((np.abs(s - so[:n]) < hl) & (np.abs(l - lo[:n]) < hw)):
            return True
    if occupied is not None:
        for i in range(0, n, 5):
            for ds in (-cfg.ego_half_length, 0.0, cfg.ego_half_length):
                if occupied(float(s[i] + ds), float(l[i]), float(tt[i])):
                    return True
    return False


def _risk(s, l, v, tt, obs, cfg):
    """TTC against leaders overlapping laterally; 0 (safe) .. 1 (collision-imminent)."""
    n = len(tt)
    worst = np.inf
    for so, lo, _, _, hl_o in obs:
        vo = np.gradient(so, tt[1] - tt[0])[:n] if n > 1 else np.zeros(n)
        gap = so[:n] - hl_o - (s + cfg.ego_half_length)
        lead = (gap > 0) & (np.abs(l - lo[:n]) < cfg.lane_half_width)
        closing = v - vo
        ok = lead & (closing > 0.1)
        if ok.any():
            worst = min(worst, float((gap[ok] / closing[ok]).min()))
    return 0.0 if not np.isfinite(worst) else max(0.0, 1.0 - worst / cfg.ttc_threshold) ** 2


def _candidates(state0, ref_speed, stop_s, cfg):
    for T in cfg.horizons:
        for de in cfg.d_ends:
            cd = _poly(state0.d, state0.dd, state0.ddd, de, 0.0, 0.0, T)
            for f in cfg.speed_fracs:
                yield T, de, cd, _quartic(state0.s, state0.v, state0.a, f * ref_speed, T), False
            if stop_s is not None and stop_s > state0.s:
                yield T, de, cd, _poly(state0.s, state0.v, state0.a, stop_s, 0.0, 0.0, T), True


def plan(state0: State0, ref_speed: float, target_lane_d: float, obstacles: Sequence[Obstacle],
         cfg: LatticeConfig = LatticeConfig(), occupied=None) -> LatticeResult:
    grid = np.arange(0.0, max(cfg.horizons) + cfg.dt / 2, cfg.dt)
    obs = _obs_arrays(obstacles, grid, cfg)
    stop_s = _auto_stop(state0, obs, cfg)
    basis = {T: _basis(grid[: int(round(T / cfg.dt)) + 1]) for T in cfg.horizons}
    best, n_cand, n_feas, rej = None, 0, 0, {}

    def reject(k):
        rej[k] = rej.get(k, 0) + 1

    for T, de, cd, cs, stop in _candidates(state0, ref_speed, stop_s, cfg):
        n_cand += 1
        p, vb, ab, jb = basis[T]
        tt = grid[: len(p)]
        s, v, a, j = p @ cs, vb @ cs, ab @ cs, jb @ cs
        l, ld, ldd, ljerk = p @ cd, vb @ cd, ab @ cd, jb @ cd
        if np.any(v < -1e-6):
            reject("speed<0"); continue
        if stop and np.any(np.diff(s) < -1e-6):
            reject("reverses"); continue
        if np.abs(a).max() > cfg.a_max or max(np.abs(j).max(), np.abs(ljerk).max()) > cfg.jerk_max:
            reject("a/jerk"); continue
        vs = np.maximum(v, cfg.kappa_min_speed)
        dps = ld / vs                                  # d'(s)
        dpps = (ldd - dps * a) / vs**2                 # d''(s)
        kref = 0.0 if cfg.kappa_ref is None else np.asarray(cfg.kappa_ref(s), float)
        kappa = np.where(v >= cfg.kappa_min_speed, kref + dpps, 0.0)
        if np.abs(kappa).max() > cfg.kappa_max:
            reject("kappa"); continue
        # hold end state (constant speed, lateral fixed) out to the longest horizon for safety checks
        pad = len(grid) - len(tt)
        s_x = np.concatenate([s, s[-1] + v[-1] * grid[1:pad + 1]])
        l_x = np.concatenate([l, np.full(pad, l[-1])])
        v_x = np.concatenate([v, np.full(pad, v[-1])])
        if _collides(s_x, l_x, grid, obs, occupied, cfg):
            reject("collision"); continue
        n_feas += 1
        dt = cfg.dt
        cost = (cfg.w_jerk * dt * float(np.sum(j**2 + ljerk**2))
                + cfg.w_lat * (de - target_lane_d) ** 2
                + cfg.w_speed * (v[-1] - ref_speed) ** 2 / max(ref_speed, 1.0)
                + cfg.w_risk * _risk(s_x, l_x, v_x, grid, obs, cfg)
                - cfg.w_progress * (s[-1] - state0.s) / T)
        if best is None or cost < best.cost:
            best = Trajectory(tt, s, l, v, a, j, ljerk, kappa, float(de), float(T), stop, cost)
    reason = "" if best else ("no candidates generated" if n_cand == 0 else f"all rejected: {rej}")
    return LatticeResult(best, n_cand, n_feas, reason, rej)
