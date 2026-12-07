"""Frenet-frame localization EKF (MAP_LOCALIZATION_SLAM_DESIGN.md section 9, item 1).

[SIM-SURROGATE] The noise models are assumed; no real sensor has calibrated them.

State x = [s, e_y, e_psi, b_r, k_v]: map station, lateral error (+ = right of the
lane centre), heading error (vehicle heading minus map tangent), gyro bias [rad/s]
and wheel-speed scale error (v_true = v_m (1 - k_v)).  The process model is the
rear-axle kinematics in the map frame; the measurement models are the lane camera
(e_y, e_psi) and landmark range-bearing (rho, beta) with beta > 0 to the RIGHT.

Predictions use explicit Euler sub-steps of <= 0.01 s.  The Jacobian F is analytic;
the curvature derivative d(kappa)/ds is neglected (documented in MAP_LOCALIZATION_SLAM_DESIGN
section 9: the map interface exposes kappa(s), not its slope, and neglecting it only
loses second-order terms over a single step).  Process noise Q is built from the
random-walk densities (sigma^2 * h for e_y, e_psi, b_r, k_v) plus the wheel-speed and
yaw-rate errors propagated over the sub-step ((sigma_v h)^2, (sigma_r h)^2).

Each tick's interval is integrated with the TRAPEZOID of the odometry at its two
endpoints (mean speed and mean yaw rate), not with the value held from the interval start:
the plant accelerates and decelerates inside the interval, and the zero-order hold left a
systematic 0.5 a dt^2 per tick that accumulated to a ~0.1 m station bias through an
acceleration phase (measured offline over the recorded LOC-arc-R100-60 stream, seeds 0..5:
pooled NEES_s 1.76 -> 0.89).  The average of two independent samples has half the variance,
so the odometry terms of Q use sigma^2 / 2 (only the first interval after loc_init has one
endpoint and is optimistic by 2x for that single tick).  The station rate also carries the
rear-axle lateral speed: s_dot = (v cos(e_psi) - v_y_rear sin(e_psi)) / (1 - kappa e_y);
ignoring v_y_rear left a 0.07-0.10 mm per tick (0.04 m per 25 s) under-estimate of s
(see LocInputs.v_y_rear).

Delayed measurements (t_meas <= t) are applied at the buffered epoch with the largest
epoch <= t_meas, then the estimate is re-propagated to the current time with the stored
odometry, so a late packet lands where it belongs in time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from adas.core.mathutil import require_finite, wrap_angle

_NX = 5
_MAX_SUBSTEP_S = 0.01
_EPS = 1e-9
# Variance factor for an odometry quantity built from two independent samples (their mean).
_TRAP_VAR = 0.5


class MapLike(Protocol):
    """Minimal map interface: curvature at a station."""

    def kappa_at(self, s: float) -> float: ...


@dataclass(frozen=True, slots=True)
class Landmark:
    """Known map landmark in Frenet coordinates (l > 0 is right of the lane centre)."""

    lid: int
    s: float
    l: float


@dataclass(frozen=True, slots=True)
class LandmarkObs:
    """Range [m] and bearing [rad] of a detected landmark; beta > 0 is to the RIGHT."""

    rho: float
    beta: float
    t_meas: float


@dataclass(frozen=True, slots=True)
class LaneObs:
    """Lane-camera measurement at t_meas."""

    e_y: float
    e_psi: float
    t_meas: float


@dataclass(frozen=True, slots=True)
class LocInputs:
    """One control tick: odometry measured at t, plus measurements stamped at t_meas <= t.

    v_y_rear is the rear-axle lateral body speed (y right) from the odometry/ESC source;
    0.0 is the kinematic assumption and loses the drift term of the station rate.
    """

    t: float
    v_m: float
    r_m: float
    lane: LaneObs | None = None
    landmarks: tuple[LandmarkObs, ...] = ()
    v_y_rear: float = 0.0


@dataclass(frozen=True, slots=True)
class LocConfig:
    sigma_v: float = 0.05           # [m/s] wheel-speed noise
    sigma_r: float = 0.002          # [rad/s] yaw-rate noise
    q_ey: float = 0.02              # [m/sqrt(s)] lateral random walk
    q_epsi: float = 0.002           # [rad/sqrt(s)] heading random walk
    sigma_br_walk: float = 1e-5     # [rad/s/sqrt(s)] gyro-bias walk
    sigma_kv_walk: float = 3e-4     # [1/sqrt(s)] wheel-scale walk; 30-seed sweep, see acceptance.py
    sigma_ey_meas: float = 0.03     # [m]
    sigma_epsi_meas: float = 0.003  # [rad]
    sigma_rho: float = 0.3          # [m]
    sigma_beta: float = 0.01        # [rad]
    gate: float = 9.21              # chi2(2 dof, 0.99)
    t_buffer: float = 0.5           # [s] delayed-measurement buffer
    lm_range_max: float = 120.0     # [m] association window ahead of the estimate
    p0_std: tuple[float, ...] = (1.0, 0.1, 0.02, 0.005, 0.02)


@dataclass(frozen=True, slots=True)
class LocUpdate:
    kind: str                     # "lane" | "landmark"
    t_meas: float
    nis: float
    dof: int
    accepted: bool
    lid: int | None
    # landmark only: signed (range, bearing) innovation / sensor sigma, and the map range used.
    # M9 averages them: a small map offset is invisible in NIS but has a constant sign here.
    nu: tuple[float, float] | None = None
    rho: float = math.nan


@dataclass(frozen=True)
class LocEstimate:
    t: float
    s: float
    e_y: float
    e_psi: float
    b_r: float
    k_v: float
    cov: tuple[tuple[float, ...], ...]

    @property
    def var_s(self) -> float:
        return self.cov[0][0]

    @property
    def var_ey(self) -> float:
        return self.cov[1][1]

    @property
    def var_epsi(self) -> float:
        return self.cov[2][2]


@dataclass(frozen=True, slots=True)
class LocMemory:
    t: float
    x: tuple[float, ...]
    P: tuple[tuple[float, ...], ...]
    last: LocInputs | None
    buffer: tuple[tuple[float, tuple[float, ...], tuple[tuple[float, ...], ...],
                        LocInputs | None], ...]
    t_last_update: float | None


def _tup(a: np.ndarray) -> tuple:
    if a.ndim == 1:
        return tuple(float(v) for v in a)
    return tuple(tuple(float(v) for v in row) for row in a)


def _substep(x: np.ndarray, inp: LocInputs, track: MapLike, cfg: LocConfig,
             h: float, dt_hold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One Euler step of length h, with the analytic Jacobian and diagonal Q.

    inp holds the interval MEAN odometry (see _interval), so its two-sample noise variance
    is sigma^2 / 2.  dt_hold is the full interval, so a held quantity would add
    sigma^2 * h * dt_hold per sub-step and (sigma * dt_hold)^2 in total over the n
    sub-steps (not n * (sigma * h)^2, which is n times too small and made the station
    covariance overconfident: NEES ~4 on LOC-arc-R100-60)."""
    s, ey, ep = float(x[0]), float(x[1]), float(x[2])
    br, kv = float(x[3]), float(x[4])
    vm, rm, vy = inp.v_m, inp.r_m, inp.v_y_rear
    k = float(track.kappa_at(s))
    v = vm * (1.0 - kv)
    d = 1.0 - k * ey
    c, sn = math.cos(ep), math.sin(ep)
    v_par = v * c - vy * sn          # rear-axle speed projected on the tangent
    v_lat = v * sn + vy * c          # ... and on the normal
    s_dot = v_par / d
    x_new = np.array([s + h * s_dot,
                      ey + h * v_lat,
                      ep + h * ((rm - br) - k * s_dot),
                      br, kv])
    F = np.eye(_NX)
    F[0, 1] = h * v_par * k / d ** 2
    F[0, 2] = -h * v_lat / d
    F[0, 4] = -h * vm * c / d
    F[1, 2] = h * v_par
    F[1, 4] = -h * vm * sn
    F[2, 1] = -h * k * k * v_par / d ** 2   # d(kappa)/ds neglected
    F[2, 2] = 1.0 + h * k * v_lat / d
    F[2, 3] = -h
    F[2, 4] = h * k * vm * c / d
    Q = np.zeros((_NX, _NX))
    Q[0, 0] = (cfg.sigma_v * c / d) ** 2 * _TRAP_VAR * h * dt_hold
    Q[1, 1] = (cfg.sigma_v * sn) ** 2 * _TRAP_VAR * h * dt_hold + cfg.q_ey ** 2 * h
    Q[2, 2] = cfg.sigma_r ** 2 * _TRAP_VAR * h * dt_hold + cfg.q_epsi ** 2 * h
    Q[3, 3] = cfg.sigma_br_walk ** 2 * h
    Q[4, 4] = cfg.sigma_kv_walk ** 2 * h
    return x_new, F, Q


def _interval(a: LocInputs | None, b: LocInputs | None) -> LocInputs | None:
    """Trapezoid input for the interval ending at b: mean of its two endpoint odometry
    samples.  A missing endpoint means the sample is used alone (start of the run)."""
    if a is None or b is None:
        return a if b is None else b
    return LocInputs(t=b.t, v_m=0.5 * (a.v_m + b.v_m), r_m=0.5 * (a.r_m + b.r_m),
                     v_y_rear=0.5 * (a.v_y_rear + b.v_y_rear))


def _propagate(x: np.ndarray, P: np.ndarray, inp: LocInputs | None, track: MapLike,
               cfg: LocConfig, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Propagate over dt with sub-steps <= 0.01 s; a None input means no motion."""
    if inp is None or dt <= 0.0:
        return x, P
    n = max(1, int(math.ceil(dt / _MAX_SUBSTEP_S - _EPS)))
    h = dt / n
    for _ in range(n):
        x, F, Q = _substep(x, inp, track, cfg, h, dt)
        P = F @ P @ F.T + Q
    return x, 0.5 * (P + P.T)


def _kf(x: np.ndarray, P: np.ndarray, H: np.ndarray, nu: np.ndarray,
        R: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Joseph-form Kalman update from the innovation nu = z - h(x); returns (x, P, NIS)."""
    S = H @ P @ H.T + R
    Sinv = np.linalg.inv(S)
    K = P @ H.T @ Sinv
    x_new = x + K @ nu
    IKH = np.eye(x.shape[0]) - K @ H
    P_new = IKH @ P @ IKH.T + K @ R @ K.T
    return x_new, 0.5 * (P_new + P_new.T), float(nu @ Sinv @ nu)


def _find_epoch(buffer: tuple, t_meas: float) -> int | None:
    """Index of the buffered epoch with the largest t <= t_meas, or None if too old."""
    idx = None
    for i, entry in enumerate(buffer):
        if entry[0] <= t_meas + _EPS:
            idx = i
        else:
            break
    return idx


def _associate(x: np.ndarray, P: np.ndarray, obs: LandmarkObs,
               landmarks: tuple[Landmark, ...], cfg: LocConfig):
    """Nearest map landmark by Mahalanobis distance; returns (d2, H, nu, lid)."""
    z = np.array([obs.rho, obs.beta])
    R = np.diag([cfg.sigma_rho ** 2, cfg.sigma_beta ** 2])
    best = None
    for lm in landmarks:
        dx = lm.s - float(x[0])
        if not (0.0 < dx < cfg.lm_range_max):
            continue
        dy = lm.l - float(x[1])
        rho = math.hypot(dx, dy)
        if rho < 1e-6:
            continue
        h = np.array([rho, wrap_angle(math.atan2(dy, dx) - float(x[2]))])
        H = np.zeros((2, _NX))
        H[0, 0] = -dx / rho
        H[0, 1] = -dy / rho
        H[1, 0] = dy / (rho * rho)
        H[1, 1] = -dx / (rho * rho)
        H[1, 2] = -1.0
        nu = z - h
        nu[1] = wrap_angle(float(nu[1]))
        S = H @ P @ H.T + R
        d2 = float(nu @ np.linalg.inv(S) @ nu)
        if best is None or d2 < best[0]:
            best = (d2, H, nu, lm.lid)
    return best


def _retrodict(buf: tuple, idx: int, H: np.ndarray, nu: np.ndarray, R: np.ndarray,
               track: MapLike, cfg: LocConfig) -> tuple[tuple, float]:
    """Update at buffer epoch idx, then re-propagate to the newest epoch."""
    entries = list(buf)
    x, P, nis = _kf(np.array(entries[idx][1]), np.array(entries[idx][2]), H, nu, R)
    entries[idx] = (entries[idx][0], _tup(x), _tup(P), entries[idx][3])
    for j in range(idx + 1, len(entries)):
        u = _interval(entries[j - 1][3], entries[j][3])
        if u is None:
            raise RuntimeError("loc_step: buffered epoch without odometry")
        x, P = _propagate(x, P, u, track, cfg, entries[j][0] - entries[j - 1][0])
        entries[j] = (entries[j][0], _tup(x), _tup(P), entries[j][3])
    return tuple(entries), nis


def _apply_lane(lane: LaneObs, buf: tuple, track: MapLike,
                cfg: LocConfig) -> tuple[tuple, LocUpdate]:
    idx = _find_epoch(buf, lane.t_meas)
    if idx is None:
        return buf, LocUpdate("lane", lane.t_meas, math.nan, 2, False, None)
    H = np.zeros((2, _NX))
    H[0, 1] = 1.0
    H[1, 2] = 1.0
    R = np.diag([cfg.sigma_ey_meas ** 2, cfg.sigma_epsi_meas ** 2])
    nu = np.array([lane.e_y - buf[idx][1][1], wrap_angle(lane.e_psi - buf[idx][1][2])])
    buf, nis = _retrodict(buf, idx, H, nu, R, track, cfg)
    return buf, LocUpdate("lane", lane.t_meas, nis, 2, True, None)


def _apply_landmark(obs: LandmarkObs, buf: tuple, landmarks: tuple[Landmark, ...],
                    track: MapLike, cfg: LocConfig) -> tuple[tuple, LocUpdate]:
    idx = _find_epoch(buf, obs.t_meas)
    if idx is None:
        return buf, LocUpdate("landmark", obs.t_meas, math.nan, 2, False, None)
    # Associate at the epoch the observation belongs to, not at the current time.
    x = np.array(buf[idx][1])
    P = np.array(buf[idx][2])
    found = _associate(x, P, obs, landmarks, cfg)
    if found is None:
        return buf, LocUpdate("landmark", obs.t_meas, math.nan, 2, False, None)
    d2, H, nu, lid = found
    signed = (float(nu[0]) / cfg.sigma_rho, float(nu[1]) / cfg.sigma_beta)
    if d2 >= cfg.gate:
        return buf, LocUpdate("landmark", obs.t_meas, d2, 2, False, lid, signed, obs.rho)
    R = np.diag([cfg.sigma_rho ** 2, cfg.sigma_beta ** 2])
    buf, nis = _retrodict(buf, idx, H, nu, R, track, cfg)
    return buf, LocUpdate("landmark", obs.t_meas, nis, 2, True, lid, signed, obs.rho)


def loc_init(t: float, s0: float, e_y0: float = 0.0, e_psi0: float = 0.0,
             cfg: LocConfig = LocConfig()) -> LocMemory:
    """Initialise the filter at a known-ish pose; the buffer starts empty."""
    require_finite("loc_init", t, s0, e_y0, e_psi0)
    x = (float(s0), float(e_y0), float(e_psi0), 0.0, 0.0)
    if len(cfg.p0_std) != _NX:
        raise ValueError("loc_init: p0_std must have 5 entries")
    P = np.diag([float(v) ** 2 for v in cfg.p0_std])
    return LocMemory(t=float(t), x=x, P=_tup(P), last=None, buffer=(),
                     t_last_update=None)


def loc_step(inp: LocInputs, mem: LocMemory, track: MapLike,
             landmarks: tuple[Landmark, ...],
             cfg: LocConfig = LocConfig()) -> tuple[LocEstimate, tuple[LocUpdate, ...],
                                                   LocMemory]:
    """Predict to inp.t with the interval trapezoid of the two odometry samples, then fuse
    lane and landmark data."""
    require_finite("loc_step", inp.t, inp.v_m, inp.r_m, inp.v_y_rear)
    if inp.t < mem.t:
        raise ValueError("loc_step: input time moved backwards")
    x = np.array(mem.x, dtype=float)
    P = np.array(mem.P, dtype=float)
    x, P = _propagate(x, P, _interval(mem.last, inp), track, cfg, inp.t - mem.t)
    buf = mem.buffer
    buf = buf + ((inp.t, _tup(x), _tup(P), inp),)
    updates: list[LocUpdate] = []
    if inp.lane is not None:
        buf, upd = _apply_lane(inp.lane, buf, track, cfg)
        updates.append(upd)
    for obs in inp.landmarks:
        buf, upd = _apply_landmark(obs, buf, landmarks, track, cfg)
        updates.append(upd)
    keep = tuple(e for e in buf if e[0] >= inp.t - cfg.t_buffer)
    buf = keep if keep else buf[-1:]
    t_up = mem.t_last_update
    accepted = [u.t_meas for u in updates if u.accepted]
    if accepted:
        t_up = max(accepted)
    last_t, last_x, last_P, _ = buf[-1]
    est = LocEstimate(t=last_t, s=last_x[0], e_y=last_x[1], e_psi=last_x[2],
                      b_r=last_x[3], k_v=last_x[4], cov=last_P)
    new_mem = LocMemory(t=inp.t, x=last_x, P=last_P, last=inp, buffer=buf,
                        t_last_update=t_up)
    return est, tuple(updates), new_mem
