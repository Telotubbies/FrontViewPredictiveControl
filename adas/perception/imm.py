"""IMM tracker (CV + CTRV/EKF), Mahalanobis gating + Hungarian association.

World frame: x forward, y right. Track life: tentative -> confirmed (M of N) -> coasting -> deleted.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from adas.perception.ai_detector import ObjClass, PerceivedObj3D

GATE_CHI2_99_2DOF = float(chi2.ppf(0.99, 2))  # 9.21
_BIG = 1e9
_YAWRATE_VAR_FROM_CV = 0.3   # PROPOSED: yaw-rate variance when a CV state is lifted to CTRV for mixing
_MIN_SPEED_JAC = 0.5         # PROPOSED: speed floor in the cartesian<->polar Jacobian (avoids blow-up)
_H = np.array([[1.0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0]])


@dataclass(frozen=True, slots=True)
class ImmConfig:
    sigma_r: float = 0.4           # PROPOSED: position measurement std (m)
    sa_cv: float = 3.0             # PROPOSED: CV accel noise std (m/s^2)
    sa_ctrv: float = 0.6           # PROPOSED: CTRV accel noise std (m/s^2)
    sa_yaw: float = 0.05           # PROPOSED: CTRV yaw-acceleration noise std (rad/s^2)
    trans: tuple[tuple[float, float], ...] = ((0.98, 0.02), (0.02, 0.98))  # Markov matrix, row = from
    init_vel_sigma: float = 5.0    # PROPOSED: prior speed std for a new track (m/s)
    m_confirm: int = 3             # confirmed when >= M hits in last N frames
    n_window: int = 5
    max_missed_tentative: int = 1
    max_coast: int = 5             # PROPOSED: coasting frames before deletion


@dataclass(frozen=True, slots=True)
class ImmTrack:
    track_id: int
    cls: ObjClass
    xs: tuple[np.ndarray, np.ndarray]  # CV [x,y,vx,vy], CTRV [x,y,v,yaw,yawrate]
    Ps: tuple[np.ndarray, np.ndarray]
    mu: np.ndarray                     # mode probabilities (CV, CTRV)
    width: float
    length: float
    conf: float
    hits: int
    missed: int
    hist: tuple[int, ...]
    confirmed: bool


@dataclass(frozen=True, slots=True)
class ImmState:
    tracks: tuple[ImmTrack, ...] = ()
    next_id: int = 1


@dataclass(frozen=True, slots=True)
class TrackOut:
    """Same fields as perception.tracker.Track, plus yaw_rate and CTRV probability."""
    track_id: int
    cls: ObjClass
    x: float
    y: float
    vx: float
    vy: float
    width: float
    length: float
    conf: float
    hits: int
    missed: int
    yaw_rate: float = 0.0
    p_ctrv: float = 0.0


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---- model maths -------------------------------------------------------------------------
def cv_f_q(dt: float, sa: float) -> tuple[np.ndarray, np.ndarray]:
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    q = sa * sa * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])
    Q = np.zeros((4, 4))
    for a in (0, 1):
        idx = [a, a + 2]
        Q[np.ix_(idx, idx)] = q
    return F, Q


def ctrv_f(x: np.ndarray, dt: float) -> np.ndarray:
    px, py, v, yaw, w = x
    if abs(w) > 1e-4:
        nx = px + v / w * (math.sin(yaw + w * dt) - math.sin(yaw))
        ny = py + v / w * (math.cos(yaw) - math.cos(yaw + w * dt))
    else:
        nx, ny = px + v * math.cos(yaw) * dt, py + v * math.sin(yaw) * dt
    return np.array([nx, ny, v, yaw + w * dt, w])


def _num_jac(f, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    J = np.zeros((len(f(x)), len(x)))
    for i in range(len(x)):
        d = np.zeros(len(x))
        d[i] = eps
        J[:, i] = (f(x + d) - f(x - d)) / (2 * eps)
    return J


def ctrv_q(x: np.ndarray, dt: float, sa: float, sw: float) -> np.ndarray:
    c, s = math.cos(x[3]), math.sin(x[3])
    G = np.array([[.5 * dt**2 * c, 0], [.5 * dt**2 * s, 0], [dt, 0], [0, .5 * dt**2], [0, dt]])
    return G @ np.diag([sa * sa, sw * sw]) @ G.T


def cv_to_5(x: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vx, vy = x[2], x[3]
    v = max(math.hypot(vx, vy), _MIN_SPEED_JAC)
    J = np.zeros((5, 4))
    J[0, 0] = J[1, 1] = 1.0
    J[2, 2], J[2, 3] = vx / v, vy / v
    J[3, 2], J[3, 3] = -vy / v**2, vx / v**2
    P5 = J @ P @ J.T
    P5[4, 4] += _YAWRATE_VAR_FROM_CV
    return np.array([x[0], x[1], math.hypot(vx, vy), math.atan2(vy, vx), 0.0]), P5


def to_cart(x: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CTRV 5-state -> CV 4-state."""
    v, yaw = x[2], x[3]
    J = np.zeros((4, 5))
    J[0, 0] = J[1, 1] = 1.0
    J[2, 2], J[2, 3] = math.cos(yaw), -v * math.sin(yaw)
    J[3, 2], J[3, 3] = math.sin(yaw), v * math.cos(yaw)
    return np.array([x[0], x[1], v * math.cos(yaw), v * math.sin(yaw)]), J @ P @ J.T


def kf_update(x: np.ndarray, P: np.ndarray, z: np.ndarray, H: np.ndarray, R: np.ndarray):
    """Joseph-form update; returns (x, P, loglik-free likelihood)."""
    y = z - H @ x
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    I_KH = np.eye(len(x)) - K @ H
    lik = math.exp(-0.5 * float(y @ np.linalg.solve(S, y))) / (2 * math.pi * math.sqrt(np.linalg.det(S)))
    return x + K @ y, I_KH @ P @ I_KH.T + K @ R @ K.T, max(lik, 1e-300)


# ---- IMM cycle ---------------------------------------------------------------------------
def _mix(tr: ImmTrack, cfg: ImmConfig):
    Pi = np.asarray(cfg.trans)
    c = Pi.T @ tr.mu                                  # predicted mode probs
    W = (Pi * tr.mu[:, None]) / c[None, :]            # W[i, j] = mu_{i|j}
    s5 = (cv_to_5(tr.xs[0], tr.Ps[0]), (tr.xs[1], tr.Ps[1]))
    out = []
    for j in range(2):
        ref = s5[0][0]
        d = [x - ref for x, _ in s5]
        for dd in d:
            dd[3] = _wrap(dd[3])
        x0 = ref + sum(W[i, j] * d[i] for i in range(2))
        P0 = np.zeros((5, 5))
        for i in range(2):
            e = d[i] - (x0 - ref)
            P0 += W[i, j] * (s5[i][1] + np.outer(e, e))
        out.append((x0, P0))
    return c, out


def _predict(tr: ImmTrack, dt: float, cfg: ImmConfig):
    c, (m_cv, m_ct) = _mix(tr, cfg)
    # CV model: lift mixed 5-state back to cartesian
    xc, Pc = to_cart(m_cv[0], m_cv[1])
    F, Q = cv_f_q(dt, cfg.sa_cv)
    xcv, Pcv = F @ xc, F @ Pc @ F.T + Q
    xct = ctrv_f(m_ct[0], dt)
    Fj = _num_jac(lambda s: ctrv_f(s, dt), m_ct[0])
    Pct = Fj @ m_ct[1] @ Fj.T + ctrv_q(m_ct[0], dt, cfg.sa_ctrv, cfg.sa_yaw)
    return c, (xcv, xct), (Pcv, Pct)


def _combined_pos(c, xs, Ps, R):
    zs = [xs[0][:2], xs[1][:2]]
    z = c[0] * zs[0] + c[1] * zs[1]
    S = np.zeros((2, 2))
    for j, (zj, P) in enumerate(zip(zs, Ps)):
        e = zj - z
        S += c[j] * (P[:2, :2] + R + np.outer(e, e))
    return z, S


def _new_track(det: PerceivedObj3D, tid: int, cfg: ImmConfig) -> ImmTrack:
    r2, v2 = cfg.sigma_r**2, cfg.init_vel_sigma**2
    return ImmTrack(
        tid, det.cls,
        (np.array([det.x, det.y, 0.0, 0.0]), np.array([det.x, det.y, 0.0, 0.0, 0.0])),
        (np.diag([r2, r2, v2, v2]), np.diag([r2, r2, v2, math.pi**2, 1.0])),
        np.array([0.6, 0.4]), det.width, det.length, det.conf, 1, 0, (1,), False)


def imm_step(state: ImmState, dets: Sequence[PerceivedObj3D], dt: float,
             cfg: ImmConfig = ImmConfig()) -> ImmState:
    R = np.eye(2) * cfg.sigma_r**2
    preds = [_predict(tr, dt, cfg) for tr in state.tracks]
    comb = [_combined_pos(c, xs, Ps, R) for c, xs, Ps in preds]
    cost = np.full((len(preds), len(dets)), _BIG)
    for i, (tr, (z, S)) in enumerate(zip(state.tracks, comb)):
        Si = np.linalg.inv(S)
        for j, det in enumerate(dets):
            if tr.cls != det.cls:
                continue
            e = np.array([det.x, det.y]) - z
            m2 = float(e @ Si @ e)
            if m2 <= GATE_CHI2_99_2DOF:
                cost[i, j] = m2
    match: dict[int, int] = {}
    if cost.size:
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < _BIG:
                match[int(i)] = int(j)

    out: list[ImmTrack] = []
    for i, tr in enumerate(state.tracks):
        c, xs, Ps = preds[i]
        if i in match:
            det = dets[match[i]]
            z = np.array([det.x, det.y])
            ux, up, lik = [], [], []
            for j in range(2):
                x, P, L = kf_update(xs[j], Ps[j], z, _H[:, :len(xs[j])], R)
                ux.append(x); up.append(P); lik.append(L)
            mu = c * np.array(lik)
            mu = mu / mu.sum()
            hist = (tr.hist + (1,))[-cfg.n_window:]
            new = ImmTrack(tr.track_id, tr.cls, tuple(ux), tuple(up), mu, det.width, det.length,
                           det.conf, tr.hits + 1, 0, hist, tr.confirmed or sum(hist) >= cfg.m_confirm)
        else:
            hist = (tr.hist + (0,))[-cfg.n_window:]
            new = ImmTrack(tr.track_id, tr.cls, xs, Ps, c, tr.width, tr.length, tr.conf,
                           tr.hits, tr.missed + 1, hist, tr.confirmed)
            limit = cfg.max_coast if new.confirmed else cfg.max_missed_tentative
            if new.missed > limit:
                continue
        out.append(new)

    nid = state.next_id
    taken = set(match.values())
    for j, det in enumerate(dets):
        if j not in taken:
            out.append(_new_track(det, nid, cfg))
            nid += 1
    return ImmState(tuple(out), nid)


def track_out(tr: ImmTrack) -> TrackOut:
    xc = tr.mu[0] * tr.xs[0] + tr.mu[1] * to_cart(tr.xs[1], tr.Ps[1])[0]
    return TrackOut(tr.track_id, tr.cls, float(xc[0]), float(xc[1]), float(xc[2]), float(xc[3]),
                    tr.width, tr.length, tr.conf, tr.hits, tr.missed,
                    float(tr.mu[1] * tr.xs[1][4]), float(tr.mu[1]))


def confirmed_tracks(state: ImmState) -> tuple[TrackOut, ...]:
    return tuple(track_out(t) for t in state.tracks if t.confirmed)
