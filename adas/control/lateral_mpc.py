"""Linear time-varying lateral MPC, condensed dense QP solved with DAQP (ALGORITHM §3, v2).

Solver choice (measured [SIM-SURROGATE], M4): OSQP (ADMM) hit max_iter on 6/10 randomised
saturated problems at eps 1e-5; DAQP (dense active-set, exact) solved all 10 in ~0.1 ms and
matched OSQP to <1e-14 wherever OSQP converged. 31 variables -> dense active-set is the fit.

State x = [e_y, e_psi, delta] (rear axle), input u = delta_cmd, exact ZOH model per stage along
the MAP curvature preview kappa(s_k). Constraints act on u only (always feasible, review H4):
    |u_k| <= delta_max,   |u_k - u_{k-1}| <= delta_rate_max dt,   u_{-1} = clamp(last command)
Soft lane bound |e_y,k| <= e_y_max + eps (eps >= 0, quadratic + exact-l1 penalty).
Offset-free tracking: input-disturbance observer (d_y on e_y', d_psi on e_psi'); the cost penalises
deviation from the steady-state target x_ss = [0, -d_y/v, delta_ff - d_psi/b], u_ss = x_ss[2].
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import daqp
from scipy.linalg import expm

from adas.control.common import LateralInput
from adas.control.lqr import NUMERIC_ERRORS, V_MIN_MODEL, LqrConfig, lqr_gain
from adas.core.mathutil import clamp
from adas.core.types import LateralCmd, LatSource, VehicleParams
from adas.vehicle.kinematic import ErrorModel, lateral_error_model
from adas.vehicle.plant import effective_wheelbase, rear_slip_drift

_DAQP_INF = 1e30   # DAQP convention for an absent bound
_DAQP_OK = (1, 2)  # 1 = optimal, 2 = soft-optimal; negative = infeasible / iteration limit / error
_CACHE_ROUND = 5  # decimals for (v, kappa) model caching; error < 1e-5 relative


@dataclass(frozen=True, slots=True)
class MpcConfig:
    horizon: int = 30
    dt: float = 0.05
    q_ey: float = 1.0 / 0.25 ** 2
    q_epsi: float = 1.0 / 0.05 ** 2
    r_u: float = 1.0 / 0.1 ** 2
    r_du: float = 1.0 / 0.05 ** 2       # 0.05 rad per-step change (comfort); swept, see M4 notes
    e_y_max: float = 0.6                # soft lane-keeping bound [m]
    rho_quad: float = 1e4
    rho_lin: float = 1e3                # exact-penalty weight (> max multiplier, empirical)
    use_observer: bool = True
    observer_gain: float = 0.04         # swept 0.02-0.08 [SIM-SURROGATE]; 0.04 best bias/overshoot
    d_y_max: float = 1.0                # [m/s]
    d_psi_max: float = 0.2              # [rad/s]
    max_iter: int = 1000                # DAQP active-set iteration limit
    understeer_comp: bool = True        # model uses L_eff = L + K v^2 (steady-state yaw match)
    # Lateral-jerk target (UN R79/R171, as read, not certified): mean jerk over t_jerk_window
    # <= j_lat_max, i.e. |u_k - u_{k-W}| <= j_lat_max t_jerk_window L cos^2(delta_max) / v^2 for
    # every horizon step (u_{k-W} from the applied history for k < W). Must equal the
    # EnvelopeConfig values: the arbiter's comfort_delta enforces the exact (tan) form on the
    # applied command; rows whose partner is already applied use cos^2 of the largest reachable
    # |delta| so u0 is never looser and is not cut off outside the loop (rows k >= W are a
    # linearised prediction). Hold (u_k = u_prev) stays feasible. None disables it.
    j_lat_max: float | None = 5.0
    t_jerk_window: float = 0.5


@dataclass(frozen=True, slots=True)
class MpcMemory:
    u_prev: float = 0.0                 # last APPLIED steering command
    u_plan: tuple[float, ...] = ()
    x1_pred: tuple[float, float] | None = None   # predicted (e_y, e_psi) at next tick
    d_y: float = 0.0
    d_psi: float = 0.0
    fail_count: int = 0
    u_hist: tuple[float, ...] = ()      # applied commands of the last W ticks (oldest first)


@lru_cache(maxsize=4096)
def _model(v: float, kappa: float, wheelbase: float, tau: float, dt: float, d_y: float,
           d_psi: float) -> ErrorModel:
    m = lateral_error_model(v, kappa, wheelbase, tau, dt)
    if d_y == 0.0 and d_psi == 0.0:
        return m
    # constant disturbances integrated exactly with an augmented expm. A_c is singular at kappa=0
    # and ill-conditioned for small kappa (det = -kappa^2 v^2 / tau), so never invert it.
    w_extra = _zoh_disturbance(m, np.array([d_y, d_psi, 0.0]), dt)
    return replace(m, w=m.w + w_extra)


@lru_cache(maxsize=1024)
def _terminal_cost(v: float, kappa: float, wheelbase: float, tau: float, dt: float, q_ey: float,
                   q_epsi: float, r_u: float) -> np.ndarray:
    """DARE solution for the terminal stage (independent of the affine/disturbance terms)."""
    m = lateral_error_model(v, kappa, wheelbase, tau, dt)
    _, P_term = lqr_gain(m, LqrConfig(q_ey=q_ey, q_epsi=q_epsi, r_u=r_u, dt=dt))
    P_term.setflags(write=False)
    return P_term


def _zoh_disturbance(m: ErrorModel, dvec: np.ndarray, dt: float) -> np.ndarray:
    M = np.zeros((4, 4))
    M[:3, :3] = m.Ac
    M[:3, 3] = dvec
    return expm(M * dt)[:3, 3]


def _ref_profile(kappa_ref, n: int) -> tuple[float, ...]:
    """Per-stage external curvature: a scalar is held over the horizon; a sequence is used per
    stage (truncated, or padded with its last value)."""
    if isinstance(kappa_ref, (int, float, np.number)) or (
        isinstance(kappa_ref, np.ndarray) and kappa_ref.ndim == 0
    ):
        return (float(kappa_ref),) * n
    seq = tuple(float(k) for k in kappa_ref)[:n]
    return seq + (seq[-1] if seq else 0.0,) * (n - len(seq))


def _stage_models(inp: LateralInput, p: VehicleParams, cfg: MpcConfig, d_y: float, d_psi: float,
                  kappa_ref: float | Sequence[float] = 0.0):
    v = max(inp.v, V_MIN_MODEL)
    rv = round(v, _CACHE_ROUND)
    wb = round(effective_wheelbase(rv, p, cfg.understeer_comp), 6)
    models, targets, kappas = [], [], []
    refs = _ref_profile(kappa_ref, cfg.horizon + 1)
    for k_raw, k_ref in zip(inp.path.kappa_profile(inp.rear.s, v * cfg.dt, cfg.horizon + 1), refs):
        kap = round(float(k_raw) + k_ref, _CACHE_ROUND)
        kappas.append(kap)
        d_yk = d_y + rear_slip_drift(rv, kap, p, cfg.understeer_comp)
        m = _model(rv, kap, wb, p.tau_delta, cfg.dt, round(d_yk, 6), round(d_psi, 6))
        b = rv / (wb * np.cos(m.delta_ff) ** 2)
        d_ss = m.delta_ff - d_psi / b
        models.append(m)
        targets.append(np.array([0.0, -d_yk / rv, d_ss]))
    return models, targets, (rv, kappas[-1], wb)


def _condense(models, x0):
    n = len(models) - 1
    Ms, Gs, cs = [np.eye(3)], [np.zeros((3, n))], [np.zeros(3)]
    for k in range(n):
        m = models[k]
        G = m.A @ Gs[-1]
        G[:, k] += m.B
        Gs.append(G)
        Ms.append(m.A @ Ms[-1])
        cs.append(m.A @ cs[-1] + m.w)
    free = [Ms[k] @ x0 + cs[k] for k in range(n + 1)]
    return Gs, free


def _build_qp(inp, p, cfg, models, targets, terminal_key, u_m1, u_hist=()):
    n = cfg.horizon
    x0 = np.array([inp.rear.e_y, inp.rear.e_psi, inp.delta_meas])
    Gs, free = _condense(models, x0)
    Q = np.diag([cfg.q_ey, cfg.q_epsi, 0.0])
    P_term = _terminal_cost(*terminal_key, p.tau_delta, cfg.dt, cfg.q_ey, cfg.q_epsi,
                            cfg.r_u)
    H = np.zeros((n + 1, n + 1))
    f = np.zeros(n + 1)
    for k in range(1, n + 1):
        W = P_term if k == n else Q
        G = Gs[k]
        H[:n, :n] += G.T @ W @ G
        f[:n] += G.T @ W @ (free[k] - targets[k])
    u_ss = np.array([targets[k][2] for k in range(n)])
    H[:n, :n] += cfg.r_u * np.eye(n)
    f[:n] -= cfg.r_u * u_ss
    D = np.eye(n) - np.eye(n, k=-1)
    d0 = np.zeros(n)
    d0[0] = u_m1
    H[:n, :n] += cfg.r_du * D.T @ D
    f[:n] -= cfg.r_du * D.T @ d0
    H[n, n] = cfg.rho_quad
    f[n] = 0.5 * cfg.rho_lin
    # constraints
    rate = p.delta_rate_max * cfg.dt
    ey_rows = np.array([Gs[k][0, :] for k in range(1, n + 1)])
    ey_free = np.array([free[k][0] for k in range(1, n + 1)])
    eye, zc = np.eye(n), np.zeros((n, 1))
    A = np.vstack([
        np.hstack([eye, zc]),
        np.hstack([D, zc]),
        np.hstack([ey_rows, -np.ones((n, 1))]),
        np.hstack([-ey_rows, -np.ones((n, 1))]),
        np.hstack([np.zeros((1, n)), np.ones((1, 1))]),
    ])
    big = _DAQP_INF
    lo = np.concatenate([-p.delta_max * np.ones(n), d0 - rate, -big * np.ones(2 * n), [0.0]])
    hi = np.concatenate([p.delta_max * np.ones(n), d0 + rate, cfg.e_y_max - ey_free,
                         cfg.e_y_max + ey_free, [big]])
    jA, jlo, jhi = _jerk_rows(inp, p, cfg, u_hist, u_m1)
    if len(jlo):
        A = np.vstack([A, np.hstack([jA, np.zeros((len(jlo), 1))])])
        lo, hi = np.concatenate([lo, jlo]), np.concatenate([hi, jhi])
    return 2.0 * H, 2.0 * f, A, lo, hi, Gs, free


def jerk_window(cfg: MpcConfig) -> int:
    """Ticks W in the lateral-jerk averaging window (>= 1)."""
    return max(1, round(cfg.t_jerk_window / cfg.dt))


def _jerk_rows(inp, p, cfg, u_hist, u_m1):
    """Window rows |u_k - u_{k-W}| <= b (see MpcConfig.j_lat_max); none when disabled."""
    n = cfg.horizon
    if cfg.j_lat_max is None:
        return np.zeros((0, n)), np.zeros(0), np.zeros(0)
    w, v = jerk_window(cfg), max(inp.v, V_MIN_MODEL)
    h = cfg.j_lat_max * cfg.t_jerk_window * (p.l_f + p.l_r) / (v * v)   # allowed |d tan(delta)|

    def bound(ref):  # |d delta| <= h cos^2 of the largest |delta| reachable from ref (exact-safe)
        return h * math.cos(min(p.delta_max, abs(ref) + h)) ** 2

    rows, lo, hi = [], [], []
    for k in range(n):
        r = np.zeros(n)
        r[k] = 1.0
        if k >= w:   # predicted window: partner is a decision variable; linearised about u_prev
            b = bound(u_m1)
            r[k - w] = -1.0
            rows.append(r), lo.append(-b), hi.append(b)
        elif len(u_hist) >= w - k:   # partner already applied: rigorous, never looser than arbiter
            ref = u_hist[k - w]
            b = bound(ref)
            rows.append(r), lo.append(min(ref - b, u_m1)), hi.append(max(ref + b, u_m1))
    return np.array(rows).reshape(-1, n), np.array(lo), np.array(hi)


def _observer(inp: LateralInput, mem: MpcMemory, cfg: MpcConfig) -> tuple[float, float]:
    d_y0 = mem.d_y if math.isfinite(mem.d_y) else 0.0
    d_psi0 = mem.d_psi if math.isfinite(mem.d_psi) else 0.0
    if not cfg.use_observer or mem.x1_pred is None or not all(
        math.isfinite(v) for v in mem.x1_pred
    ):
        return d_y0, d_psi0
    g = cfg.observer_gain / cfg.dt
    d_y = clamp(d_y0 + g * (inp.rear.e_y - mem.x1_pred[0]), -cfg.d_y_max, cfg.d_y_max)
    d_psi = clamp(d_psi0 + g * (inp.rear.e_psi - mem.x1_pred[1]), -cfg.d_psi_max, cfg.d_psi_max)
    return (d_y if math.isfinite(d_y) else d_y0), (d_psi if math.isfinite(d_psi) else d_psi0)


def _inputs_finite(inp: LateralInput) -> bool:
    vals = (inp.v, inp.delta_meas, inp.rear.e_y, inp.rear.e_psi, inp.rear.kappa, inp.rear.s)
    return all(math.isfinite(x) for x in vals)


def mpc_step(inp: LateralInput, mem: MpcMemory, p: VehicleParams, cfg: MpcConfig,
             kappa_ref: float | Sequence[float] = 0.0) -> tuple[LateralCmd, MpcMemory]:
    """One receding-horizon step. Never raises on solver failure or non-finite input: returns
    ok=False + hold. A non-finite input leaves the observer state untouched (review M4: one NaN
    sample previously poisoned d_y and made every later step fail - an absorbing failure).

    kappa_ref is an EXTERNAL curvature reference added to the map preview: a scalar for every
    stage, or a per-stage profile (stage k at t + k dt) so a manoeuvre is previewed (the
    lane-change feed-forward: the caller passes d^2 e_y_ref/dt^2 / v^2 and shifts e_y/e_psi by
    the same reference, so the soft e_y bound acts around the moving lane-change path)."""
    u_m1 = clamp(mem.u_prev, -p.delta_max, p.delta_max) if math.isfinite(mem.u_prev) else 0.0
    u_hist_clean = tuple(u for u in mem.u_hist if math.isfinite(u))
    hist = (u_hist_clean + (u_m1,))[-jerk_window(cfg):]   # u_{-1} is the newest applied command
    if not _inputs_finite(inp):
        cmd = LateralCmd(u_m1, LatSource.MPC, ok=False, diag="non-finite input")
        return cmd, replace(mem, u_prev=u_m1, u_plan=(), x1_pred=None,
                            fail_count=mem.fail_count + 1, u_hist=hist)
    d_y, d_psi = _observer(inp, mem, cfg)
    try:
        models, targets, terminal_key = _stage_models(inp, p, cfg, d_y, d_psi, kappa_ref)
        Hq, fq, A, lo, hi, Gs, free = _build_qp(inp, p, cfg, models, targets, terminal_key, u_m1,
                                                    hist)
        x, _, flag, _ = daqp.solve(np.ascontiguousarray(Hq), fq, np.ascontiguousarray(A), hi, lo,
                                   iter_limit=cfg.max_iter)
    except NUMERIC_ERRORS as exc:  # malformed model/QP or solve: report, never raise
        x, flag = None, f"exception {exc!r}"
    if flag not in _DAQP_OK or x is None or not np.all(np.isfinite(x)):
        cmd = LateralCmd(u_m1, LatSource.MPC, ok=False, diag=f"daqp status={flag}")
        return cmd, replace(mem, u_prev=u_m1, u_plan=(), x1_pred=None, d_y=d_y, d_psi=d_psi,
                            fail_count=mem.fail_count + 1, u_hist=hist)
    u = x[:cfg.horizon]
    x1 = Gs[1] @ u + free[1]
    cmd = LateralCmd(float(u[0]), LatSource.MPC, ok=True,
                     diag=f"eps={x[-1]:.3g} d_y={d_y:.3g} d_psi={d_psi:.3g}")
    return cmd, MpcMemory(u_prev=float(u[0]), u_plan=tuple(float(x) for x in u),
                          x1_pred=(float(x1[0]), float(x1[1])), d_y=d_y, d_psi=d_psi, fail_count=0,
                          u_hist=hist)
