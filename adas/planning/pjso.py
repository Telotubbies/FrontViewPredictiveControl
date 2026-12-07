"""Apollo-style piecewise-jerk QPs (OSQP): path smoothing l(s) and speed profile s(t).

State per node is (x, x', x''); x''' is piecewise constant between nodes. Failures never
raise: they return QPResult with x=None and a reason.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import osqp
import scipy.sparse as sp

_OK = {"solved", "solved inaccurate"}


@dataclass(frozen=True)
class QPResult:
    x: np.ndarray | None      # l or s
    dx: np.ndarray | None     # dl/ds or v
    ddx: np.ndarray | None    # ddl/ds^2 or a
    reason: str = ""


def _fail(reason: str) -> QPResult:
    return QPResult(None, None, None, reason)


def _build(n, h, w_x, w_dx, w_ddx, w_jerk, x_ref, x_lo, x_hi, dx_lo, dx_hi, ddx_lo, ddx_hi,
           jerk_lo, jerk_hi, init):
    """Generic min sum w(x-xref)^2 + ... s.t. piecewise-jerk kinematics. Vars [x|dx|ddx]."""
    nv = 3 * n
    I = sp.identity(n, format="csc")
    D = sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csc") / h
    P = 2 * sp.block_diag([w_x * I, w_dx * I, w_ddx * I + w_jerk * (D.T @ D)], format="csc")
    q = np.concatenate([-2 * w_x * x_ref, np.zeros(2 * n)])
    E0, E1 = sp.eye(n - 1, n, format="csc"), sp.eye(n - 1, n, k=1, format="csc")
    Z = sp.csc_matrix((n - 1, n))
    # x1 = x0 + dx0 h + ddx0 h^2/3 + ddx1 h^2/6 ; dx1 = dx0 + (ddx0+ddx1) h/2
    kin_x = sp.hstack([E1 - E0, -h * E0, -(h * h / 3) * E0 - (h * h / 6) * E1])
    kin_v = sp.hstack([Z, E1 - E0, -(h / 2) * (E0 + E1)])
    box = sp.identity(nv, format="csc")
    jerk = sp.hstack([Z, Z, E1 - E0])
    init_rows = sp.csc_matrix((np.ones(3), (np.arange(3), [0, n, 2 * n])), shape=(3, nv))
    A = sp.vstack([kin_x, kin_v, box, jerk, init_rows], format="csc")
    zero = np.zeros(n - 1)
    lo = np.concatenate([zero, zero, x_lo, dx_lo, ddx_lo, jerk_lo * h * np.ones(n - 1), init])
    hi = np.concatenate([zero, zero, x_hi, dx_hi, ddx_hi, jerk_hi * h * np.ones(n - 1), init])
    return P, q, A, lo, hi


def _solve(n, P, q, A, lo, hi) -> QPResult:
    if np.any(lo > hi + 1e-12) or not (np.all(np.isfinite(q)) and np.all(np.isfinite(P.data))):
        return _fail("infeasible bounds (lower > upper) or non-finite input")
    try:
        prob = osqp.OSQP()
        prob.setup(P, q, A, lo, hi, verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=4000,
                   polishing=True)
        res = prob.solve()
    except Exception as e:  # solver must never raise into the control loop
        return _fail(f"osqp error: {e}")
    status = str(res.info.status).lower()
    if status not in _OK or res.x is None or not np.all(np.isfinite(res.x)):
        return _fail(f"osqp status: {status}")
    x = np.asarray(res.x)
    return QPResult(x[:n].copy(), x[n:2 * n].copy(), x[2 * n:].copy())


def smooth_path(s_grid, l_ref, l_lower, l_upper, l0_state, weights) -> QPResult:
    """l(s) smoothing; l0_state = (l, dl/ds, ddl/ds^2). weights keys: l, dl, ddl, dddl, dl_max, ddl_max, dddl_max."""
    try:
        s = np.asarray(s_grid, float)
        n = len(s)
        if n < 3 or np.ptp(np.diff(s)) > 1e-6 or s[1] <= s[0]:
            return _fail("s_grid must be uniform with >= 3 points")
        h = float(s[1] - s[0])
        w = {"l": 1.0, "dl": 5.0, "ddl": 50.0, "dddl": 500.0, "dl_max": 1.0, "ddl_max": 1.0,
             "dddl_max": 2.0, **weights}
        full = lambda v: np.full(n, v)
        P, q, A, lo, hi = _build(
            n, h, w["l"], w["dl"], w["ddl"], w["dddl"], np.asarray(l_ref, float),
            np.asarray(l_lower, float), np.asarray(l_upper, float), full(-w["dl_max"]),
            full(w["dl_max"]), full(-w["ddl_max"]), full(w["ddl_max"]), -w["dddl_max"],
            w["dddl_max"], np.asarray(l0_state, float))
        return _solve(n, P, q, A, lo, hi)
    except Exception as e:
        return _fail(f"bad input: {e}")


def smooth_speed(t_grid, s_upper, s_lower, v_ref, v_max, a_bounds, j_bounds, s0_state,
                 weights=None) -> QPResult:
    """s(t) smoothing; s0_state = (s, v, a). Returns s, v, a with s_lower<=s<=s_upper, 0<=v<=v_max."""
    try:
        t = np.asarray(t_grid, float)
        n = len(t)
        if n < 3 or np.ptp(np.diff(t)) > 1e-6 or t[1] <= t[0]:
            return _fail("t_grid must be uniform with >= 3 points")
        h = float(t[1] - t[0])
        w = {"v": 1.0, "a": 1.0, "jerk": 1.0, "s": 0.0, **(weights or {})}
        s_up, s_lo = np.asarray(s_upper, float), np.asarray(s_lower, float)
        P, q, A, lo, hi = _build(
            n, h, w["s"], w["v"], w["a"], w["jerk"], np.zeros(n), s_lo, s_up,
            np.zeros(n), np.full(n, float(v_max)), np.full(n, a_bounds[0]),
            np.full(n, a_bounds[1]), j_bounds[0], j_bounds[1], np.asarray(s0_state, float))
        q[n:2 * n] = -2 * w["v"] * np.broadcast_to(np.asarray(v_ref, float), n)
        return _solve(n, P, q, A, lo, hi)
    except Exception as e:
        return _fail(f"bad input: {e}")
