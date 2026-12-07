"""M4: LTV-MPC (CTL-03/05/06/07/09). Oracle = LQR; constraints; failure path; timing; closed loop."""
import dataclasses
import math
import time
from functools import partial

import numpy as np
import pytest

from adas.control import lateral_mpc
from adas.control.common import make_lateral_input
from adas.control.lateral_mpc import MpcConfig, MpcMemory, mpc_step
from adas.control.lqr import LqrConfig, lqr_step
from adas.core.types import LatSource, VehicleParams
from adas.road import tracks
from adas.sim.lateral_harness import initial_state_on_path, run_lateral

P = VehicleParams()
P_FREE = dataclasses.replace(P, delta_rate_max=1e3)   # rate box inactive -> QP is unconstrained
PLAIN = MpcConfig(r_du=0.0, use_observer=False, e_y_max=50.0, j_lat_max=None)  # unconstrained (see P_FREE)


@pytest.mark.parametrize("radius,e_y0,e_psi0", [(None, 0.4, 0.02), (80.0, -0.3, -0.03),
                                                 (-120.0, 0.2, 0.0)])
def test_unconstrained_mpc_equals_lqr(radius, e_y0, e_psi0):
    path = (tracks.straight(200.0) if radius is None else
            tracks.arc(abs(radius), math.pi, "right" if radius > 0 else "left"))
    s = initial_state_on_path(path, P, 20.0, e_y0, 10.0, e_psi0)
    inp = make_lateral_input(s, path, P)
    cmd, _ = mpc_step(inp, MpcMemory(), P_FREE, PLAIN)
    ref = lqr_step(inp, P_FREE, LqrConfig(q_ey=PLAIN.q_ey, q_epsi=PLAIN.q_epsi, r_u=PLAIN.r_u))
    assert cmd.ok and cmd.source is LatSource.MPC
    assert cmd.delta == pytest.approx(ref.delta, abs=1e-4)


@pytest.mark.parametrize("seed", range(10))
def test_input_constraints_always_hold(seed):
    rng = np.random.default_rng(seed)
    path = tracks.s_curve(30.0, math.pi / 3, 20.0)
    cfg = MpcConfig()
    s = initial_state_on_path(path, P, rng.uniform(5, 40), rng.uniform(-2.5, 2.5), rng.uniform(3, 25),
                              rng.uniform(-0.3, 0.3))
    u_prev = float(rng.uniform(-1.0, 1.0))  # possibly outside the box: must be clamped (H4)
    mem = MpcMemory(u_prev=u_prev)
    cmd, mem2 = mpc_step(make_lateral_input(s, path, P), mem, P, cfg)
    assert cmd.ok, cmd.diag
    plan = np.array(mem2.u_plan)
    rate = P.delta_rate_max * cfg.dt + 1e-6
    assert np.all(np.abs(plan) <= P.delta_max + 1e-6)
    u_m1 = max(-P.delta_max, min(P.delta_max, u_prev))
    assert np.all(np.abs(np.diff(np.concatenate([[u_m1], plan]))) <= rate)


def test_solver_failure_is_reported_not_hidden():
    path = tracks.straight(100.0)
    s = initial_state_on_path(path, P, 10.0, 1.5, 15.0)
    cfg = dataclasses.replace(MpcConfig(), max_iter=1)
    cmd, mem = mpc_step(make_lateral_input(s, path, P), MpcMemory(u_prev=0.05), P, cfg)
    assert not cmd.ok
    assert "status" in cmd.diag
    assert cmd.delta == pytest.approx(0.05)   # holds the last applied command (bounded, logged)
    assert mem.fail_count == 1


def test_soft_lane_bound_is_feasible_when_violated():
    path = tracks.straight(100.0)
    s = initial_state_on_path(path, P, 10.0, 1.2, 15.0)
    cmd, _ = mpc_step(make_lateral_input(s, path, P), MpcMemory(), P,
                      dataclasses.replace(MpcConfig(), e_y_max=0.5))
    assert cmd.ok and cmd.delta < 0.0


def test_solve_time_p99_under_5ms():
    """Per step the minimum of 3 passes: an OS preemption hits one pass, a slow step hits all.

    The model and terminal-cost caches are cleared before each pass, so the DARE solves of a new
    speed or curvature stay in the measurement.
    """
    path = tracks.country_road()
    cfg = MpcConfig()
    inputs = [make_lateral_input(initial_state_on_path(path, P, 5.0 + i, 0.1 * math.sin(i), 15.0),
                                 path, P) for i in range(200)]
    passes = []
    for _ in range(3):
        lateral_mpc._model.cache_clear()
        lateral_mpc._terminal_cost.cache_clear()
        mem, times = MpcMemory(), []
        for inp in inputs:
            t0 = time.perf_counter()
            _, mem = mpc_step(inp, mem, P, cfg)
            times.append(time.perf_counter() - t0)
        passes.append(times)
    best = np.min(passes, axis=0)
    p99 = float(np.percentile(best, 99))
    print(f"MPC step p50={np.median(best)*1e3:.2f} ms p99={p99*1e3:.2f} ms")
    assert p99 < 5e-3


class _Stateful:
    def __init__(self, cfg):
        self.cfg, self.mem = cfg, MpcMemory()

    def __call__(self, inp):
        cmd, self.mem = mpc_step(inp, self.mem, P, self.cfg)
        return cmd


def test_closed_loop_converges_from_offset():
    path = tracks.straight(400.0)
    tr = run_lateral(_Stateful(MpcConfig()), path, P, initial_state_on_path(path, P, 5.0, 1.0, 15.0),
                     v_ref=15.0, t_end=12.0)
    assert np.all(tr.ok)
    # same acceptance as the M3 baselines; measured ~-0.40 m overshoot comes from the observer
    # absorbing kinematic-model mismatch during the transient (documented limitation)
    assert abs(tr.e_y[-1]) < 0.05 and np.min(tr.e_y) > -0.5


def test_observer_removes_understeer_bias_on_arc():
    """Model feed-forward OFF (understeer_comp=False): LQR measured ~0.18 m steady bias at
    15 m/s on R=100 (M3); the offset-free observer alone must beat it."""
    path = tracks.arc(radius=100.0, angle=math.pi / 2, lead_in=30.0, lead_out=30.0)
    s0 = initial_state_on_path(path, P, 1.0, 0.0, 15.0)
    # observer property in isolation: no jerk window (its curvature-step transient is tested below)
    tr = run_lateral(_Stateful(MpcConfig(understeer_comp=False, j_lat_max=None)), path, P, s0,
                     v_ref=15.0, t_end=20.0)
    lqr = run_lateral(partial(lqr_step, p=P, cfg=LqrConfig(understeer_comp=False)), path, P, s0,
                      v_ref=15.0, t_end=20.0)
    steady = (tr.s > 80.0) & (tr.s < 30.0 + 100.0 * math.pi / 2)
    steady_l = (lqr.s > 80.0) & (lqr.s < 30.0 + 100.0 * math.pi / 2)
    mpc_bias, lqr_bias = np.max(np.abs(tr.e_y[steady])), np.max(np.abs(lqr.e_y[steady_l]))
    print(f"steady |e_y| MPC+observer={mpc_bias:.3f} m, LQR={lqr_bias:.3f} m")
    assert mpc_bias < 0.05 and mpc_bias < 0.5 * lqr_bias


def test_observer_bias_with_lateral_jerk_limit():
    """Same arc with the default 0.5 s lateral-jerk window (MpcConfig.j_lat_max=5). The track's
    curvature STEP (no clothoid) needs a 2.25 m/s^2 a_y step, which the jerk rule forbids, so the
    entry transient lasts longer [SIM-SURROGATE measured: |e_y| 0.074 m at s=80, 0.021 m from
    s=90]. Checks the observer still removes the bias once settled and the window is honoured."""
    path = tracks.arc(radius=100.0, angle=math.pi / 2, lead_in=30.0, lead_out=30.0)
    s0 = initial_state_on_path(path, P, 1.0, 0.0, 15.0)
    tr = run_lateral(_Stateful(MpcConfig(understeer_comp=False)), path, P, s0, v_ref=15.0,
                     t_end=20.0)
    settled = (tr.s > 90.0) & (tr.s < 30.0 + 100.0 * math.pi / 2)
    assert np.max(np.abs(tr.e_y[settled])) < 0.05
    a_y = tr.v ** 2 * np.tan(tr.delta) / (P.l_f + P.l_r)
    w = round(0.5 / 0.05)
    # 0.5 s mean jerk of the PLANT steering (after actuator lag); small margin for v variation
    assert np.max(np.abs(a_y[w:] - a_y[:-w])) / 0.5 < 5.0 * 1.05


def test_understeer_and_rear_slip_feedforward_remove_steady_bias():
    """M8: L_eff = L + K v^2 plus the rear-slip drift feed-forward match the dynamic plant's
    steady state, so even the plain LQR (no observer) holds the arc [SIM-SURROGATE: nominal
    params - the plant uses the same C_f, C_r, m as the model]."""
    path = tracks.arc(radius=100.0, angle=math.pi / 2, lead_in=30.0, lead_out=30.0)
    s0 = initial_state_on_path(path, P, 1.0, 0.0, 15.0)
    lqr = run_lateral(partial(lqr_step, p=P, cfg=LqrConfig()), path, P, s0, v_ref=15.0,
                      t_end=20.0)
    steady = (lqr.s > 80.0) & (lqr.s < 30.0 + 100.0 * math.pi / 2)
    assert np.max(np.abs(lqr.e_y[steady])) < 0.02


@pytest.mark.parametrize("field", ["e_y", "e_psi", "kappa", "v", "delta_meas"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_input_is_not_absorbing(field, bad):
    """Review M4: a single bad sample must give ok=False + hold, never raise, never poison the
    observer, and the next good sample must succeed."""
    import dataclasses as dc
    path = tracks.straight(200.0)
    mem, cfg = MpcMemory(), MpcConfig()
    for i in range(4):
        st = initial_state_on_path(path, P, 5.0 + i, 0.2, 15.0)
        inp = make_lateral_input(st, path, P)
        if i == 2:
            inp = (dc.replace(inp, **{field: bad}) if field in ("v", "delta_meas")
                   else dc.replace(inp, rear=dc.replace(inp.rear, **{field: bad})))
        cmd, mem = mpc_step(inp, mem, P, cfg)
        assert math.isfinite(mem.d_y) and math.isfinite(mem.d_psi)
        assert cmd.ok is (i != 2) and math.isfinite(cmd.delta)
    assert mem.fail_count == 0
