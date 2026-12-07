"""Deterministic bug-reproducing regression tests for planning, control & safety.

Audit scope (read-only audit; tests only):
  - adas/planning/behavior.py
  - adas/planning/lane_change.py
  - adas/planning/route.py
  - adas/control/lateral_mpc.py
  - adas/safety/rss.py
  - adas/safety/monitors.py

P0/P1 tests assert the correct safe behavior (failing until fixed, then acting as
regression tests). P2 tests are marked xfail so they document medium issues without
blocking the P0/P1 gate.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from adas.control.common import make_lateral_input
from adas.control.lateral_mpc import MpcConfig, MpcMemory, mpc_step
from adas.core.types import ActuatorCmd, LaneEstimate, VehicleParams
from adas.planning.behavior import (
    BehaviorConfig,
    BehaviorInputs,
    BehaviorMemory,
    BehaviorState,
    LaneObject,
    behavior_step,
    lane_gap,
)
from adas.planning.lane_change import (
    LaneChangeConfig,
    accel_at,
    manoeuvre_duration,
    plan_lane_change,
    plan_lane_change_checked,
    rate_at,
)
from adas.planning.route import a_star, build_graph
from adas.road import tracks
from adas.safety.monitors import MonitorConfig, MonitorInputs, MonitorMemory, monitor_step
from adas.safety.rss import RssObject, RssParams, proper_response
from adas.sim.lateral_harness import initial_state_on_path

S = BehaviorState
P = VehicleParams()


def _beh_inp(**kw) -> BehaviorInputs:
    base = dict(
        t=0.0,
        dt=0.05,
        v=25.0,
        v_set=25.0,
        s_front=100.0,
        ego_length=4.7,
        engaged=True,
    )
    base.update(kw)
    return BehaviorInputs(**base)


def _mpc_inp():
    path = tracks.straight(200.0)
    s = initial_state_on_path(path, P, 20.0, 0.3, 10.0, 0.0)
    return make_lateral_input(s, path, P)


def _mon_inp(**kw) -> MonitorInputs:
    lane = LaneEstimate(0.0, 0.0, 0.0, 3.5, 0.9, 1.0, True)
    base = dict(
        t=1.0,
        frame_image=10,
        frame_snapshot=10,
        lane=lane,
        solver_ok=True,
        compute_time=0.01,
        dt=0.05,
        last_cmd=ActuatorCmd(0.0, 0.0),
    )
    base.update(kw)
    return MonitorInputs(**base)


# =============================================================================
# P0 CRITICAL BUGS
# =============================================================================


def test_p0_rss_ego_lateral_velocity_sign() -> None:
    """adas/safety/rss.py:90 — v_l_ego sign is inverted in toward_ego."""
    p = RssParams()
    cmd_right = ActuatorCmd(delta=0.05, accel=0.0)
    right_obj = RssObject(s_rear=98.0, l=2.6, v=20.0, length=4.5, width=1.9, v_l=0.0)
    # lat_gap = 2.6 - 1.9 = 0.7 m. At v_l_ego = +1.5 (moving RIGHT towards right_obj),
    # d_lat_min(1.5, 0.0) > 1.7 m > 0.7 m -> MUST be lat_unsafe_right.
    # At v_l_ego = -1.5 (moving LEFT away), d_lat_min(-1.5, 0.0) == mu = 0.3 < 0.7 -> safe.
    res_toward = proper_response(cmd_right, 100.0, 0.0, 1.9, 20.0, [right_obj], p, v_l_ego=1.5)
    res_away = proper_response(cmd_right, 100.0, 0.0, 1.9, 20.0, [right_obj], p, v_l_ego=-1.5)
    assert res_toward.lat_unsafe_right and res_toward.cmd.delta <= 0.0
    assert not res_away.lat_unsafe_right and res_away.cmd.delta == pytest.approx(0.05)

    # Symmetric check on the left side (d_l < 0): v_l_ego = -1.5 moves towards left_obj.
    cmd_left = ActuatorCmd(delta=-0.05, accel=0.0)
    left_obj = RssObject(s_rear=98.0, l=-2.6, v=20.0, length=4.5, width=1.9, v_l=0.0)
    res_l_toward = proper_response(cmd_left, 100.0, 0.0, 1.9, 20.0, [left_obj], p, v_l_ego=-1.5)
    res_l_away = proper_response(cmd_left, 100.0, 0.0, 1.9, 20.0, [left_obj], p, v_l_ego=1.5)
    assert res_l_toward.lat_unsafe_left and res_l_toward.cmd.delta >= 0.0
    assert not res_l_away.lat_unsafe_left and res_l_away.cmd.delta == pytest.approx(-0.05)


def test_p0_rss_in_lane_overlapping_object_triggers_lon_unsafe() -> None:
    """adas/safety/rss.py:84-88 — active overlap (-o.length < gap < 0) ignores lon_unsafe."""
    p = RssParams()
    cmd = ActuatorCmd(delta=0.0, accel=1.5)
    # Ego front bumper at s_front=100.0 is 0.5 m past the lead vehicle's rear bumper (99.5..104.0).
    overlapping = RssObject(s_rear=99.5, l=0.0, v=10.0, length=4.5, width=1.9)
    res = proper_response(cmd, 100.0, 0.0, 1.9, 20.0, [overlapping], p)
    assert res.lon_unsafe and res.cmd.accel <= -p.b_min_lon

    # Object completely behind ego's front bumper (90.0..94.5 < 100.0) is a follower, not a leader.
    behind = RssObject(s_rear=90.0, l=0.0, v=20.0, length=4.5, width=1.9)
    res_behind = proper_response(cmd, 100.0, 0.0, 1.9, 20.0, [behind], p)
    assert not res_behind.lon_unsafe


def test_p0_mpc_nan_u_prev_does_not_poison_cmd_or_memory() -> None:
    """adas/control/lateral_mpc.py:250,253-255 — NaN mem.u_prev bypasses clamp and locks MPC."""
    inp = _mpc_inp()
    cfg = MpcConfig()
    cmd1, mem1 = mpc_step(inp, MpcMemory(u_prev=math.nan), P, cfg)
    assert math.isfinite(cmd1.delta)
    assert math.isfinite(mem1.u_prev)
    assert all(math.isfinite(u) for u in mem1.u_hist)

    cmd2, mem2 = mpc_step(inp, mem1, P, cfg)
    assert cmd2.ok and math.isfinite(cmd2.delta)
    assert math.isfinite(mem2.u_prev)


def test_p0_mpc_nan_observer_memory_does_not_cause_absorbing_failure() -> None:
    """adas/control/lateral_mpc.py:226-232,267 — NaN d_y/x1_pred persists as absorbing failure."""
    inp = _mpc_inp()
    cfg = MpcConfig()
    for bad_mem in (MpcMemory(d_y=math.nan), MpcMemory(x1_pred=(math.nan, 0.0))):
        cmd1, mem1 = mpc_step(inp, bad_mem, P, cfg)
        assert math.isfinite(cmd1.delta)
        assert math.isfinite(mem1.d_y) and math.isfinite(mem1.d_psi)
        cmd2, _ = mpc_step(inp, mem1, P, cfg)
        assert cmd2.ok and math.isfinite(cmd2.delta)


def test_p0_behavior_nan_inputs_do_not_crash_or_spurious_evade() -> None:
    """adas/planning/behavior.py:196,201,217,244,313,319 — NaN crashes or triggers unsafe choices."""
    cfg = BehaviorConfig()
    # 1. NaN lateral offset must not crash lane_of / behavior_step.
    out, _ = behavior_step(
        _beh_inp(objects=(LaneObject(1, 150.0, math.nan, 20.0),)), BehaviorMemory(), cfg
    )
    assert out.state is S.KEEP

    # 2. NaN ego speed must not bypass v_min_evade and crash required_deceleration.
    out, _ = behavior_step(
        _beh_inp(v=math.nan, objects=(LaneObject(1, 120.0, 0.0, 20.0),)), BehaviorMemory(), cfg
    )
    assert out.state is S.KEEP

    # 3. NaN lead speed at 30 m ahead must NOT be treated as 0 m/s causing spurious EVADE.
    out, _ = behavior_step(
        _beh_inp(v=25.0, objects=(LaneObject(1, 130.0, 0.0, math.nan),)), BehaviorMemory(), cfg
    )
    assert out.state is not S.EVADE

    # 4. NaN rear object speed in target lane must NOT be treated as 0 m/s (safe=False required).
    rear_nan = LaneObject(2, 100.0 - 4.7 - 25.0 - 4.7, 3.5, math.nan)
    g = lane_gap((rear_nan,), 1, 100.0, 4.7, 20.0, cfg)
    assert not g.safe


# =============================================================================
# P1 HIGH BUGS
# =============================================================================


def test_p1_behavior_straddling_wide_object_blocks_lane_gap() -> None:
    """adas/planning/behavior.py:269,298 — wide/straddling vehicle ignored by discrete lane_of."""
    cfg = BehaviorConfig()
    # Wide truck centered at l=5.3 m (lane_of == 2) with width 2.5 m covers l in [4.05, 6.55],
    # encroaching 1.2 m into lane 1 ([1.75, 5.25]) alongside the ego.
    truck = LaneObject(3, s_rear=98.0, l=5.3, v=25.0, length=12.0, width=2.5)
    g = lane_gap((truck,), 1, 100.0, 4.7, 25.0, cfg)
    assert not g.safe
    out, _ = behavior_step(_beh_inp(indicator_right=True, objects=(truck,)), BehaviorMemory(), cfg)
    assert out.state is S.KEEP


def test_p1_behavior_evade_respects_disengage_and_preserves_abort_duration() -> None:
    """adas/planning/behavior.py:511-528 — EVADE ignores engaged=False and drops abort duration."""
    cfg = BehaviorConfig()
    lead = LaneObject(1, 110.0, 0.0, 0.0)
    out1, mem1 = behavior_step(_beh_inp(t=0.0, objects=(lead,)), BehaviorMemory(), cfg)
    assert out1.state is S.EVADE

    # Disengaging during EVADE must abort/leave EVADE rather than continuing autonomously.
    out_dis, _ = behavior_step(_beh_inp(t=0.05, objects=(lead,), engaged=False), mem1, cfg)
    assert out_dis.state is not S.EVADE

    # Aborting EVADE (target lane blocked, origin lane now safe) must preserve a positive
    # evade/abort duration rather than resetting duration=0.0 (falling back to slow ~4.88s LC).
    obs_abort = (LaneObject(2, 105.0, 3.5, 0.0),)
    out_ab, mem_ab = behavior_step(_beh_inp(t=0.05, objects=obs_abort), mem1, cfg)
    assert out_ab.state is S.ABORT_LC
    max_abort_dur = manoeuvre_duration(cfg.lc.lane_width, cfg.lc.a_y_abort, cfg.lc) + 1e-6
    assert 0.0 < mem_ab.duration <= max_abort_dur


def test_p1_lane_change_checked_rejects_nonfinite_kappa_and_v() -> None:
    """adas/planning/lane_change.py:170-175 — NaN/Inf kappa or v passes total_ay > limit check."""
    lc = LaneChangeConfig()
    assert plan_lane_change_checked(0.0, 0.0, 3.5, 20.0, math.nan, lc) is None
    assert plan_lane_change_checked(0.0, 0.0, 3.5, 20.0, math.inf, lc) is None
    assert plan_lane_change_checked(0.0, 0.0, 3.5, math.nan, 0.0, lc) is None
    assert plan_lane_change_checked(0.0, 0.0, 3.5, math.inf, 0.01, lc) is None


def test_p1_route_branching_uses_per_edge_lengths_and_rejects_nan() -> None:
    """adas/planning/route.py:33,37,41,77 — first outgoing edge wins at forks; NaN length allowed."""
    # Node S branches to B (cost 50) listed before A (cost 1). True shortest path is S->A->G (11).
    g = build_graph([("S", "B", 50.0), ("S", "A", 1.0), ("A", "G", 10.0), ("B", "G", 10.0)])
    route = a_star(g, "S", "G")
    assert route is not None
    assert route.lanes == ("S", "A", "G")
    assert sum(route.lengths[:-1]) == pytest.approx(11.0)

    with pytest.raises(ValueError):
        build_graph([("S", "G", float("nan"))])


def test_p1_mpc_accepts_numpy_scalar_kappa_ref() -> None:
    """adas/control/lateral_mpc.py:109 — numpy scalar / 0-D array kappa_ref raises TypeError."""
    inp = _mpc_inp()
    cfg = MpcConfig()
    for k_ref in (np.float32(0.01), np.int64(0), np.array(0.01)):
        cmd, _ = mpc_step(inp, MpcMemory(), P, cfg, kappa_ref=k_ref)
        assert cmd.ok and math.isfinite(cmd.delta)


def test_p1_monitors_nonfinite_time_and_compute_time_fail_safe() -> None:
    """adas/safety/monitors.py:88,101,116-120 — NaN inp.t or compute_time defeats M2/M5/stall."""
    cfg = MonitorConfig()
    h_t, _ = monitor_step(_mon_inp(t=math.nan), MonitorMemory(), P, cfg)
    assert not h_t.ok

    h_c, mem_c = monitor_step(
        _mon_inp(compute_time=math.nan), MonitorMemory(overrun=cfg.n_overrun - 1), P, cfg
    )
    assert not h_c.ok or mem_c.overrun > 0


# =============================================================================
# P2 MEDIUM BUGS (marked xfail so P0/P1 gate stays clean if deferred)
# =============================================================================


@pytest.mark.xfail(
    strict=False, reason="P2: adas/planning/behavior.py:390 only returns home from lane==side"
)
def test_p2_behavior_return_home_from_lane_two() -> None:
    """In TH overtake_side=+1, ego in lane +2 should consider returning left (-1) when +3 blocked."""
    cfg = BehaviorConfig()
    mem = BehaviorMemory(lane=2)
    for k in range(60):
        t = 0.05 * k
        lead = LaneObject(1, 100.0 + 15.0 * t, 2 * 3.5, 15.0)
        block = LaneObject(2, 25.0 * t - 2.0, 3 * 3.5, 25.0)
        out, mem = behavior_step(_beh_inp(t=t, s_front=25.0 * t, objects=(lead, block)), mem, cfg)
        if out.state is S.PREPARE_LC:
            break
    assert out.state is S.PREPARE_LC and out.direction == -1


@pytest.mark.xfail(
    strict=False,
    reason="P2: adas/planning/behavior.py:436-468 ignores opposite indicator in PREPARE_LC",
)
def test_p2_behavior_prepare_lc_honors_opposite_driver_indicator() -> None:
    cfg = BehaviorConfig()
    out, mem = behavior_step(_beh_inp(t=0.0, indicator_right=True), BehaviorMemory(), cfg)
    assert out.state is S.PREPARE_LC and out.direction == 1
    out2, _ = behavior_step(_beh_inp(t=0.05, indicator_left=True), mem, cfg)
    assert out2.direction != 1


@pytest.mark.xfail(
    strict=False,
    reason="P2: adas/planning/lane_change.py:142,208,220 zero-before-t0 & t_min=0 div0",
)
def test_p2_lane_change_general_quintic_zero_before_t0_and_t_min_zero() -> None:
    cfg = LaneChangeConfig()
    plan = plan_lane_change(2.0, 0.0, 3.5, 2.0, cfg, rate0=1.0, accel0=0.5)
    assert rate_at(plan, 1.0) == 0.0
    assert accel_at(plan, 1.0) == 0.0
    zero_plan = plan_lane_change(0.0, 1.0, 1.0, 1.0, LaneChangeConfig(t_min=0.0))
    assert math.isfinite(zero_plan.peak_ay)
