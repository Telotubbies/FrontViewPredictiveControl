"""Feature-level regulatory design targets: AEB FCW lead, ACC gaps, LDW activation + distance
criterion, speed cap, the comfort lateral-jerk layer, the arbiter's bypass rules and the MPC's
matching window bound. Every threshold here is a design target read from the cited regulation,
NOT a compliance claim; the tests verify the implementation meets the target it states.
"""
from __future__ import annotations

import math

import pytest

from adas.arbitration.arbiter import ArbiterConfig, ArbiterInputs, ArbiterMemory, arbiter_step
from adas.control.common import make_lateral_input
from adas.control.lateral_mpc import MpcConfig, MpcMemory, jerk_window, mpc_step
from adas.core.types import LaneEstimate, LatSource, VehicleParams
from adas.features.acc import AccConfig, AccMode, AccMemory, acc_step
from adas.features.aeb import AebConfig, AebLevel, AebMemory, aeb_step
from adas.features.ldw import (LdwConfig, LdwMemory, LdwState, Side, ldw_step,
                               wheel_edge_margin)
from adas.features.speed_planner import SpeedPlannerConfig, SpeedRef, speed_ref_step
from adas.road import tracks
from adas.safety.envelope import (EnvelopeConfig, comfort_delta, delta_limit,
                                  jerk_window_ticks, physical_delta)
from adas.sim.lateral_harness import initial_state_on_path
from adas.supervisor.statechart import SupState

P = VehicleParams()
DT = 0.05
ENV = EnvelopeConfig()
ARB = ArbiterConfig()
S = SupState
W = jerk_window_ticks(DT, ENV)
L = P.l_f + P.l_r


def _lane(e_y: float = 0.0, e_psi: float = 0.0, width: float = 3.5) -> LaneEstimate:
    return LaneEstimate(e_y=e_y, e_psi=e_psi, kappa=0.0, width=width, confidence=1.0,
                        t_meas=0.0)


# ---------------------------------------------------------------- AEB: FCW lead
def test_aeb_holds_partial_full_until_the_fcw_lead_is_met():
    """FCW must be continuously active for t_fcw_lead before PARTIAL/FULL."""
    cfg, mem, states = AebConfig(), AebMemory(), []
    for _ in range(30):
        out, mem = aeb_step(20.0, 15.0, 0.0, 0.0, DT, mem, cfg)   # b_req 7.76 -> FULL request
        states.append(out)
    assert states[0].level is AebLevel.FCW and not states[0].fcw_lead_violated_unavoidable
    first_brake = next(i for i, o in enumerate(states)
                       if o.level in (AebLevel.PARTIAL, AebLevel.FULL))
    assert first_brake == round(cfg.t_fcw_lead / DT)              # 0.8 s of FCW logged
    assert all(o.level is AebLevel.FCW for o in states[:first_brake])
    assert states[first_brake].level is AebLevel.FULL
    assert not any(o.fcw_lead_violated_unavoidable for o in states)


def test_aeb_unavoidable_threat_brakes_immediately_and_flags_it():
    cfg = AebConfig()
    out, mem = aeb_step(10.0, 15.0, 0.0, 0.0, DT, AebMemory(), cfg)   # b_req 25 > |a_full|
    assert out.b_req > abs(cfg.a_full)
    assert out.level is AebLevel.FULL and out.accel == cfg.a_full
    assert out.fcw_lead_violated_unavoidable
    out2, _ = aeb_step(10.0, 15.0, 0.0, 0.0, DT, mem, cfg)            # already braking
    assert out2.level is AebLevel.FULL and not out2.fcw_lead_violated_unavoidable


# ---------------------------------------------------------------- ACC: time gaps
def test_acc_gaps_validation_default_and_below_2s_information():
    cfg = AccConfig()
    assert cfg.gaps == (1.0, 1.5, 1.8, 2.2)
    assert cfg.tau_h == pytest.approx(1.8)                    # default unchanged
    with pytest.raises(ValueError):
        AccConfig(gaps=(0.7,))                                # below ISO 15622 tau_min 0.8
    with pytest.raises(ValueError):
        AccConfig(gaps=())
    with pytest.raises(ValueError):
        AccConfig(gap_index=len(cfg.gaps))
    out, _ = acc_step(True, False, None, 10.0, 0.0, False, AccMemory(), cfg)
    assert out.mode is AccMode.CRUISE and out.gap_below_2s
    out, _ = acc_step(True, False, None, 10.0, 0.0, False, AccMemory(),
                      AccConfig(gap_index=3))                 # 2.2 s
    assert not out.gap_below_2s
    out, _ = acc_step(True, False, None, 10.0, 0.0, False, AccMemory(),
                      AccConfig(gap_index=1))                 # 1.5 s
    assert out.gap_below_2s


# ---------------------------------------------------------------- LDW: speed window
def test_ldw_active_speed_window_boundaries():
    cfg = LdwConfig()
    assert cfg.v_min == pytest.approx(18.06) and cfg.v_max == pytest.approx(36.1)
    states = {v: ldw_step(True, _lane(), v, Side.NONE, DT, LdwMemory(), cfg)[0].state
              for v in (18.0, 18.1, 36.0, 36.2)}
    assert states[18.0] is LdwState.OFF and states[36.2] is LdwState.OFF
    assert states[18.1] is LdwState.ARMED and states[36.0] is LdwState.ARMED


@pytest.mark.parametrize("v_lat", [0.1, 0.3, 0.5])
def test_ldw_distance_criterion_fires_when_the_edge_is_0p3m_past_the_marking(v_lat):
    """e_psi = 0, so TLC stays infinite: only the distance backstop can warn. The warning must
    be on at the first tick the outer edge is 0.3 m beyond the marking inner edge (margin <= 0)."""
    cfg, mem, e_y = LdwConfig(), LdwMemory(), 0.9
    previous_over = False
    warned_at_crossing = False
    for _ in range(80):
        out, mem = ldw_step(True, _lane(e_y), 20.0, Side.NONE, DT, mem, cfg)
        margin, _ = wheel_edge_margin(e_y, 3.5, cfg.vehicle_width, cfg.d_mark)
        over = margin <= 0.0
        if over and not previous_over:
            assert out.state is LdwState.WARN and out.side is Side.RIGHT
            warned_at_crossing = True
        if not over:
            assert out.state is not LdwState.WARN
        previous_over = over
        e_y += v_lat * DT
    assert warned_at_crossing


def test_ldw_indicator_on_the_departure_side_suppresses_the_distance_warning():
    cfg, e_y = LdwConfig(), 1.2                              # 0.075 m past the marking
    assert wheel_edge_margin(e_y, 3.5, cfg.vehicle_width, cfg.d_mark)[0] < 0.0
    lit = ldw_step(True, _lane(e_y), 20.0, Side.RIGHT, DT, LdwMemory(), cfg)[0]
    other = ldw_step(True, _lane(e_y), 20.0, Side.LEFT, DT, LdwMemory(), cfg)[0]
    assert lit.state is LdwState.ARMED                       # driver is leaving on purpose
    assert other.state is LdwState.WARN and other.side is Side.RIGHT


# ---------------------------------------------------------------- speed planner cap
def test_speed_planner_v_legal_max_is_a_hard_cap():
    cfg = SpeedPlannerConfig(v_legal_max=30.0)
    ref = speed_ref_step(SpeedRef(35.0, 0.0, 35.0), 40.0, DT, cfg)
    assert ref.v_ref == pytest.approx(30.0)
    assert ref.a_ref < 0.0                                   # recomputed to match the clamp
    below = speed_ref_step(SpeedRef(20.0, 0.0, 20.0), 20.0, DT, cfg)
    assert below.v_ref == pytest.approx(20.0, abs=1e-6)      # a non-binding cap is a no-op
    with pytest.raises(ValueError):
        speed_ref_step(SpeedRef(35.0, 0.0, 35.0), 40.0, DT, SpeedPlannerConfig(v_legal_max=-1.0))


# ---------------------------------------------------------------- envelope jerk layers
@pytest.mark.parametrize("v", [10.0, 25.0, 36.0])
def test_comfort_delta_keeps_the_0p5s_mean_lateral_jerk_inside_5(v):
    """Drive a large target step after the window history exists; every 0.5 s mean of the
    kinematic d a_y/dt of the APPLIED command must stay <= j_lat_max."""
    applied: list[float] = []
    for k in range(120):
        target = 0.1 if k < 40 else 0.6
        prev = applied[-1] if applied else 0.0
        start = applied[k - W] if len(applied) >= W else None
        applied.append(comfort_delta(target, prev, start, v, P, ENV))
    assert applied[40] < 0.6                                 # the step was actually clamped
    for k in range(W, len(applied)):
        ay_new = v * v * math.tan(applied[k]) / L
        ay_old = v * v * math.tan(applied[k - W]) / L
        assert abs(ay_new - ay_old) / ENV.t_jerk_window <= ENV.j_lat_max + 1e-6


def test_physical_delta_does_not_apply_the_lateral_jerk_bound():
    v, target = 36.0, 0.2
    out = physical_delta(target, 0.0, v, DT, P, ENV)
    assert out == pytest.approx(delta_limit(v, P, ENV))      # actuator rate then magnitude clamp
    mean_jerk = v * v * math.tan(out) / L / ENV.t_jerk_window
    assert mean_jerk > 2.0 * ENV.j_lat_max                   # 12 m/s^3 over 0.5 s: unbounded
    bounded = comfort_delta(target, 0.0, 0.0, v, P, ENV)     # with a window history at 0
    assert bounded < 0.5 * out


def test_arbiter_applies_comfort_delta_only_to_nominal_system_steering():
    delta_driver = 0.1
    primed = ArbiterMemory(delta_prev=0.0, delta_hist=tuple([0.0] * W))
    comfort = comfort_delta(delta_driver, 0.0, 0.0, 36.0, P, ENV)
    # STANDBY is the driver's own steering: the comfort jerk bound must not apply
    out, _ = arbiter_step(ArbiterInputs(state=S.STANDBY, v=36.0, lat={}, a_speed=0.0,
                                       delta_driver=delta_driver), primed, DT, P, ENV, ARB)
    assert out.cmd.delta == pytest.approx(physical_delta(delta_driver, 0.0, 36.0, DT, P, ENV))
    assert out.cmd.delta > 2.0 * comfort
    # ENGAGED nominal: comfort_delta runs; ENGAGED emergency (EVADE): it is bypassed
    base = dict(state=S.ENGAGED, v=36.0, lat={LatSource.MPC: delta_driver}, a_speed=0.0)
    nominal, _ = arbiter_step(ArbiterInputs(**base), primed, DT, P, ENV, ARB)
    emerge, _ = arbiter_step(ArbiterInputs(**base, lat_emergency=True), primed, DT, P, ENV, ARB)
    assert nominal.cmd.delta == pytest.approx(physical_delta(comfort, 0.0, 36.0, DT, P, ENV))
    assert emerge.cmd.delta == pytest.approx(physical_delta(delta_driver, 0.0, 36.0, DT, P, ENV))
    assert emerge.cmd.delta > 2.0 * nominal.cmd.delta


# ---------------------------------------------------------------- MPC window bound
def _window_mean_jerk(a: float, b: float, v: float) -> float:
    """Kinematic mean |d a_y/dt| over one t_jerk_window between two applied angles."""
    return v * v * abs(math.tan(b) - math.tan(a)) / L / ENV.t_jerk_window


def test_mpc_plan_respects_the_lateral_jerk_window():
    path = tracks.straight(300.0)
    v = 30.0
    inp = make_lateral_input(initial_state_on_path(path, P, 20.0, 1.0, v, 0.0), path, P)
    cfg = MpcConfig()
    cmd, mem = mpc_step(inp, MpcMemory(u_prev=0.0), P, cfg)
    assert cmd.ok, cmd.diag
    w, plan = jerk_window(cfg), mem.u_plan
    for k in range(w, len(plan)):
        # rows for k >= W are a documented linearisation about u_prev; allow 2% for it
        assert _window_mean_jerk(plan[k - w], plan[k], v) <= 1.02 * cfg.j_lat_max
    assert cmd.delta < 0.0                                   # offset right -> steers left


def test_mpc_first_move_respects_the_lateral_jerk_window_with_history():
    """With an applied history the first planned move must obey the same window bound as the
    arbiter, so the comfort layer cannot cut the plan off outside the loop."""
    path = tracks.straight(300.0)
    v = 30.0
    inp = make_lateral_input(initial_state_on_path(path, P, 20.0, 1.0, v, 0.0), path, P)
    cfg = MpcConfig()
    mem = MpcMemory(u_prev=0.0, u_hist=tuple([0.0] * jerk_window(cfg)))
    cmd, _ = mpc_step(inp, mem, P, cfg)
    assert cmd.ok, cmd.diag
    assert _window_mean_jerk(0.0, cmd.delta, v) <= cfg.j_lat_max + 1e-6
    assert abs(cmd.delta) < 0.5 * P.delta_rate_max * cfg.dt  # the jerk window is binding


# ---------------------------------------------------------------- supplementary: gap law, early LDW
def test_acc_every_selectable_gap_is_used_in_the_distance_law():
    for i, gap in enumerate(AccConfig().gaps):
        cfg = AccConfig(gap_index=i)
        assert cfg.tau_h == pytest.approx(gap)
        out, _ = acc_step(True, False, 30.0, 20.0, 20.0, False, AccMemory(), cfg)
        assert out.d_des == pytest.approx(cfg.d0 + gap * 20.0)


@pytest.mark.parametrize("v_lat", [0.1, 0.3, 0.5])
def test_ldw_warns_strictly_before_the_0p3m_overhang(v_lat):
    """Constant lateral speed on a straight lane at 20 m/s: the TLC criterion (the early
    criterion) must fire before the distance backstop's 0.3 m overhang is reached, at every
    lateral speed the regulation's distance criterion covers."""
    cfg = LdwConfig()
    e_psi = math.asin(v_lat / 20.0)
    threshold = 0.5 * 3.5 + cfg.d_mark - 0.5 * cfg.vehicle_width
    mem, warned_at, over_at = LdwMemory(), None, None
    for k in range(int(30.0 / DT) + 1):
        e_y = v_lat * k * DT
        out, mem = ldw_step(True, _lane(e_y, e_psi), 20.0, Side.NONE, DT, mem, cfg)
        if out.state is LdwState.WARN and warned_at is None:
            warned_at = k
            assert out.side is Side.RIGHT
        if e_y >= threshold:
            over_at = k
            assert wheel_edge_margin(e_y, 3.5, cfg.vehicle_width, cfg.d_mark)[0] <= 0.0
            break
    assert warned_at is not None and over_at is not None
    assert warned_at < over_at
