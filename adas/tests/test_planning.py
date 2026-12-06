"""M10 planning: RSS-style gap acceptance, quintic lateral reference, behaviour statechart, and a
kinematic closed-loop overtake/abort test [SIM-SURROGATE].

The closed-loop test is deliberately simple: constant ego speed, first-order lateral lag
(tau = 0.3 s) tracking the lane_change reference, scripted lead/rear cars. It exercises the
tactical decision and the reference generator, not the plant or the MPC.
"""
from __future__ import annotations

import math

import pytest

from adas.planning.behavior import (BehaviorConfig, BehaviorInputs, BehaviorMemory,
                                    BehaviorState, LaneObject, behavior_step, lane_gap,
                                    lane_of, rss_safe_distance)
from adas.planning.lane_change import (PEAK_QUINTIC_ACCEL, LaneChangeConfig, accel_at,
                                       lane_change_ay_limit, manoeuvre_duration, offset_at,
                                       plan_lane_change, rate_at)

S = BehaviorState
W = 3.5
EGO_L = 4.7
EGO_W = 1.85
DT = 0.05
TAU_LAT = 0.3


def _obj(track_id: int, s_rear: float, l: float, v: float, a: float = 0.0,
         length: float = EGO_L) -> LaneObject:
    return LaneObject(track_id, s_rear, l, v, a, length, EGO_W)


def _inp(t: float, v: float, objects: tuple[LaneObject, ...] = (), v_set: float = 25.0,
         s_front: float = 0.0, engaged: bool = True, left: bool = False,
         right: bool = False) -> BehaviorInputs:
    return BehaviorInputs(t, DT, v, v_set, s_front, EGO_L, objects, engaged, left, right)


# ---------- gap acceptance ----------
def test_rss_distance_matches_the_written_formula():
    cfg = BehaviorConfig(rho=0.5, a_max_rss=2.0, b_rss=4.0)
    vr, vf = 12.0, 7.0
    expected = (vr * 0.5 + 0.5 * 2.0 * 0.5 ** 2
                + (vr + 0.5 * 2.0) ** 2 / (2.0 * 4.0) - vf ** 2 / (2.0 * 4.0))
    assert rss_safe_distance(vr, vf, cfg) == pytest.approx(expected)
    # At standstill the formula still reserves the reaction-time acceleration term.
    assert rss_safe_distance(0.0, 0.0, cfg) == pytest.approx(0.375)
    assert rss_safe_distance(-3.0, 0.0, cfg) == pytest.approx(rss_safe_distance(0.0, 0.0, cfg))


def test_front_gap_boundary_is_safe_exactly_at_d_safe():
    cfg = BehaviorConfig(rho=0.5, a_max_rss=2.0, b_rss=4.0)
    d = rss_safe_distance(10.0, 10.0, cfg)
    assert d == pytest.approx(7.875)
    safe = lane_gap((_obj(1, d, W, 10.0),), 1, 0.0, EGO_L, 10.0, cfg)
    unsafe = lane_gap((_obj(1, d - 0.01, W, 10.0),), 1, 0.0, EGO_L, 10.0, cfg)
    assert safe.front_gap == pytest.approx(d) and safe.safe
    assert not unsafe.safe


def test_rear_gap_boundary_is_safe_exactly_at_d_safe():
    cfg = BehaviorConfig(rho=0.5, a_max_rss=2.0, b_rss=4.0)
    d = rss_safe_distance(12.0, 10.0, cfg)
    assert d == pytest.approx(14.875)
    s_front = 100.0
    s_rear = s_front - EGO_L - d - EGO_L          # rear bumper to ego rear bumper = d
    safe = lane_gap((_obj(2, s_rear, W, 12.0),), 1, s_front, EGO_L, 10.0, cfg)
    unsafe = lane_gap((_obj(2, s_rear + 0.02, W, 12.0),), 1, s_front, EGO_L, 10.0, cfg)
    assert safe.rear_gap == pytest.approx(d) and safe.safe
    assert not unsafe.safe


def test_ttc_rejects_a_gap_that_the_distance_rule_accepts():
    cfg = BehaviorConfig(rho=0.0, a_max_rss=0.0, b_rss=1000.0, ttc_min=2.0)
    assert rss_safe_distance(10.0, 0.0, cfg) < 0.1
    assert not lane_gap((_obj(1, 19.9, W, 0.0),), 1, 0.0, EGO_L, 10.0, cfg).safe
    assert lane_gap((_obj(1, 20.0, W, 0.0),), 1, 0.0, EGO_L, 10.0, cfg).safe


def test_object_alongside_the_ego_blocks_the_lane():
    cfg = BehaviorConfig()
    g = lane_gap((_obj(3, 98.0, W, 10.0),), 1, 100.0, EGO_L, 10.0, cfg)
    assert g.blocked and not g.safe


def test_lane_mapping_uses_the_configured_lane_width():
    cfg = BehaviorConfig()
    assert lane_of(0.0, cfg) == 0
    assert lane_of(3.4, cfg) == 1
    assert lane_of(-3.6, cfg) == -1
    narrow = BehaviorConfig(lc=LaneChangeConfig(lane_width=2.5))
    assert lane_of(3.4, narrow) == 1


# ---------- quintic lateral reference ----------
def test_quintic_peak_lateral_acceleration_and_duration():
    lc = LaneChangeConfig()
    duration = manoeuvre_duration(W, lc.a_y_lc, lc)
    assert duration == pytest.approx(math.sqrt(PEAK_QUINTIC_ACCEL * W / lc.a_y_lc))
    assert duration > lc.t_min
    plan = plan_lane_change(0.0, 0.0, W, lc.a_y_lc, lc)
    assert plan.duration == pytest.approx(duration)
    assert plan.peak_ay == pytest.approx(lc.a_y_lc)
    sampled = max(abs(accel_at(plan, duration * i / 10000)) for i in range(10001))
    assert sampled <= lc.a_y_lc + 1e-9
    assert sampled == pytest.approx(lc.a_y_lc, rel=2e-3)


def test_quintic_endpoint_conditions_and_outside_the_window():
    lc = LaneChangeConfig()
    plan = plan_lane_change(2.0, -1.0, 2.5, lc.a_y_lc, lc)
    end = 2.0 + plan.duration
    assert offset_at(plan, 2.0) == pytest.approx(-1.0)
    assert rate_at(plan, 2.0) == pytest.approx(0.0, abs=1e-12)
    assert accel_at(plan, 2.0) == pytest.approx(0.0, abs=1e-12)
    assert offset_at(plan, end) == pytest.approx(2.5)
    assert rate_at(plan, end) == pytest.approx(0.0, abs=1e-12)
    assert accel_at(plan, end) == pytest.approx(0.0, abs=1e-12)
    assert offset_at(plan, -10.0) == pytest.approx(-1.0)
    assert offset_at(plan, 100.0) == pytest.approx(2.5)
    assert offset_at(plan, 2.0 + 0.5 * plan.duration) == pytest.approx(0.75)


def test_evade_uses_the_higher_lateral_limit_and_is_faster():
    lc = LaneChangeConfig()
    comfort = manoeuvre_duration(W, lc.a_y_lc, lc)
    evade = manoeuvre_duration(W, lc.a_y_evade, lc)
    assert evade < comfort
    assert plan_lane_change(0.0, 0.0, W, lc.a_y_evade, lc).peak_ay == pytest.approx(lc.a_y_evade)


def test_invalid_lateral_limits_raise():
    lc = LaneChangeConfig()
    with pytest.raises(ValueError):
        manoeuvre_duration(W, 0.0, lc)
    with pytest.raises(ValueError):
        plan_lane_change(0.0, 0.0, W, math.nan, lc)


# ---------- behaviour statechart ----------
def test_overtake_sequence_keep_prepare_change_keep():
    cfg = BehaviorConfig()
    mem, states, t = BehaviorMemory(), [], 0.0
    for _ in range(400):
        lead = _obj(1, 120.0 + 15.0 * t, 0.0, 15.0)
        out, mem = behavior_step(_inp(t, 25.0, (lead,), s_front=25.0 * t), mem, cfg)
        states.append(out.state)
        if out.state in (S.LANE_CHANGE, S.EVADE):
            assert out.target_offset == pytest.approx((mem.lane + out.direction) * W)
        else:
            assert out.target_offset == pytest.approx(mem.lane * W)
        t += DT
        if out.state is S.KEEP and S.LANE_CHANGE in states:
            break
    assert S.ABORT_LC not in states
    i_prep = states.index(S.PREPARE_LC)
    i_lc = states.index(S.LANE_CHANGE)
    assert i_prep * DT == pytest.approx(cfg.t_ot, abs=DT)
    assert (i_lc - i_prep) * DT == pytest.approx(cfg.t_prepare, abs=DT)
    # default jurisdiction TH: keeps left, overtakes on the right (lane +1, y right)
    assert states[-1] is S.KEEP and mem.lane == 1
    assert out.target_offset == pytest.approx(W)


def test_lane_change_aborts_when_the_rear_gap_becomes_unsafe():
    cfg = BehaviorConfig()
    mem, states, t = BehaviorMemory(), [], 0.0
    for _ in range(400):
        lead = _obj(1, 120.0 + 15.0 * t, 0.0, 15.0)
        rear = _obj(2, -82.4 + 30.0 * t, W, 30.0)
        # the rear car arrives once the (3 s prepare + quintic) manoeuvre is under way
        objects = (lead, rear) if t >= 5.0 else (lead,)
        out, mem = behavior_step(_inp(t, 25.0, objects, s_front=25.0 * t), mem, cfg)
        states.append(out.state)
        t += DT
        if out.state is S.KEEP and S.ABORT_LC in states:
            break
    assert S.LANE_CHANGE in states and S.ABORT_LC in states
    assert mem.lane == 0 and out.target_offset == 0.0


def test_permission_loss_mid_change_aborts_to_the_origin_lane():
    cfg = BehaviorConfig()
    mem, t = BehaviorMemory(), 0.0
    for _ in range(200):
        lead = _obj(1, 120.0 + 15.0 * t, 0.0, 15.0)
        out, mem = behavior_step(_inp(t, 25.0, (lead,), s_front=25.0 * t), mem, cfg)
        t += DT
        if out.state is S.LANE_CHANGE:
            break
    lead = _obj(1, 120.0 + 15.0 * t, 0.0, 15.0)
    out, mem = behavior_step(_inp(t, 25.0, (lead,), s_front=25.0 * t, engaged=False), mem, cfg)
    assert out.state is S.ABORT_LC and mem.lane == 0


def test_evade_only_when_aeb_cannot_stop_and_the_adjacent_lane_is_free():
    cfg = BehaviorConfig()
    stopped = _obj(1, 25.0, 0.0, 0.0)
    out, _ = behavior_step(_inp(0.0, 20.0, (stopped,)), BehaviorMemory(), cfg)
    assert out.state is S.EVADE and out.direction == 1 and out.target_offset == W

    far = _obj(2, 100.0, 0.0, 0.0)
    out, _ = behavior_step(_inp(0.0, 20.0, (far,)), BehaviorMemory(), cfg)
    assert out.state is S.KEEP

    blocked = (_obj(1, 25.0, 0.0, 0.0), _obj(3, 30.0, W, 0.0), _obj(4, 30.0, -W, 0.0))
    out, _ = behavior_step(_inp(0.0, 20.0, blocked), BehaviorMemory(), cfg)
    assert out.state is S.KEEP


def test_evade_completes_into_the_adjacent_lane():
    cfg = BehaviorConfig()
    stopped = _obj(1, 25.0, 0.0, 0.0)
    out, mem = behavior_step(_inp(0.0, 20.0, (stopped,)), BehaviorMemory(), cfg)
    assert out.state is S.EVADE
    t = DT
    while out.state is S.EVADE and t < 10.0:
        out, mem = behavior_step(_inp(t, 20.0, (stopped,), s_front=20.0 * t), mem, cfg)
        t += DT
    assert out.state is S.KEEP and mem.lane == 1 and out.target_offset == W


def test_driver_indicator_starts_a_lane_change_only_when_engaged():
    cfg = BehaviorConfig()
    out, _ = behavior_step(_inp(0.0, 20.0, left=True, engaged=False), BehaviorMemory(), cfg)
    assert out.state is S.KEEP
    out, mem = behavior_step(_inp(0.0, 20.0, left=True), BehaviorMemory(), cfg)
    assert out.state is S.PREPARE_LC and out.direction == -1
    for k in range(1, 200):
        out, mem = behavior_step(_inp(DT * (k + 1), 20.0, left=True,
                                      s_front=20.0 * DT * (k + 1)), mem, cfg)
        if out.state is S.LANE_CHANGE:
            break
    assert out.state is S.LANE_CHANGE and out.target_offset == pytest.approx(-W)


# ---------- kinematic closed loop ----------
def _overlap(s_front: float, y: float, obj: LaneObject) -> bool:
    ego = (s_front - EGO_L, s_front)
    other = (obj.s_rear, obj.s_rear + obj.length)
    lateral = abs(y - obj.l) < 0.5 * (EGO_W + obj.width)
    return lateral and not (ego[1] <= other[0] or ego[0] >= other[1])


def _closed_loop(rear_v: float, t_end: float, rear_from: float = 5.0):
    cfg = BehaviorConfig()
    mem, y, y_ref, plan = BehaviorMemory(), 0.0, 0.0, None
    states, overlaps, t = [], [], 0.0
    while t <= t_end + 1e-9:
        s_front = 25.0 * t
        lead = _obj(1, 120.0 + 15.0 * t, 0.0, 15.0)
        rear = _obj(2, -82.4 + rear_v * t, W, rear_v)
        objects = (lead, rear) if t >= rear_from else (lead,)
        out, mem = behavior_step(_inp(t, 25.0, objects, s_front=s_front), mem, cfg)
        if plan is None or abs(out.target_offset - plan.offset1) > 1e-9:
            a_y = (cfg.lc.a_y_evade if out.state is S.EVADE
                   else lane_change_ay_limit(25.0, 0.0, cfg.lc))
            plan = plan_lane_change(t, y_ref, out.target_offset, a_y, cfg.lc)
        y_ref = offset_at(plan, t)
        y += DT * (y_ref - y) / TAU_LAT
        states.append(out.state)
        if _overlap(s_front, y, lead) or _overlap(s_front, y, rear):
            overlaps.append(t)
        t += DT
    return states, overlaps, mem, y


def test_closed_loop_overtake_completes_and_never_overlaps():
    states, overlaps, mem, y = _closed_loop(26.0, 10.0)
    assert not overlaps
    assert S.LANE_CHANGE in states
    # default jurisdiction TH: overtake on the right (lane +1)
    assert mem.state is S.KEEP and mem.lane == 1
    assert y == pytest.approx(W, abs=0.02)


def test_closed_loop_aborts_when_the_rear_car_is_fast():
    states, overlaps, mem, y = _closed_loop(30.0, 10.6)
    assert not overlaps
    assert S.LANE_CHANGE in states and S.ABORT_LC in states
    assert mem.state is S.KEEP and mem.lane == 0
    assert y == pytest.approx(0.0, abs=0.02)
