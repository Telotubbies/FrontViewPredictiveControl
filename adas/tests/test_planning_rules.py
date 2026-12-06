"""[SIM-SURROGATE] Boundary tests for the lane-change timing/geometry rules of planning.

Each check pins one regulation-derived design target to a numeric boundary:
  * lateral acceleration: v^2 |kappa| + 1.0 m/s^2 (aligned with UN R79 Cat C, not certified);
  * signalling: 3 s (UN R171) and 30 m (Thai Land Traffic Act B.E. 2522 s.36) before the motion,
    cancel after 7 s (UN R171), manoeuvre < 5 s (UN R79 Cat C);
  * rear gap: UN R79 Cat C S_critical with a = 3 m/s^2, t_B = 0.4 s, t_G = 1 s, plus the 55 m
    minimum rear detection range;
  * jurisdiction: Thailand overtakes on the right (s.44-49), solid lines block, returning to the
    origin lane is allowed.
All numbers are PROPOSED surrogate values. Nothing here is a compliance claim.
"""
from __future__ import annotations

import math

import pytest

from adas.features.ldw import Side
from adas.planning.behavior import (R79_MIN_REAR_RANGE, BehaviorConfig, BehaviorInputs,
                                    BehaviorMemory, BehaviorOutput, BehaviorState,
                                    LaneObject, behavior_step, lane_gap, r79_s_critical,
                                    rear_range_ok, rss_safe_distance,
                                    signal_requirements_met)
from adas.planning.lane_change import (PEAK_QUINTIC_ACCEL, LaneChangeConfig, accel_at,
                                       feasible_duration, lane_change_ay_limit,
                                       manoeuvre_duration, plan_lane_change,
                                       plan_lane_change_checked, total_lateral_accel)
from adas.planning.rules import (MOTORWAY_KMH, RulesConfig, legal_speed_ms, rules_for)

S = BehaviorState
W = 3.5
EGO_L = 4.7
EGO_W = 1.85
DT = 0.05
V_SET = 25.0


def _obj(track_id: int, s_rear: float, l: float, v: float, a: float = 0.0,
         length: float = EGO_L) -> LaneObject:
    return LaneObject(track_id, s_rear, l, v, a, length, EGO_W)


def _inp(t: float, v: float, objects: tuple[LaneObject, ...] = (), left: bool = False,
         right: bool = False, s: float | None = None) -> BehaviorInputs:
    return BehaviorInputs(t, DT, v, V_SET, v * t if s is None else s, EGO_L, objects, True,
                          left, right)


def _solid_inp(t: float, v: float, left: bool = False, right: bool = False,
               solid_left: bool = False, solid_right: bool = False) -> BehaviorInputs:
    return BehaviorInputs(t, DT, v, V_SET, v * t, EGO_L, (), True, left, right,
                          0.0, solid_left, solid_right)


def _drive(cfg: BehaviorConfig, *, v: float = 25.0, lead: bool = True, lead_v: float = 15.0,
           lead_s0: float = 120.0, left: bool = False, right: bool = False,
           solid_left: bool = False, solid_right: bool = False, kappa: float = 0.0,
           ticks: int = 400) -> tuple[list[BehaviorOutput], BehaviorMemory]:
    """Ego at constant v behind a slower lead in lane 0, one behaviour step per DT."""
    mem, log, t = BehaviorMemory(), [], 0.0
    for _ in range(ticks):
        objs = (_obj(1, lead_s0 + lead_v * t, 0.0, lead_v),) if lead else ()
        out, mem = behavior_step(
            BehaviorInputs(t, DT, v, V_SET, v * t, EGO_L, objs, True, left, right,
                           kappa, solid_left, solid_right), mem, cfg)
        log.append(out)
        t += DT
    return log, mem


def _first(log: list[BehaviorOutput], state: BehaviorState) -> int:
    for i, o in enumerate(log):
        if o.state is state:
            return i
    raise AssertionError(f"{state.value} never occurred")


def _completion(log: list[BehaviorOutput]) -> int:
    """Index of the first tick after the first LANE_CHANGE run."""
    i = _first(log, S.LANE_CHANGE)
    while log[i].state is S.LANE_CHANGE:
        i += 1
    return i


# ---------- 1. lateral acceleration: lane curvature + 1.0 m/s^2 ----------
def test_lane_change_budget_is_the_lane_curvature_plus_one():
    lc = LaneChangeConfig()
    assert lc.a_y_lc == pytest.approx(1.0)            # UN R79 Cat C additional allowance
    assert lane_change_ay_limit(25.0, 0.0, lc) == pytest.approx(1.0)
    assert lane_change_ay_limit(25.0, 0.002, lc) == pytest.approx(625.0 * 0.002 + 1.0)
    # sign free: kappa > 0 is a right turn, the budget only needs its magnitude
    assert lane_change_ay_limit(20.0, -0.004, lc) == pytest.approx(400.0 * 0.004 + 1.0)


def test_quintic_total_lateral_acceleration_stays_inside_the_r79_budget():
    lc = LaneChangeConfig()
    for v in (10.0, 25.0, 33.0):
        for kappa in (0.0, 0.0015, -0.004):
            limit = lane_change_ay_limit(v, kappa, lc)
            plan = plan_lane_change_checked(0.0, 0.0, W, v, kappa, lc)
            assert plan is not None and plan.duration <= lc.t_max
            peak = max(abs(accel_at(plan, plan.duration * i / 2000.0)) for i in range(2001))
            assert peak <= lc.a_y_lc + 1e-9              # manoeuvre = the additional part
            assert total_lateral_accel(plan, v, kappa) <= limit + 1e-9
            assert total_lateral_accel(plan, v, kappa) == pytest.approx(
                v * v * abs(kappa) + plan.peak_ay)
            # 15 % below the allowance: tracking overshoot measured up to 1.13x on the LC-* runs
            assert plan.peak_ay == pytest.approx(lc.k_track * lc.a_y_lc)


def test_wide_lane_uses_the_full_allowance_before_refusing():
    lc = LaneChangeConfig()
    plan = plan_lane_change_checked(0.0, 0.0, 4.2, 25.0, 0.0, lc)     # 0.85 would need 5.3 s
    assert plan is not None and plan.duration == pytest.approx(lc.t_max)
    assert lc.k_track * lc.a_y_lc < plan.peak_ay <= lc.a_y_lc


def test_evade_keeps_its_own_higher_limit():
    lc = LaneChangeConfig()
    assert lc.a_y_evade == pytest.approx(4.0)
    comfort = manoeuvre_duration(W, lc.a_y_lc, lc)
    evade = manoeuvre_duration(W, lc.a_y_evade, lc)
    assert evade < comfort
    assert plan_lane_change(0.0, 0.0, W, lc.a_y_evade, lc).peak_ay == pytest.approx(lc.a_y_evade)


# ---------- 2. indicator timing ----------
def test_regulatory_defaults():
    cfg = BehaviorConfig()
    assert cfg.t_prepare == pytest.approx(3.0)        # UN R171: indicator >= 3 s before
    assert cfg.d_signal_min == pytest.approx(30.0)    # Thai Act s.36: signal >= 30 m before
    assert cfg.t_abort == pytest.approx(7.0)          # UN R171: cancel if no start within 7 s
    assert cfg.lc.t_max == pytest.approx(5.0)         # UN R79 Cat C: complete in < 5 s
    assert cfg.lc.a_y_lc == pytest.approx(1.0)
    assert cfg.rear_sensing_range >= R79_MIN_REAR_RANGE
    assert (cfg.r79_a, cfg.r79_t_b, cfg.r79_t_g) == (3.0, 0.4, 1.0)
    assert cfg.rules.jurisdiction == "TH"


def test_signal_time_boundary_2_9_vs_3_1_s():
    cfg = BehaviorConfig()
    assert not signal_requirements_met(2.9, 100.0, cfg)
    assert signal_requirements_met(3.0, 100.0, cfg)
    assert signal_requirements_met(3.1, 100.0, cfg)


def test_signal_distance_boundary_29_vs_31_m():
    cfg = BehaviorConfig()
    assert not signal_requirements_met(5.0, 29.0, cfg)
    assert signal_requirements_met(5.0, 30.0, cfg)
    assert signal_requirements_met(5.0, 31.0, cfg)


def test_distance_minimum_delays_the_manoeuvre_at_low_speed():
    """At 8 m/s the 3 s time minimum would fire at 24 m, so the 30 m rule binds at 3.75 s."""
    cfg = BehaviorConfig()
    log, _ = _drive(cfg, v=8.0, lead=False, left=True, ticks=200)
    i_prep = _first(log, S.PREPARE_LC)
    i_lc = _first(log, S.LANE_CHANGE)
    t_signal = (i_lc - i_prep) * DT
    assert t_signal == pytest.approx(3.75, abs=DT)
    assert 8.0 * t_signal >= cfg.d_signal_min - 1.0
    assert t_signal > cfg.t_prepare                  # the distance rule delayed the start


def test_lateral_motion_never_starts_before_both_minima():
    cfg = BehaviorConfig()
    log, _ = _drive(cfg, ticks=400)
    i_prep = _first(log, S.PREPARE_LC)
    i_lc = _first(log, S.LANE_CHANGE)
    t_signal = (i_lc - i_prep) * DT
    assert t_signal >= cfg.t_prepare - DT
    assert 25.0 * t_signal >= cfg.d_signal_min


def test_prepare_cancels_at_seven_seconds_without_a_start():
    """Crawling at 3 m/s cannot cover 30 m in 7 s, so the request is cancelled at t_abort."""
    cfg = BehaviorConfig()
    mem, log, t = BehaviorMemory(), [], 0.0
    for _ in range(200):
        out, mem = behavior_step(_inp(t, 3.0, left=True), mem, cfg)
        log.append(out)
        t += DT
    i_prep = _first(log, S.PREPARE_LC)
    keep_after = [i for i in range(i_prep + 1, len(log)) if log[i].state is S.KEEP]
    assert keep_after, "the prepare state never returned to KEEP"
    i_keep = keep_after[0]
    assert (i_keep - i_prep) * DT == pytest.approx(cfg.t_abort, abs=DT)
    assert log[i_keep - 1].state is S.PREPARE_LC
    assert "timeout" in log[i_keep].reason
    assert log[i_keep + 1].state is S.PREPARE_LC    # the still-held indicator re-requests


def test_lane_change_longer_than_five_seconds_is_refused():
    lc = LaneChangeConfig()
    assert feasible_duration(W, lc.a_y_lc, lc) == pytest.approx(
        math.sqrt(PEAK_QUINTIC_ACCEL * W / lc.a_y_lc))
    assert feasible_duration(W, lc.a_y_lc, lc) <= lc.t_max
    assert feasible_duration(10.0, lc.a_y_lc, lc) is None       # 7.6 s > 5 s
    assert plan_lane_change_checked(0.0, 0.0, 10.0, 25.0, 0.0, lc) is None
    assert plan_lane_change_checked(0.0, 0.0, W, 25.0, 0.0, lc) is not None
    wide = BehaviorConfig(lc=LaneChangeConfig(lane_width=10.0))
    log, mem = _drive(wide, ticks=100)
    assert S.PREPARE_LC not in [o.state for o in log]
    assert "refused" in log[-1].reason and mem.lane == 0


def test_indicator_is_on_through_the_manoeuvre_and_off_within_half_a_second():
    cfg = BehaviorConfig()
    log, mem = _drive(cfg, ticks=400)
    i_prep = _first(log, S.PREPARE_LC)
    i_end = _completion(log)
    assert all(log[i].indicator_cmd is Side.RIGHT for i in range(i_prep, i_end))
    last_on = max(i for i in range(i_end) if log[i].indicator_cmd is not Side.NONE)
    assert (i_end - last_on) * DT <= 0.5
    assert log[i_end].state is S.KEEP and log[i_end].indicator_cmd is Side.NONE
    assert mem.lane == 1


def test_driver_indicator_side_is_signalled():
    cfg = BehaviorConfig()
    log, _ = _drive(cfg, v=20.0, lead=False, left=True, ticks=200)
    assert log[_first(log, S.PREPARE_LC)].indicator_cmd is Side.LEFT


# ---------- 3. rear gap: UN R79 critical distance + sensing range ----------
def test_r79_s_critical_hand_numbers():
    cfg = BehaviorConfig()
    # dv = 1 m/s at 25 m/s: 1*0.4 + 1/(2*3) + 25*1 = 25.5667 m
    assert r79_s_critical(25.0, 26.0, cfg) == pytest.approx(0.4 + 1.0 / 6.0 + 25.0)
    # not closing: only the time gap at the ego speed (no negative or quadratic terms)
    assert r79_s_critical(25.0, 25.0, cfg) == pytest.approx(25.0)
    assert r79_s_critical(25.0, 10.0, cfg) == pytest.approx(25.0)


def test_rear_gap_boundary_is_the_r79_critical_distance():
    cfg = BehaviorConfig()
    s_crit = r79_s_critical(25.0, 26.0, cfg)
    assert s_crit == pytest.approx(25.5666666667, abs=1e-9)
    s_front = 100.0
    s_rear = s_front - EGO_L - s_crit - EGO_L          # rear-bumper gap == S_critical
    safe = lane_gap((_obj(1, s_rear, W, 26.0),), 1, s_front, EGO_L, 25.0, cfg)
    unsafe = lane_gap((_obj(1, s_rear + 0.02, W, 26.0),), 1, s_front, EGO_L, 25.0, cfg)
    assert safe.rear_gap == pytest.approx(s_crit) and safe.safe
    assert safe.s_critical == pytest.approx(s_crit)
    assert safe.d_rear < s_crit                        # RSS alone would have accepted
    assert unsafe.rear_gap == pytest.approx(s_crit - 0.02) and not unsafe.safe


def test_rss_still_rejects_a_rear_gap_that_beats_s_critical():
    cfg = BehaviorConfig()
    s_crit = r79_s_critical(25.0, 32.0, cfg)
    d_rss = rss_safe_distance(32.0, 25.0, cfg)
    assert s_crit < d_rss
    s_front = 200.0
    s_rear = s_front - EGO_L - s_crit - EGO_L
    g = lane_gap((_obj(1, s_rear, W, 32.0),), 1, s_front, EGO_L, 25.0, cfg)
    assert g.rear_gap == pytest.approx(s_crit) and g.rear_gap < g.d_rear
    assert not g.safe                                  # gap acceptance is RSS AND S_critical


def test_rear_sensing_range_54_vs_56_m():
    assert not rear_range_ok(BehaviorConfig(rear_sensing_range=54.0))
    assert rear_range_ok(BehaviorConfig(rear_sensing_range=56.0))
    narrow = BehaviorConfig(rear_sensing_range=54.0)
    log, mem = _drive(narrow, ticks=100)
    assert S.PREPARE_LC not in [o.state for o in log] and S.EVADE not in [o.state for o in log]
    assert "rear sensing range" in log[-1].reason and mem.lane == 0
    log, _ = _drive(BehaviorConfig(rear_sensing_range=56.0), ticks=100)
    assert S.PREPARE_LC in [o.state for o in log]
    # a driver request is still honoured: the driver has the mirrors, the system does not
    out, _ = behavior_step(_inp(0.0, 25.0, left=True), BehaviorMemory(), narrow)
    assert out.state is S.PREPARE_LC


# ---------- 4. jurisdiction rules ----------
def test_overtake_side_thailand_right_vs_eu_left():
    th_log, _ = _drive(BehaviorConfig(), ticks=200)
    eu_log, _ = _drive(BehaviorConfig(rules=rules_for("EU")), ticks=200)
    assert th_log[_first(th_log, S.PREPARE_LC)].direction == 1     # lane +1 = right
    assert eu_log[_first(eu_log, S.PREPARE_LC)].direction == -1    # lane -1 = left


def test_rules_config_values_and_unit_conversion():
    th, eu = rules_for("TH"), rules_for("EU")
    assert (th.overtake_side, eu.overtake_side) == (1, -1)
    assert th.solid_line_blocks_lc and eu.solid_line_blocks_lc
    assert legal_speed_ms(th) == pytest.approx(90.0 / 3.6)                  # PROPOSED default
    assert legal_speed_ms(RulesConfig(v_legal_max=MOTORWAY_KMH)) == pytest.approx(120.0 / 3.6)
    with pytest.raises(ValueError):
        rules_for("XX")
    with pytest.raises(ValueError):
        RulesConfig(overtake_side=0)


def test_solid_line_blocks_a_system_overtake():
    log, mem = _drive(BehaviorConfig(), solid_right=True, ticks=100)
    assert S.PREPARE_LC not in [o.state for o in log] and S.EVADE not in [o.state for o in log]
    assert "solid line" in log[-1].reason and mem.lane == 0
    free = _drive(BehaviorConfig(rules=RulesConfig(solid_line_blocks_lc=False)),
                  solid_right=True, ticks=100)[0]
    assert S.PREPARE_LC in [o.state for o in free]


def test_solid_line_blocks_a_driver_request_on_that_side_only():
    cfg = BehaviorConfig()
    out, _ = behavior_step(_solid_inp(0.0, 20.0, right=True, solid_right=True),
                           BehaviorMemory(), cfg)
    assert out.state is S.KEEP and "solid line" in out.reason
    out, _ = behavior_step(_solid_inp(0.0, 20.0, left=True, solid_right=True),
                           BehaviorMemory(), cfg)
    assert out.state is S.PREPARE_LC and out.direction == -1   # driver may use either side


def test_return_to_the_origin_lane_is_allowed():
    """Out in the TH overtake lane with the next lane blocked: the planner goes home (-1)."""
    cfg = BehaviorConfig()
    mem = BehaviorMemory(lane=1)
    for k in range(60):
        t = DT * k
        lead = _obj(1, 100.0 + 15.0 * t, W, 15.0)      # slow lead in the current lane
        block = _obj(2, 25.0 * t - 2.0, 2 * W, 25.0)   # alongside in lane +2 -> blocked
        out, mem = behavior_step(_inp(t, 25.0, (lead, block)), mem, cfg)
        if out.state is S.PREPARE_LC:
            break
    assert out.state is S.PREPARE_LC and out.direction == -1
    assert out.target_lane == mem.lane and mem.lane + out.direction == 0   # home to lane 0


def test_abort_completes_even_with_both_lines_solid():
    cfg = BehaviorConfig()
    log, mem = _drive(cfg, ticks=120)
    i_lc = _first(log, S.LANE_CHANGE)
    t = (i_lc + 1) * DT
    disengage = BehaviorInputs(t, DT, 25.0, V_SET, 25.0 * t, EGO_L, (), False,
                               False, False, 0.0, True, True)
    out, mem = behavior_step(disengage, mem, cfg)
    assert out.state is S.ABORT_LC
    for k in range(200):
        out, mem = behavior_step(_inp(t + DT * k, 25.0), mem, cfg)
        if out.state is S.KEEP:
            break
    assert mem.state is S.KEEP and mem.lane == 0
