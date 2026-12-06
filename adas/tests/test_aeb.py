"""M5 AEB (SAF-03): b_req minimality vs brute force, staging, latch/release, closed-loop scenarios."""
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from adas.core.types import VehicleParams
from adas.features.aeb import (AebConfig, AebLevel, AebMemory, aeb_step, required_deceleration,
                               time_to_collision)
from adas.sim.longitudinal_harness import LonObs, run_longitudinal

P = VehicleParams()
CFG = AebConfig()


def _min_gap(gap, v_e, v_l, a_l, t_sys, b):
    """Exact oracle: ego constant v for t_sys then constant decel b to stop; lead decel to stop.
    The gap is piecewise quadratic in t, so its minimum is at a breakpoint or a piece's vertex
    (evaluated exactly - no time grid, so tiny b cannot blow up the horizon)."""
    b_l = max(0.0, -a_l)
    t_es = t_sys + v_e / b                       # ego stop time
    t_ls = v_l / b_l if b_l > 0 else math.inf    # lead stop time

    def x_e(t):
        te = min(max(t - t_sys, 0.0), v_e / b)
        return v_e * min(t, t_sys) + v_e * te - 0.5 * b * te ** 2

    def x_l(t):
        if b_l == 0.0:
            return v_l * t
        tl = min(t, t_ls)
        return v_l * tl - 0.5 * b_l * tl ** 2

    def g(t):
        return gap - x_e(t) + x_l(t)

    def v_rel(t):  # d(gap)/dt
        ve = v_e if t < t_sys else max(0.0, v_e - b * (t - t_sys))
        vl = v_l if b_l == 0.0 else max(0.0, v_l - b_l * t)
        return vl - ve

    bps = sorted({0.0, t_sys, t_es} | ({t_ls} if math.isfinite(t_ls) else set()))
    cands = list(bps)
    for t0, t1 in zip(bps, bps[1:]):
        a0, a1 = v_rel(t0), v_rel(t1 - 1e-12 * max(1.0, t1))
        if a0 < 0.0 <= a1 and a1 != a0:          # gap derivative linear on the piece
            cands.append(t0 + (t1 - t0) * (-a0) / (a1 - a0))
    if v_rel(bps[-1] + 1e-9) < -1e-9:             # after the last breakpoint only the lead moves
        raise AssertionError("gap still closing after last breakpoint")
    return min(g(t) for t in cands)


@settings(max_examples=300, deadline=None)
@given(gap=st.floats(2.0, 80.0), v_e=st.floats(1.0, 30.0), v_l=st.floats(0.0, 30.0),
       a_l=st.one_of(st.just(0.0), st.floats(-8.0, -0.05)), t_sys=st.floats(0.0, 0.5))
def test_b_req_is_minimal_and_sufficient(gap, v_e, v_l, a_l, t_sys):
    d0 = 1.0
    b = required_deceleration(gap, v_e, v_l, a_l, t_sys, d0)
    if b == 0.0 or not math.isfinite(b) or b > 50.0:
        return  # not closing / already inside the margin: covered by dedicated tests
    assert _min_gap(gap, v_e, v_l, a_l, t_sys, b) >= d0 - 2e-3
    assert _min_gap(gap, v_e, v_l, a_l, t_sys, 0.95 * b) < d0


def test_b_req_tiny_closing_speed_with_braking_lead_does_not_divide_by_zero():
    """Hypothesis-found (M8): v_rel ~ 6e-8 made b_b - b_l round to exactly 0."""
    b = required_deceleration(18.0, 1.0, 1.0, -1.0, 5.960464477539063e-08, 1.0)
    assert math.isfinite(b) and b >= 0.0


def test_b_req_special_cases():
    assert required_deceleration(10.0, 10.0, 0.0, 0.0, 0.0, 0.0) == pytest.approx(100.0 / 20.0)
    assert required_deceleration(30.0, 10.0, 15.0, 0.0, 0.3, 1.0) == 0.0          # opening
    assert required_deceleration(2.0, 10.0, 0.0, 0.0, 0.3, 1.0) == math.inf       # inside margin
    assert required_deceleration(5.0, 0.0, 0.0, 0.0, 0.3, 1.0) == 0.0             # standing still
    assert time_to_collision(20.0, 10.0, 5.0) == pytest.approx(4.0)
    assert time_to_collision(20.0, 5.0, 10.0) == math.inf
    with pytest.raises(ValueError):
        required_deceleration(10.0, -1.0, 0.0, 0.0, 0.3, 1.0)
    with pytest.raises(ValueError):
        required_deceleration(float("nan"), 1.0, 0.0, 0.0, 0.3, 1.0)


def _aeb_policy(cruise_accel_fn):
    mem = {"m": AebMemory(), "log": []}

    def policy(obs: LonObs) -> float:
        gap = obs.gap
        out, mem["m"] = aeb_step(gap, obs.v_ego, obs.v_lead, obs.a_lead, 0.05, mem["m"], CFG)
        mem["log"].append(out)
        a_nom = cruise_accel_fn(obs)
        return a_nom if out.accel is None else min(a_nom, out.accel)

    return policy, mem


def _cruise(v_set):
    return lambda obs: 1.0 * (v_set - obs.v_ego) + 0.12 + 2.5e-4 * obs.v_ego ** 2


@pytest.mark.parametrize("v_kmh", [20.0, 30.0, 40.0, 50.0, 60.0])
def test_stationary_lead_no_collision_ccrs(v_kmh):
    v = v_kmh / 3.6
    policy, mem = _aeb_policy(_cruise(v))
    tr = run_longitudinal(policy, P, v0=v, t_end=20.0, lead_gap0=80.0, lead_v0=0.0)
    assert not tr.collided
    levels = [o.level for o in mem["log"]]
    first_fcw = next(i for i, o in enumerate(mem["log"]) if o.fcw)
    first_brake = next(i for i, lv in enumerate(levels) if lv in (AebLevel.PARTIAL, AebLevel.FULL))
    assert first_fcw <= first_brake                          # FCW at or before braking
    assert np.nanmin(tr.gap) > 0.0
    assert AebLevel.HOLD in levels                           # latched until stopped (v < v_stop)
    hold = levels.index(AebLevel.HOLD)
    assert all(lv in (AebLevel.PARTIAL, AebLevel.FULL) for lv in levels[first_brake:hold])
    assert all(lv is AebLevel.HOLD for lv in levels[hold:])  # no creep/re-trigger cycle
    braking = [lv for lv in levels[first_brake:hold]]
    assert braking == sorted(braking)                         # escalate only


def test_slower_lead_ccrm_no_collision():
    v, v_l = 50 / 3.6, 20 / 3.6
    policy, _ = _aeb_policy(_cruise(v))
    tr = run_longitudinal(policy, P, v0=v, t_end=20.0, lead_gap0=60.0, lead_v0=v_l)
    assert not tr.collided and np.nanmin(tr.gap) > 0.0


@pytest.mark.parametrize("gap0,a_lead", [(40.0, -2.0), (40.0, -6.0), (12.0, -2.0)])
def test_braking_lead_ccrb(gap0, a_lead):
    """Euro NCAP-like CCRb geometry (50 km/h both). 12 m / -6 m/s^2 is reported, not asserted."""
    v = 50 / 3.6
    policy, _ = _aeb_policy(_cruise(v))
    tr = run_longitudinal(policy, P, v0=v, t_end=20.0, lead_gap0=gap0, lead_v0=v,
                          lead_accel=lambda t, vl: a_lead if t > 1.0 else 0.0)
    assert not tr.collided, f"min gap {np.nanmin(tr.gap):.2f}"


def test_braking_lead_12m_6mps2_measured():
    v = 50 / 3.6
    policy, _ = _aeb_policy(_cruise(v))
    tr = run_longitudinal(policy, P, v0=v, t_end=20.0, lead_gap0=12.0, lead_v0=v,
                          lead_accel=lambda t, vl: -6.0 if t > 1.0 else 0.0)
    print(f"CCRb 12 m / -6: collided={tr.collided} min gap={np.nanmin(tr.gap):.2f} m "
          f"impact v={tr.v[-1] if tr.collided else 0.0:.2f} m/s")


def test_latch_escalates_only_and_releases_after_clear():
    mem = AebMemory()
    out, mem = aeb_step(10.0, 15.0, 0.0, 0.0, 0.05, mem, CFG)
    assert out.level is AebLevel.FULL and out.accel == CFG.a_full
    out, mem = aeb_step(60.0, 15.0, 14.0, 0.0, 0.05, mem, CFG)   # threat looks small now
    assert out.level is AebLevel.FULL                                 # no de-escalation while latched
    for _ in range(int(CFG.t_clear / 0.05) + 1):
        out, mem = aeb_step(None, 15.0, 0.0, 0.0, 0.05, mem, CFG)
    assert out.level is AebLevel.OFF and out.accel is None           # release edge exists


def test_hold_at_standstill_until_lead_leaves_or_override():
    n = int(CFG.t_clear / 0.05) + 1
    mem = AebMemory(level=AebLevel.FULL)
    out, mem = aeb_step(3.0, 0.05, 0.0, 0.0, 0.05, mem, CFG)
    assert out.level is AebLevel.HOLD and out.accel == CFG.a_hold
    for _ in range(5 * n):
        out, mem = aeb_step(3.0, 0.0, 0.0, 0.0, 0.05, mem, CFG)       # stopped behind stopped lead
    assert out.level is AebLevel.HOLD                                 # no release into a creep
    held = mem
    for _ in range(n):
        out, mem = aeb_step(3.5, 0.0, 1.0, 0.5, 0.05, mem, CFG)       # lead drives away
    assert out.level is AebLevel.OFF
    for _ in range(n):
        out, held = aeb_step(3.0, 0.0, 0.0, 0.0, 0.05, held, CFG, driver_override=True)
    assert out.level is AebLevel.OFF


def test_partial_brake_does_not_release_while_still_closing_on_stopped_target():
    mem = AebMemory(level=AebLevel.PARTIAL)
    for _ in range(60):                       # b_req ~1.3 < b_fcw but > b_clear, closing
        out, mem = aeb_step(80.0, 13.9, 0.0, 0.0, 0.05, mem, CFG)
    assert out.level is AebLevel.PARTIAL


def test_no_target_never_brakes():
    mem = AebMemory()
    for _ in range(100):
        out, mem = aeb_step(None, 20.0, 0.0, 0.0, 0.05, mem, CFG)
        assert out.accel is None and not out.fcw


# ---------------- FCW lead before braking (UN R152 5.2.1.1, as read) ----------------
def test_fcw_lead_delays_braking_by_0_8s():
    """A PARTIAL-class threat must warn first; braking starts only after t_fcw_lead."""
    mem, first_fcw, first_brake, out = AebMemory(), None, None, None
    for k in range(60):
        out, mem = aeb_step(40.0, 15.0, 0.0, 0.0, 0.05, mem, CFG)
        if out.fcw and first_fcw is None:
            first_fcw = k
        if out.level in (AebLevel.PARTIAL, AebLevel.FULL):
            first_brake = k
            break
    assert first_fcw == 0 and first_brake is not None
    assert first_brake * 0.05 >= CFG.t_fcw_lead - 1e-9
    assert out is not None and not out.fcw_lead_violated_unavoidable
    assert mem.t_fcw >= CFG.t_fcw_lead - 1e-9


def test_full_class_but_avoidable_threat_also_waits_for_fcw_lead():
    """b_req > b_full (a FULL request) is not enough: only b_req > |a_full| is unavoidable."""
    b_req = required_deceleration(25.0, 15.0, 0.0, 0.0, CFG.t_sys, CFG.d_margin)
    assert CFG.b_full < b_req < abs(CFG.a_full)
    out, _ = aeb_step(25.0, 15.0, 0.0, 0.0, 0.05, AebMemory(), CFG)
    assert out.level is AebLevel.FCW and out.accel is None
    assert not out.fcw_lead_violated_unavoidable


def test_late_unavoidable_threat_brakes_immediately_and_flags():
    b_req = required_deceleration(15.0, 15.0, 0.0, 0.0, CFG.t_sys, CFG.d_margin)
    assert b_req > abs(CFG.a_full)
    out, _ = aeb_step(15.0, 15.0, 0.0, 0.0, 0.05, AebMemory(), CFG)
    assert out.level is AebLevel.FULL and out.accel == CFG.a_full
    assert out.fcw_lead_violated_unavoidable


def test_fcw_lead_timer_resets_when_fcw_is_lost():
    mem = AebMemory()
    for _ in range(10):
        out, mem = aeb_step(40.0, 15.0, 0.0, 0.0, 0.05, mem, CFG)
    assert out.level is AebLevel.FCW and mem.t_fcw == pytest.approx(0.5)
    out, mem = aeb_step(None, 15.0, 0.0, 0.0, 0.05, mem, CFG)
    assert mem.t_fcw == 0.0                 # warning may latch for t_clear, the timer does not
    for k in range(16):                     # a fresh FCW run starts now
        out, mem = aeb_step(40.0, 15.0, 0.0, 0.0, 0.05, mem, CFG)
        assert out.level is AebLevel.FCW
    assert mem.t_fcw == pytest.approx(0.8)
    out, mem = aeb_step(40.0, 15.0, 0.0, 0.0, 0.05, mem, CFG)
    assert out.level is AebLevel.PARTIAL    # 0.8 s after the SECOND onset, not the first
