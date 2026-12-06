"""Precautionary speed cap near a narrow road user at the lane edge [SIM-SURROGATE, PROPOSED]."""
from __future__ import annotations

import math

import pytest

from adas.core.types import ObjectKind, ObjectTrack
from adas.features.vru_caution import (A_BRAKE, A_PLAN, A_RELEASE, V_FLOOR, CautionConfig,
                                       CautionMemory, caution_speed)

CFG = CautionConfig()
DT = 0.05


def _cyc(x: float, y: float = 3.25, tid: int = 1, width: float = 0.66) -> ObjectTrack:
    return ObjectTrack(tid, x, y, 0.0, width=width, length=1.84, kind=ObjectKind.VEHICLE)


def _ped(x: float, y: float, tid: int = 2) -> ObjectTrack:
    return ObjectTrack(tid, x, y, 0.0, width=0.4, length=0.45, kind=ObjectKind.PEDESTRIAN)


def _cap(objs, v: float = 10.0, mem: CautionMemory | None = None):
    return caution_speed(objs, v, mem or CautionMemory(), CFG, DT)


def test_no_object_means_no_cap() -> None:
    out, _ = _cap([])
    assert out.v_cap == math.inf and out.a_ff == 0.0


def test_cyclist_at_the_lane_edge_caps_the_speed_and_the_cap_falls_towards_it() -> None:
    far, _ = _cap([_cyc(60.0)])
    mid, _ = _cap([_cyc(25.0)])
    at, _ = _cap([_cyc(0.0)])
    assert far.v_cap > mid.v_cap > at.v_cap == pytest.approx(V_FLOOR)
    assert mid.a_ff == pytest.approx(-A_PLAN) and at.a_ff == 0.0


def test_parked_car_and_sign_never_cap() -> None:
    car = ObjectTrack(3, 20.0, 2.9, 0.0, width=1.85, length=4.7, kind=ObjectKind.VEHICLE)
    sign = ObjectTrack(4, 20.0, 2.9, 0.0, width=0.3, length=0.1, kind=ObjectKind.SIGN)
    out, _ = _cap([car, sign])
    assert out.v_cap == math.inf


def test_pedestrian_along_the_pavement_slows_but_never_stops() -> None:
    caps = [_cap([_ped(x, 2.9)])[0].v_cap for x in (60.0, 40.0, 10.0, 0.0, -2.0)]
    assert V_FLOOR <= min(caps) < 6.0 and V_FLOOR >= 3.0     # slows, never below the floor


def test_cap_is_higher_the_farther_the_road_user_stands_from_the_path() -> None:
    near, _ = _cap([_ped(0.0, 2.6)])
    far, _ = _cap([_ped(0.0, 4.5)])
    assert far.v_cap > near.v_cap


def test_cap_at_the_edge_is_below_the_brake_only_avoidable_speed() -> None:
    # Measured (stored runs): braking alone avoids the sudden cyclist from <= 5.5 m/s, 0.5 m left.
    at, _ = _cap([_cyc(0.0)])
    assert at.v_cap <= 5.5 and A_BRAKE <= 6.5


def test_hysteresis_keeps_a_road_user_whose_measured_width_jitters() -> None:
    _, mem = _cap([_cyc(30.0, width=0.9)])
    assert _cap([_cyc(30.0, width=1.05)], mem=mem)[0].v_cap < math.inf
    assert _cap([_cyc(30.0, width=1.05)])[0].v_cap == math.inf     # not yet engaged


def test_noise_on_the_lateral_offset_does_not_toggle_the_cap() -> None:
    mem, states = CautionMemory(), []
    for k in range(40):
        y = CFG.y_watch + (0.15 if k % 2 else -0.15)       # straddles the watch limit
        out, mem = caution_speed([_cyc(30.0, y)], 10.0, mem, CFG, DT)
        states.append(out.v_cap < math.inf)
    assert sum(a != b for a, b in zip(states, states[1:])) <= 1


def test_release_after_passing_is_rate_limited_and_ends() -> None:
    out, mem = _cap([_cyc(0.0)])
    assert out.v_cap == pytest.approx(V_FLOOR)
    passed = [_cyc(-(1.84 + CFG.ego_length) - 1.0)]
    prev, ticks = out.v_cap, 0
    while True:
        out, mem = caution_speed(passed, 5.0, mem, CFG, DT)
        if out.v_cap == math.inf:
            break
        assert out.v_cap - prev <= A_RELEASE * DT + 1e-9
        prev, ticks = out.v_cap, ticks + 1
        assert ticks < 2000
    assert ticks > 10


def test_non_finite_input_is_rejected() -> None:
    with pytest.raises(ValueError):
        _cap([_cyc(float("nan"))])
