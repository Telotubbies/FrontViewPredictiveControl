"""M7 statechart: table validity + exhaustive state x relevant-guard check against an
independently written oracle (nested if/else transcribed from STATE_CONTROL_DESIGN.md §3.2)."""
from __future__ import annotations

import itertools

import pytest

from adas.supervisor.statechart import (GUARD_NAMES, TABLE, Guards, SupState, Transition,
                                        outgoing, step, successors, validate_table)

S = SupState


def _oracle(s: SupState, g: Guards) -> SupState:
    if s is S.SHUTDOWN:
        return s
    if g.end_or_quit:
        return S.SHUTDOWN
    if s is S.FAULT:
        return S.SHUTDOWN if g.reset_and_restart else s
    if g.f_fatal:
        return S.FAULT
    if s is S.INIT:
        if g.init_failed:
            return S.FAULT
        return S.STANDBY if g.init_ready else s
    if s is S.STANDBY:
        ok = g.engage_request and g.h_ok and g.c_ge_engage and g.v_le_engage and not g.aeb_asserting
        return S.ENGAGED if ok else s
    if s is S.ENGAGED:
        if g.collision or g.hmi_rmf:
            return S.MRM
        if g.lane_age_gt_max or g.recovery_failed or g.frame_stall or g.loc_lost:
            return S.MRM
        if g.f_rec or g.c_lt_lo or g.n_fail_ge1 or g.lane_age_gt:
            return S.DEGRADED
        return S.STANDBY if g.driver_disengage else s
    if s is S.DEGRADED:
        if g.collision:
            return S.MRM
        if (g.t_deg_exceeded or g.lane_age_gt_max or g.n_fail_ge_max or g.frame_stall
                or g.loc_lost or g.hmi_rmf):
            return S.MRM
        if g.driver_disengage:
            return S.STANDBY
        return S.ENGAGED if g.recovered_held else s
    if s is S.MRM:
        if g.driver_takeover:
            return S.STANDBY
        return S.SAFE_STOP if g.stopped_held else s
    if s is S.SAFE_STOP:
        return S.STANDBY if (g.reset_to_standby and g.h_ok) else s
    raise AssertionError(s)


def _relevant(s: SupState) -> list[str]:
    names = {lit.lstrip("!") for t in outgoing(s) for c in t.guard for lit in c}
    return sorted(names)


def _all_guards(s: SupState):
    names = _relevant(s)
    for bits in itertools.product((False, True), repeat=len(names)):
        yield Guards(**dict(zip(names, bits)))


def test_table_is_valid():
    assert validate_table() == []


def test_validator_catches_priority_tie_and_unknown_literal():
    bad = TABLE + (Transition("TX", frozenset({S.MRM}), S.STANDBY, 2, (("nope",),)),)
    probs = validate_table(bad)
    assert any("priority tie in MRM" in p for p in probs)
    assert any("unknown guard literal" in p for p in probs)


@pytest.mark.parametrize("state", list(SupState))
def test_exhaustive_against_oracle(state):
    n = 0
    for g in _all_guards(state):
        nxt, _ = step(state, g)
        assert nxt is _oracle(state, g), (state, g)
        n += 1
    assert n == 2 ** len(_relevant(state))


@pytest.mark.parametrize("state", list(SupState))
def test_irrelevant_guards_do_not_matter(state):
    """Setting every guard NOT read by this state's transitions changes nothing."""
    others = {n: True for n in GUARD_NAMES if n not in _relevant(state)}
    for g in _all_guards(state):
        g2 = Guards(**{**{n: getattr(g, n) for n in GUARD_NAMES}, **others})
        assert step(state, g)[0] is step(state, g2)[0]


def test_mrm_latch_no_path_to_engaged():
    assert S.ENGAGED not in successors(S.MRM)
    assert S.ENGAGED not in successors(S.SAFE_STOP)
    # even with every guard true
    every = Guards(**{n: True for n in GUARD_NAMES if n != "end_or_quit"})
    assert step(S.MRM, every)[0] is not S.ENGAGED


def test_fault_exits_only_via_reset_or_shutdown():
    assert successors(S.FAULT) == {S.FAULT, S.SHUTDOWN}
    every = Guards(**{n: True for n in GUARD_NAMES if n not in ("end_or_quit", "reset_and_restart")})
    assert step(S.FAULT, every)[0] is S.FAULT


def test_shutdown_terminal():
    every = Guards(**{n: True for n in GUARD_NAMES})
    assert step(S.SHUTDOWN, every) == (S.SHUTDOWN, None)


def test_collision_in_standby_is_noop():
    assert step(S.STANDBY, Guards(collision=True))[0] is S.STANDBY


def test_engage_blocked_by_aeb():
    g = dict(engage_request=True, h_ok=True, c_ge_engage=True, v_le_engage=True)
    assert step(S.STANDBY, Guards(**g))[0] is S.ENGAGED
    assert step(S.STANDBY, Guards(**g, aeb_asserting=True))[0] is S.STANDBY


def test_degraded_cannot_skip_to_safe_stop():
    for s in (S.ENGAGED, S.DEGRADED, S.STANDBY):
        assert S.SAFE_STOP not in successors(s)


def test_every_state_reaches_shutdown():
    """Liveness skeleton: SHUTDOWN reachable from every state in the transition graph."""
    for s0 in SupState:
        seen, frontier = {s0}, [s0]
        while frontier:
            for n in successors(frontier.pop()):
                if n not in seen:
                    seen.add(n)
                    frontier.append(n)
        assert S.SHUTDOWN in seen
