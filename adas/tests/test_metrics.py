"""Mutation tests for the run-log property/criteria oracle (adas/sim/metrics.py) [SIM-SURROGATE].

Each property P1..P8 / L1..L3 gets a minimal synthetic RunLog that must FAIL it, one that must
PASS it, and (where the antecedent can be absent) one that must report not_applicable. A check
that cannot fail is not a check, so the failing case is the important half of every pair.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from adas.arbitration.arbiter import ArbiterConfig
from adas.road import tracks
from adas.sim.metrics import Check, check_properties, compute_metrics, evaluate_run
from adas.sim.runner import RunConfig, RunLog
from adas.sim.scenario import Criteria, Faults, Scenario

DT = 0.05
SC = Scenario("synthetic", lambda: tracks.straight(100.0), 0.0, 0.0, 1.0)


def make_log(states: list[str], **cols) -> RunLog:
    """A minimal log whose default row satisfies every check (only `state` drives the log)."""
    n = len(states)
    data: dict[str, np.ndarray] = {
        "writes": np.ones(n, int),
        "aeb": np.full(n, "OFF"),
        "aeb_a": np.full(n, math.nan),
        "v": np.full(n, 10.0),
        "v_target": np.full(n, 10.0),
        "a_cmd": np.full(n, -1.0),
        "delta_cmd": np.zeros(n),
        "t": np.arange(n) * DT,
        "reasons": np.full(n, ""),
        "e_y": np.zeros(n),
        "a": np.zeros(n),
        "a_y": np.zeros(n),
        "gap": np.full(n, math.nan),
        "ldw": np.full(n, "OFF"),
    }
    data.update({k: np.asarray(v) for k, v in cols.items()})   # caller overrides win
    log = RunLog("synthetic", 0, DT)
    for i, s in enumerate(states):
        log.add(state=s, **{k: arr[i] for k, arr in data.items()})
    return log


def check(log: RunLog, name: str, sc: Scenario = SC) -> Check:
    return next(c for c in check_properties(log, sc) if c.name.startswith(name))


# --------------------------------------------------------------------------- P1
def test_p1_accepts_every_supstate_value():
    c = check(make_log(["STANDBY", "ENGAGED", "MRM", "SAFE_STOP", "FAULT", "SHUTDOWN"]), "P1")
    assert c.ok and not c.not_applicable


def test_p1_rejects_an_unknown_state_value():
    assert not check(make_log(["STANDBY", "BOGUS"]), "P1").ok


# --------------------------------------------------------------------------- P2
def test_p2_rejects_a_tick_without_a_writer():
    assert not check(make_log(["ENGAGED", "ENGAGED"], writes=[1, 0]), "P2").ok


def test_p2_allows_zero_writers_in_shutdown():
    assert check(make_log(["SHUTDOWN"], writes=[0]), "P2").ok


# --------------------------------------------------------------------------- P3
def test_p3_rejects_aeb_override():
    log = make_log(["ENGAGED"], aeb=["FULL"], aeb_a=[-6.0], a_cmd=[-1.0])
    assert not check(log, "P3").ok


def test_p3_accepts_braking_at_the_aeb_bound():
    log = make_log(["ENGAGED"], aeb=["FULL"], aeb_a=[-6.0], a_cmd=[-6.5])
    c = check(log, "P3")
    assert c.ok and not c.not_applicable


def test_p3_rejects_nan_command_outside_shutdown():
    assert not check(make_log(["ENGAGED"], a_cmd=[math.nan]), "P3").ok


def test_p3_allows_nan_command_in_shutdown():
    c = check(make_log(["SHUTDOWN"], a_cmd=[math.nan]), "P3")
    assert c.ok                                 # no AEB antecedent, but not a violation


def test_p3_is_not_applicable_without_aeb_braking():
    c = check(make_log(["ENGAGED"]), "P3")
    assert c.ok and c.not_applicable


# --------------------------------------------------------------------------- P4
@pytest.mark.parametrize("succ", ["MRM", "SAFE_STOP", "FAULT", "STANDBY", "SHUTDOWN"])
def test_p4_accepts_legal_mrm_successors(succ: str):
    assert check(make_log(["ENGAGED", "MRM", succ]), "P4").ok


@pytest.mark.parametrize("succ", ["ENGAGED", "DEGRADED"])
def test_p4_rejects_illegal_mrm_successors(succ: str):
    assert not check(make_log(["ENGAGED", "MRM", succ]), "P4").ok


# --------------------------------------------------------------------------- P5
def test_p5_rejects_a_steering_magnitude_violation():
    assert not check(make_log(["ENGAGED"], delta_cmd=[0.5]), "P5").ok


def test_p5_accepts_commands_inside_the_envelope():
    assert check(make_log(["ENGAGED"], delta_cmd=[0.0]), "P5").ok


# --------------------------------------------------------------------------- P6
def test_p6_rejects_an_unreacted_fault():
    log = make_log(["ENGAGED"] * 10, reasons=["M1 lane"] + [""] * 9)
    assert not check(log, "P6").ok


def test_p6_accepts_a_reaction_within_two_tenths():
    states = ["ENGAGED"] + ["DEGRADED"] * 5
    log = make_log(states, reasons=["M1 lane"] + [""] * 5)
    c = check(log, "P6")
    assert c.ok and not c.inconclusive


def test_p6_is_not_applicable_without_a_monitored_engaged_tick():
    c = check(make_log(["ENGAGED"] * 5), "P6")
    assert c.ok and c.not_applicable


def test_p6_is_vacuous_on_a_post_transition_log_without_state_pre():
    """The logged state is post-transition: the reason tick is never logged as ENGAGED."""
    log = make_log(["DEGRADED"] + ["ENGAGED"] * 5, reasons=["M1 lane"] + [""] * 5)
    assert check(log, "P6").not_applicable


def test_p6_uses_state_pre_so_an_immediate_reaction_is_applicable():
    log = make_log(["DEGRADED"] + ["ENGAGED"] * 5, reasons=["M1 lane"] + [""] * 5,
                   state_pre=["ENGAGED"] * 6)
    c = check(log, "P6")
    assert c.ok and not c.not_applicable


def test_p6_with_state_pre_catches_a_late_reaction():
    n_react = int(round(0.2 / DT))                     # 4 ticks at dt = 0.05 s
    late = n_react + 1                                 # reaction one tick after the deadline
    states = ["ENGAGED"] * late + ["DEGRADED"] * 2
    log = make_log(states, reasons=["M1 lane"] + [""] * (len(states) - 1),
                   state_pre=["ENGAGED"] * len(states))
    assert not check(log, "P6").ok


# --------------------------------------------------------------------------- P7
def test_p7_rejects_an_engage_edge_next_to_a_reason():
    log = make_log(["STANDBY"] * 3 + ["ENGAGED"] * 2,
                   reasons=["", "", "M1 lane", "M1 lane", ""])
    assert not check(log, "P7").ok


def test_p7_accepts_a_healthy_engage_edge():
    assert check(make_log(["STANDBY"] * 3 + ["ENGAGED"] * 2), "P7").ok


def test_p7_is_not_applicable_without_an_engage_edge():
    c = check(make_log(["ENGAGED"] * 3), "P7")
    assert c.ok and c.not_applicable


# --------------------------------------------------------------------------- P8
def _exception_sc() -> Scenario:
    return Scenario("synthetic-exc", lambda: tracks.straight(100.0), 0.0, 0.0, 1.0,
                    faults=Faults(exception=((0.1, 0.15),)))


def test_p8_rejects_a_silent_exception():
    assert not check(make_log(["ENGAGED"] * 6), "P8", _exception_sc()).ok


def test_p8_accepts_a_reported_exception():
    log = make_log(["ENGAGED"] * 6, reasons=[""] * 2 + ["M6 perception"] + [""] * 3)
    c = check(log, "P8", _exception_sc())
    assert c.ok and not c.not_applicable


def test_p8_is_not_applicable_without_an_exception():
    c = check(make_log(["ENGAGED"] * 4), "P8")
    assert c.ok and c.not_applicable


# --------------------------------------------------------------------------- L1
def test_l1_limit_is_round_without_slack():
    """T9 fires at t_in_state >= t_deg_max: exactly round(t_deg_max/dt) ticks are legal."""
    lim = int(round(10.0 / DT))                                  # default t_deg_max = 10 s
    assert check(make_log(["STANDBY"] + ["DEGRADED"] * lim + ["STANDBY"]), "L1").ok
    assert not check(make_log(["STANDBY"] + ["DEGRADED"] * (lim + 1) + ["STANDBY"]), "L1").ok


def test_l1_is_not_applicable_without_a_degraded_run():
    c = check(make_log(["STANDBY", "ENGAGED"]), "L1")
    assert c.ok and c.not_applicable


# --------------------------------------------------------------------------- L2
@pytest.mark.parametrize("succ", ["SAFE_STOP", "FAULT", "STANDBY", "SHUTDOWN"])
def test_l2_accepts_a_legal_mrm_exit(succ: str):
    c = check(make_log(["ENGAGED", "MRM", succ]), "L2")
    assert c.ok and not c.not_applicable


@pytest.mark.parametrize("succ", ["ENGAGED", "DEGRADED"])
def test_l2_rejects_an_illegal_mrm_exit(succ: str):
    assert not check(make_log(["ENGAGED", "MRM", succ]), "L2").ok


def test_l2_uses_the_per_tick_collided_column():
    states = ["ENGAGED", "MRM", "ENGAGED"]
    log = make_log(states, collided=[False, True, False])
    assert check(log, "L2").ok
    assert not check(make_log(states, collided=[False, False, False]), "L2").ok


def test_l2_falls_back_to_the_run_flag_when_the_column_is_absent():
    log = make_log(["ENGAGED", "MRM", "ENGAGED"])
    log.collided = True
    assert check(log, "L2").ok


def test_l2_rejects_an_overlong_mrm_run():
    deadline = int(math.ceil((10.0 / 3.0 + 3.0) / DT))           # 127 ticks at v = 10 m/s
    assert check(make_log(["ENGAGED"] + ["MRM"] * deadline + ["STANDBY"]), "L2").ok
    assert not check(make_log(["ENGAGED"] + ["MRM"] * (deadline + 1) + ["STANDBY"]), "L2").ok


def test_l2_rejects_a_zero_mrm_deceleration():
    with pytest.raises(ValueError):
        check_properties(make_log(["ENGAGED"]), SC, a_mrm=0.0)


def test_l2_is_not_applicable_without_an_mrm_run():
    c = check(make_log(["ENGAGED", "STANDBY"]), "L2")
    assert c.ok and c.not_applicable


# --------------------------------------------------------------------------- L3
def test_l3_limit_is_round_without_slack():
    lim = int(round(5.0 / DT))                                   # default t_init = 5 s
    assert check(make_log(["INIT"] * lim + ["STANDBY"]), "L3").ok
    assert not check(make_log(["INIT"] * (lim + 1) + ["STANDBY"]), "L3").ok


def test_l3_is_not_applicable_without_an_init_tick():
    c = check(make_log(["STANDBY", "ENGAGED"]), "L3")
    assert c.ok and c.not_applicable


# --------------------------------------------------------------------------- metrics / run
def test_compute_metrics_rejects_an_empty_log():
    with pytest.raises(ValueError, match="empty run log"):
        compute_metrics(RunLog("synthetic", 0, DT))


def _criteria_log() -> RunLog:
    return make_log(["STANDBY"], e_y=[0.1], a=[0.0], gap=[math.nan], a_y=[0.0],
                    ldw=["OFF"], v_target=[10.0])


def test_evaluate_run_appends_the_scenario_criteria():
    sc = Scenario("synthetic-crit", lambda: tracks.straight(100.0), 0.0, 0.0, 1.0,
                  criteria=Criteria(e_y_max=0.0, final_states=("STANDBY",)))
    checks = {c.name: c for c in evaluate_run(_criteria_log(), sc, RunConfig())}
    assert "P1 valid state" in checks and checks["P1 valid state"].ok
    assert checks["final state"].ok
    assert not checks["e_y max"].ok                                # 0.1 > 0.0


def test_evaluate_run_uses_the_configured_mrm_deceleration():
    states = ["ENGAGED"] + ["MRM"] * 100 + ["STANDBY"]              # 100 ticks, legal exit
    log = make_log(states)
    ok = {c.name: c for c in evaluate_run(log, SC, RunConfig())}
    assert ok["L2 MRM terminates"].ok                                # deadline 127 >= 100
    slow = {c.name: c for c in evaluate_run(
        log, SC, RunConfig(arbiter=ArbiterConfig(a_mrm=-10.0)))}
    assert not slow["L2 MRM terminates"].ok                          # deadline 80 < 100
