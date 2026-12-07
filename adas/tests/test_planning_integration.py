"""Closed-loop integration tests for the tactical behaviour planner (TASK Q) [SIM-SURROGATE].

What is covered here, all through adas.sim.runner.run_scenario on the behaviour-enabled
catalogue scenarios (adas/sim/scenario.py: planning_catalogue):
  * the default StackConfig (behaviour_enabled False) changes nothing: no behaviour state,
    no lateral reference, no indicator;
  * a completed overtake: no true-footprint overlap with any actor, the reference reaches the
    target lane within T_LC_MAX, and the indicator is lit for >= 3.0 s and >= 30 m of travel
    before the lateral motion starts, then off within 0.5 s of completion;
  * an aborted overtake: no overlap, the reference and the ego return to the origin lane
    (the planner may then legally retry and complete the overtake);
  * EVADE with a free adjacent lane: no overlap; EVADE with both lanes blocked: no manoeuvre
    and the AEB brakes;
  * a LANE_CHANGE / EVADE tick never occurs outside the ENGAGED supervisor state;
  * after the manoeuvre the ego stays inside the lane-keeping bound around the reference;
  * the est-mode log carries v_y_rear and replays offline with the rear-slip term;
  * unit-level pieces of the integration: the MPC curvature feed-forward, the LDW indicator
    suppression, the planner's standstill guard, and the manoeuvre checks themselves (each
    one is shown failing on a mutated log).

Every threshold used here is a PROPOSED surrogate value from metrics.py / scenario.py, not a
validated calibration.

Run:
  C:/Users/Gigabyte/.venvs/fvpc_adas/Scripts/python.exe -m pytest -c adas/pytest.ini \
      --rootdir . adas/tests/test_planning_integration.py -q -p no:cacheprovider
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pytest

from adas.control.common import make_lateral_input
from adas.control.lateral_mpc import MpcConfig, MpcMemory, mpc_step
from adas.core.types import LaneEstimate, VehicleParams
from adas.features.ldw import LdwConfig, LdwMemory, LdwState, Side, ldw_step
from adas.localization.frenet_ekf import Landmark
from adas.localization.replay import replay, score, stream_from_log
from adas.planning.behavior import (BehaviorConfig, BehaviorInputs, BehaviorMemory,
                                    BehaviorState, LaneObject, behavior_step)
from adas.road import tracks
from adas.sim.lateral_harness import initial_state_on_path
from adas.sim.metrics import A_Y_EVADE_MAX, T_LC_MAX, check_manoeuvres, overlap_ticks
from adas.sim.runner import RunConfig, RunLog, run_scenario
from adas.sim.scenario import DriverEvent, Scenario, catalogue, loc_catalogue, planning_catalogue

SEEDS = (0, 1, 2)
OVERTAKE = ("LC-overtake-straight-90", "LC-overtake-curve-60")
ABORT = "LC-abort-straight-90"
INDICATOR = "LC-indicator-left-straight-90"
EVADE_FREE = "EVADE-obstacle-80"
EVADE_BLOCKED = "EVADE-blocked-80"
MANOEUVRING = (OVERTAKE[0], OVERTAKE[1], ABORT, INDICATOR, EVADE_FREE)
AEB_BRAKING = ("PARTIAL", "FULL", "HOLD")
T_INDICATOR_MIN = 3.0       # [s] UN R171 target used by the planner (PROPOSED)
D_SIGNAL_MIN = 30.0         # [m] Thai Land Traffic Act target (PROPOSED)
E_Y_LANE_KEEP = 0.5         # [m] catalogue lane-keeping bound (scenario.Criteria.e_y_max)
MOTION_EPS = 0.05           # [m] |e_y_ref| above this = the lateral motion has started
BEH = RunConfig(behavior_enabled=True)
P = VehicleParams()


@dataclass(frozen=True, slots=True)
class MotionProfile:
    """Reference-motion timing of one completed lane change, read from the run log."""
    side: str
    i_indicator: int        # first tick the planner's lamp is on
    i_motion: int           # first tick |e_y_ref| > MOTION_EPS
    i_motion_end: int       # tick the reference first reaches its final offset
    i_complete: int         # first tick after the LANE_CHANGE run
    duration: float         # [s] lateral motion window
    lead_time: float        # [s] lamp on -> lateral motion
    lead_distance: float    # [m] station travelled in that window
    off_delay: float        # [s] completion -> lamp off


def _scenario(name: str) -> Scenario:
    for sc in planning_catalogue():
        if sc.name == name:
            return sc
    raise AssertionError(f"{name} is not in planning_catalogue()")


@lru_cache(maxsize=None)
def _log(name: str, seed: int) -> RunLog:
    """Cached behaviour-enabled run: the deterministic runner makes this safe across tests."""
    return run_scenario(_scenario(name), seed, BEH)


def _col(log: RunLog, name: str) -> np.ndarray:
    return np.asarray(log.rows[name], dtype=float)


def _str_col(log: RunLog, name: str) -> np.ndarray:
    return np.asarray(log.rows[name]).astype(str)


def _motion_profile(log: RunLog) -> MotionProfile:
    """Timing of a completed lane change: motion window, indicator lead and switch-off."""
    t, s = _col(log, "t"), _col(log, "s")
    ref, lamp, beh = _col(log, "e_y_ref"), _str_col(log, "indicator_cmd"), _str_col(log, "beh")
    i_ind = int(np.flatnonzero(lamp != "NONE")[0])
    i_move = int(np.flatnonzero(np.abs(ref) > MOTION_EPS)[0])
    target = float(ref[-1])
    reached = np.flatnonzero(np.abs(ref[i_move:] - target) <= 1e-9)
    i_end = i_move + int(reached[0])
    i_done = int(np.flatnonzero(beh == "LANE_CHANGE")[-1]) + 1
    off = np.flatnonzero(lamp[i_done:] == "NONE")
    i_off = i_done + int(off[0]) if off.size else len(t) - 1
    return MotionProfile(
        side=str(lamp[i_ind]), i_indicator=i_ind, i_motion=i_move, i_motion_end=i_end,
        i_complete=i_done, duration=float(t[i_end] - t[i_move]),
        lead_time=float(t[i_move] - t[i_ind]), lead_distance=float(s[i_move] - s[i_ind]),
        off_delay=float(t[i_off] - t[i_done]))


def _lane_change_ticks(log: RunLog) -> np.ndarray:
    return np.flatnonzero(np.isin(_str_col(log, "beh"), ("LANE_CHANGE", "EVADE")))


# ------------------------------------------------------------------ the opt-in flag
def test_default_config_keeps_the_stack_behaviour_free() -> None:
    """behavior_enabled False (the default) must log no behaviour, reference or indicator."""
    log = run_scenario(_scenario(OVERTAKE[0]), 0)
    assert set(_str_col(log, "beh")) == {""}
    assert float(np.max(np.abs(_col(log, "e_y_ref")))) == 0.0
    assert set(_str_col(log, "indicator_cmd")) == {"NONE"}
    assert set(_col(log, "beh_lane")) == {0.0} and set(_col(log, "beh_dir")) == {0.0}
    assert "LANE_CHANGE" not in set(_str_col(log, "beh"))


# ------------------------------------------------------------------ overtake
@pytest.mark.parametrize(("name", "seed"),
                         [(n, s) for n in OVERTAKE for s in SEEDS],
                         ids=[f"{n}-s{s}" for n in OVERTAKE for s in SEEDS])
def test_overtake_completes_without_actor_overlap(name: str, seed: int) -> None:
    """A completed overtake reaches the target lane with no true-footprint overlap."""
    log = _log(name, seed)
    beh, lane = _str_col(log, "beh"), _col(log, "beh_lane")
    assert "LANE_CHANGE" in set(beh)
    assert beh[-1] == "KEEP" and lane[-1] == 1.0          # finished on the target lane
    assert _col(log, "e_y_ref")[-1] == pytest.approx(3.5)
    assert overlap_ticks(log) == []
    assert not log.collided
    run = np.flatnonzero(beh == "LANE_CHANGE")
    assert (run[-1] + 1 - run[0]) * log.dt <= T_LC_MAX
    assert _motion_profile(log).duration <= T_LC_MAX


@pytest.mark.parametrize(("name", "seed"),
                         [(n, s) for n in OVERTAKE for s in SEEDS],
                         ids=[f"{n}-s{s}" for n in OVERTAKE for s in SEEDS])
def test_indicator_leads_the_lateral_motion(name: str, seed: int) -> None:
    """UN R171 / Thai Act targets: lamp >= 3.0 s AND >= 30 m before |e_y_ref| > 0.05 m."""
    log = _log(name, seed)
    m, lamp = _motion_profile(log), _str_col(log, "indicator_cmd")
    assert m.side == ("RIGHT" if _col(log, "e_y_ref")[-1] > 0 else "LEFT")
    assert all(lamp[i] == m.side for i in range(m.i_indicator, m.i_motion))
    assert m.lead_time >= T_INDICATOR_MIN - 1e-6, f"{m.lead_time:.2f} s"
    assert m.lead_distance >= D_SIGNAL_MIN, f"{m.lead_distance:.1f} m"


@pytest.mark.parametrize(("name", "seed"),
                         [(n, s) for n in OVERTAKE for s in SEEDS],
                         ids=[f"{n}-s{s}" for n in OVERTAKE for s in SEEDS])
def test_indicator_switches_off_after_completion(name: str, seed: int) -> None:
    """The lamp is off within the 0.5 s allowance of the completion tick."""
    log = _log(name, seed)
    m = _motion_profile(log)
    assert -1e-9 <= m.off_delay <= 0.5 + 1e-9, f"{m.off_delay:.2f} s"
    assert _str_col(log, "indicator_cmd")[m.i_complete] == "NONE"


# ------------------------------------------------------------------ abort
@pytest.mark.parametrize("seed", SEEDS, ids=[f"s{s}" for s in SEEDS])
def test_aborted_overtake_returns_to_the_origin_lane(seed: int) -> None:
    """An aborted change never overlaps and returns to the origin lane.

    ABORT_LC must exit with the reference and the ego back on the origin lane (the C1-continuous
    re-plan first carries the reference ~1 m further into the target lane, then returns). The
    horizon is extended to 20 s so the assertion does not ride on the catalogue's last tick (the
    return lands at ~12.2 s of a 13 s run); the ego must then stay inside the lane-keeping bound.
    """
    log = run_scenario(dataclasses.replace(_scenario(ABORT), t_end=20.0), seed, BEH)
    beh, lane = _str_col(log, "beh"), _col(log, "beh_lane")
    abort = np.flatnonzero(beh == "ABORT_LC")
    assert abort.size > 0                                  # the trigger was exercised
    i_end = int(abort[-1]) + 1                             # first tick back in KEEP
    assert beh[i_end] == "KEEP" and lane[i_end] == 0.0
    t, ref, ey = _col(log, "t"), _col(log, "e_y_ref"), _col(log, "e_y")
    assert abs(ref[i_end]) <= MOTION_EPS                   # reference back on the origin lane
    assert abs(ey[i_end]) <= E_Y_LANE_KEEP                  # physically back in the origin lane
    tail = ey[i_end:min(len(t), i_end + 20)]               # and it stays there for 1 s
    assert float(np.max(np.abs(tail))) <= E_Y_LANE_KEEP
    home = np.flatnonzero((np.arange(len(t)) > i_end) & (np.abs(ref) <= MOTION_EPS))
    assert home.size > 0, "the abort reference never returns to the origin lane"
    assert abs(ey[int(home[0])]) <= E_Y_LANE_KEEP
    assert overlap_ticks(log) == []
    assert not log.collided


# ------------------------------------------------------------------ driver request
def test_driver_indicator_request_starts_a_left_lane_change() -> None:
    log = _log(INDICATOR, 0)
    beh = _str_col(log, "beh")
    assert "PREPARE_LC" in set(beh) and "LANE_CHANGE" in set(beh)
    i0 = int(np.flatnonzero(beh == "PREPARE_LC")[0])
    assert _col(log, "beh_dir")[i0] == -1 and _str_col(log, "indicator_cmd")[i0] == "LEFT"
    assert _col(log, "beh_lane")[-1] == -1.0


# ------------------------------------------------------------------ evade
@pytest.mark.parametrize("seed", SEEDS, ids=[f"s{s}" for s in SEEDS])
def test_evade_with_a_free_lane_has_no_overlap(seed: int) -> None:
    """EVADE-obstacle: the planner evades and the true footprint never overlaps the actor."""
    log = _log(EVADE_FREE, seed)
    assert "EVADE" in set(_str_col(log, "beh"))
    assert overlap_ticks(log) == []
    assert not log.collided
    assert float(np.max(np.abs(_col(log, "e_y_ref")))) == pytest.approx(3.5)
    assert float(np.max(np.abs(_col(log, "a_y")))) <= A_Y_EVADE_MAX + 0.05


@pytest.mark.parametrize("seed", SEEDS, ids=[f"s{s}" for s in SEEDS])
def test_evade_blocked_stays_in_lane_and_aeb_brakes(seed: int) -> None:
    """With both adjacent lanes blocked the planner refuses to evade and AEB stops the ego."""
    log = _log(EVADE_BLOCKED, seed)
    assert set(_str_col(log, "beh")) == {"KEEP"}
    assert float(np.max(np.abs(_col(log, "e_y_ref")))) == 0.0
    assert float(np.max(np.abs(_col(log, "e_y")))) <= E_Y_LANE_KEEP
    assert set(_str_col(log, "aeb")) & set(AEB_BRAKING)
    assert float(np.nanmin(_col(log, "aeb_a"))) <= -4.0
    assert overlap_ticks(log) == []
    assert not log.collided


@pytest.mark.parametrize(("name", "seed"),
                         [(n, s) for n in MANOEUVRING for s in SEEDS],
                         ids=[f"{n}-s{s}" for n in MANOEUVRING for s in SEEDS])
def test_manoeuvre_only_while_engaged(name: str, seed: int) -> None:
    """No LANE_CHANGE / EVADE tick outside ENGAGED at the start of the tick (state_pre)."""
    log = _log(name, seed)
    idx = _lane_change_ticks(log)
    assert idx.size > 0                                    # the trigger was exercised
    pre = _str_col(log, "state_pre")
    assert list(pre[idx]) == ["ENGAGED"] * idx.size


# ------------------------------------------------------------------ post-manoeuvre hold
@pytest.mark.parametrize(("name", "seed"),
                         [(n, s) for n in (OVERTAKE[0], ABORT) for s in SEEDS],
                         ids=[f"{n}-s{s}" for n in (OVERTAKE[0], ABORT) for s in SEEDS])
def test_ego_holds_the_reference_lane_after_the_manoeuvre(name: str, seed: int) -> None:
    """After the manoeuvre the lane-relative error stays inside the lane-keeping bound."""
    log = _log(name, seed)
    done = int(np.flatnonzero(np.isin(_str_col(log, "beh"),
                                      ("LANE_CHANGE", "ABORT_LC")))[-1])
    dev = np.abs(_col(log, "e_y")[done:] - _col(log, "e_y_ref")[done:])
    assert float(np.max(dev)) <= E_Y_LANE_KEEP


# ------------------------------------------------------------------ rear-slip odometry
def test_est_log_records_v_y_rear_and_replays() -> None:
    """v_y_rear is logged and the offline replay of the est-mode log still matches."""
    sc = next(s for s in loc_catalogue() if s.name == "LOC-arc-R100-60")
    log = run_scenario(sc, 0, RunConfig(loc_mode="est"))
    assert "v_y_rear" in log.rows and len(log.rows["v_y_rear"]) == len(log.rows["t"])
    vy = _col(log, "v_y_rear")
    assert np.all(np.isfinite(vy)) and float(np.max(np.abs(vy))) > 1e-6

    stream = stream_from_log(log)
    assert stream.v_y_rear is not None and np.array_equal(stream.v_y_rear, vy)
    lms = tuple(Landmark(i, s + sc.faults.map_ds, l) for i, (s, l) in enumerate(sc.poles))
    result = replay(stream, sc.road(), lms, s0=float(log.rows["s_est"][0]))
    scored = score(stream, result)
    online = _col(log, "s_est")
    assert len(online) == len(result.est_s) == scored.n > 100
    # The log stores the tick-0 POSTERIOR; the replay starts from it, not from the runner's
    # pre-update prior, so the paths agree on the error statistics (test_loc_replay.py).
    if np.max(np.abs(online - result.est_s)) > 1e-6:
        online_rms = float(np.sqrt(np.mean((online - stream.s_true) ** 2)))
        assert abs(online_rms - scored.ate_s_rms) <= 0.05
    assert scored.ate_s_max <= 0.50


def test_rear_slip_improves_the_offline_lateral_estimate() -> None:
    """The rear-slip term is what the log now carries: 0.009 m e_y RMS vs 0.045 m at zero."""
    sc = next(s for s in loc_catalogue() if s.name == "LOC-arc-R100-60")
    log = run_scenario(sc, 0, RunConfig(loc_mode="est"))
    stream = stream_from_log(log)
    lms = tuple(Landmark(i, s + sc.faults.map_ds, l) for i, (s, l) in enumerate(sc.poles))
    s0 = float(log.rows["s_est"][0])
    with_vy = score(stream, replay(stream, sc.road(), lms, s0=s0))
    no_vy = score(stream, replay(dataclasses.replace(stream, v_y_rear=None), sc.road(), lms,
                                 s0=s0))
    assert with_vy.ate_ey_rms <= 0.02
    assert with_vy.ate_ey_rms < no_vy.ate_ey_rms


# ------------------------------------------------------------------ MPC feed-forward
def _lateral(path, s: float, v: float, e_y: float, e_psi: float):
    plant = initial_state_on_path(path, P, s, e_y, v, e_psi)
    return make_lateral_input(plant, path, P, s)


def test_mpc_kappa_ref_is_the_curved_lane_model() -> None:
    """A straight path + kappa_ref must reproduce the curved-lane model at the same state."""
    kappa = 1.0 / 100.0
    straight, curved = tracks.straight(400.0), tracks.arc(100.0, 1.6, "right", lead_in=0.0)
    a, b = _lateral(straight, 50.0, 20.0, 0.4, 0.02), _lateral(curved, 50.0, 20.0, 0.4, 0.02)
    assert b.rear.kappa == pytest.approx(kappa)
    cfg, mem = MpcConfig(), MpcMemory(u_prev=0.01)
    cmd_ref, _ = mpc_step(a, mem, P, cfg, kappa_ref=kappa)
    cmd_cur, _ = mpc_step(b, mem, P, cfg)
    assert cmd_ref.ok and cmd_cur.ok
    assert cmd_ref.delta == pytest.approx(cmd_cur.delta, abs=1e-12)
    cmd_flat, _ = mpc_step(a, mem, P, cfg)
    assert abs(cmd_ref.delta - cmd_flat.delta) > 1e-4      # the term is not vacuous


# ------------------------------------------------------------------ LDW indicator
def test_ldw_is_suppressed_on_the_indicated_side() -> None:
    lane = LaneEstimate(e_y=0.6, e_psi=0.05, kappa=0.0, width=3.5, confidence=0.9, t_meas=0.0)
    warn, _ = ldw_step(True, lane, 20.0, Side.NONE, 0.05, LdwMemory(), LdwConfig())
    assert warn.state is LdwState.WARN and warn.side is Side.RIGHT
    silent, _ = ldw_step(True, lane, 20.0, Side.RIGHT, 0.05, LdwMemory(), LdwConfig())
    assert silent.state is LdwState.ARMED


def test_pipeline_feeds_the_driver_indicator_into_the_ldw() -> None:
    """MANUAL drift with the right indicator held: no warning; without it: warning."""
    base = next(s for s in catalogue() if s.name == "LDW-drift-70")
    held = dataclasses.replace(base, driver=(DriverEvent(1.0, "indicator_right", 20.0),))
    log = run_scenario(base, 0)
    warned = [round(t, 2) for t, x in zip(_col(log, "t"), _str_col(log, "ldw"))
              if x == "WARN"]
    assert warned, "the drift scenario must warn without an indicator"
    assert not any(x == "WARN" for x in _str_col(run_scenario(held, 0), "ldw")), warned


# ------------------------------------------------------------------ planner standstill bug
def test_planner_does_not_evade_at_a_standstill() -> None:
    """Found in closed loop: at v ~ 2 m/s the required decel is +inf, so EVADE used to fire
    while the ego was already stopped behind the obstacle. The time-parameterised quintic then
    implied an unbounded curvature (|kappa_ref| > 15 1/m tripped M3). Fixed with v_min_evade."""
    stopped = LaneObject(1, 25.0, 0.0, 0.0)
    inp = BehaviorInputs(t=0.0, dt=0.05, v=2.0, v_set=20.0, s_front=24.0, ego_length=4.7,
                         objects=(stopped,), engaged=True)
    out, _ = behavior_step(inp, BehaviorMemory(), BehaviorConfig())
    assert out.state is not BehaviorState.EVADE
    assert BehaviorConfig().v_min_evade > 0.0


# ------------------------------------------------------------------ the checks can fail
def _man_log(n: int = 40, **over) -> RunLog:
    rows: dict[str, list] = {
        "t": [0.05 * i for i in range(n)], "beh": ["KEEP"] * n, "beh_lane": [0] * n,
        "beh_dir": [0] * n, "indicator_cmd": ["NONE"] * n, "a_y": [0.0] * n,
        "actors": [()] * n, "s": [0.0] * n, "e_y": [0.0] * n, "state_pre": ["ENGAGED"] * n,
    }
    rows.update(over)
    return RunLog("synthetic", 0, 0.05, rows=rows)


def _lane_change(lead_ticks: int = 30, change: int = 90, ay: float = 2.0,
                 pre: str = "ENGAGED") -> RunLog:
    """A synthetic LANE_CHANGE to lane +1 after `lead_ticks` ticks with the lamp on."""
    n, i0 = lead_ticks + change + 5, lead_ticks
    beh = ["KEEP"] * i0 + ["LANE_CHANGE"] * change + ["KEEP"] * 5
    lane = [0] * i0 + [1] * (change + 5)
    direc = [0] * i0 + [1] * (change + 5)
    lamp = ["RIGHT"] * (i0 + change) + ["NONE"] * 5
    return _man_log(n, beh=beh, beh_lane=lane, beh_dir=direc, indicator_cmd=lamp,
                    a_y=[0.0] * i0 + [ay] * change + [0.0] * 5, state_pre=[pre] * n)


def _named(log: RunLog) -> dict:
    return {c.name: c for c in check_manoeuvres(log, P)}


def test_a_clean_synthetic_lane_change_passes_every_check() -> None:
    checks = _named(_lane_change())
    assert all(c.ok for c in checks.values()), [(c.name, c.detail) for c in checks.values()]
    assert not checks["lane change duration"].not_applicable


def test_the_indicator_lead_check_can_fail() -> None:
    short = _lane_change(lead_ticks=4)                     # 0.20 s < 1.0 s
    c = _named(short)["indicator lead"]
    assert not c.ok and c.detail.startswith("0.20")


def test_the_lane_change_duration_check_can_fail() -> None:
    slow = _lane_change(change=int(round(T_LC_MAX / 0.05)) + 1)      # 5.05 s > 5.0 s
    assert not _named(slow)["lane change duration"].ok


def test_the_lane_change_ay_check_can_fail() -> None:
    assert not _named(_lane_change(ay=3.5))["lane change a_y"].ok


def test_the_permission_check_can_fail() -> None:
    assert not _named(_lane_change(pre="DEGRADED"))["manoeuvre only when ENGAGED"].ok


def test_the_overlap_check_can_fail() -> None:
    n = 10
    actors = [((1, 0.0, 0.0, 4.7, 1.85, 10.0),)] * n          # an actor on the ego footprint
    log = _man_log(n, actors=actors)
    assert not _named(log)["no actor overlap"].ok
    assert _named(_man_log(n))["no actor overlap"].ok
