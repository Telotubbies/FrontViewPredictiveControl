"""Closed-loop integration of the regulatory work (tasks R/S/T) in the shared stack (TASK U).

What is covered here, all through adas.sim.runner.run_scenario / adas.sim.pipeline unless said:
  * the default StackConfig is unchanged: no DMS escalation, no torque override, no legal cap;
  * UN R171 hands-off ladder in closed loop (VISUAL 5 s -> ACOUSTIC +10 s -> RMF +10 s) and the
    resulting MRM: commanded deceleration never below the -4 m/s^2 floor, hazard lamp latched,
    vehicle stopped in SAFE_STOP;
  * UN R79_B1 hands-off ladder (optical 15 s, acoustic 30 s) and the hand-back it requests at
    60 s (driver_disengage -> STANDBY);
  * eyes-off-road ladder with the condition cleared before the RMF delay;
  * an unresponsive driver: RMF at the acoustic onset, then MRM -> SAFE_STOP;
  * a driver torque override on a curve: the override is OR'd into the driver takeover and the
    system hands back; the MRM and driver paths are NOT lateral-jerk limited (arbiter unit test);
  * the legal speed cap (RulesConfig.v_legal_max through StackConfig.legal_speed_cap) is wired;
  * a Thai 3-lane motorway overtake: keep left, overtake right, slow lead, no true overlap;
  * the RMF metrics checks can fail (mutation test on a synthetic log).

[SIM-SURROGATE] Every timer here is the adas/hmi reading of the cited text; nothing in this file
is a compliance or type-approval result.

Run:
  C:/Users/Gigabyte/.venvs/fvpc_adas/Scripts/python.exe -m pytest -c adas/pytest.ini \
      --rootdir . adas/tests/test_regulatory_integration.py -q -p no:cacheprovider
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from adas.arbitration.arbiter import ArbiterConfig, ArbiterInputs, ArbiterMemory, arbiter_step
from adas.core.types import LatSource, VehicleParams
from adas.hmi.driver_state import DriverSignals
from adas.safety.envelope import EnvelopeConfig, physical_delta
from adas.sim.metrics import check_rmf, overlap_ticks
from adas.sim.pipeline import StackConfig, WorldObs
from adas.sim.runner import RunConfig, RunLog, run_scenario
from adas.sim.scenario import Scenario, regulatory_catalogue
from adas.supervisor.statechart import SupState as S

DT = 0.05
LEGAL = RunConfig(behavior_enabled=True, hmi_enabled=True, legal_speed_cap=True)
HANDS_OFF_R171 = "REG-hands-off-25-40-r171"
HANDS_OFF_R79 = "REG-hands-off-25-40-r79b1"
EYES_OFF = "REG-eyes-off-12"
UNRESPONSIVE = "REG-unresponsive-rmf-stop"
OVERRIDE = "REG-torque-override-curve"
MOTORWAY = "TH-motorway-overtake-3lane"
AEB_BRAKING = ("PARTIAL", "FULL", "HOLD")
A_RMF_FLOOR = -4.0


def _sc(name: str) -> Scenario:
    return next(s for s in regulatory_catalogue() if s.name == name)


@lru_cache(maxsize=None)
def _log(name: str, seed: int = 0, cfg: RunConfig = LEGAL) -> RunLog:
    return run_scenario(_sc(name), seed, cfg)


def _col(log: RunLog, name: str) -> np.ndarray:
    return np.asarray(log.rows[name], dtype=float)


def _str(log: RunLog, name: str) -> np.ndarray:
    return np.asarray(log.rows[name]).astype(str)


def _first(log: RunLog, col: str, value: str) -> float | None:
    idx = np.flatnonzero(_str(log, col) == value)
    return float(_col(log, "t")[idx[0]]) if idx.size else None


def _first_engaged(log: RunLog) -> float:
    idx = np.flatnonzero(_str(log, "state_pre") == "ENGAGED")
    assert idx.size, "the run never engaged"
    return float(_col(log, "t")[idx[0]])


# ------------------------------------------------ defaults stay inert
def test_default_config_does_not_escalate_or_cap():
    """hmi_enabled/legal_speed_cap False: a hands-off script changes nothing."""
    log = run_scenario(_sc(HANDS_OFF_R171), 0)
    assert set(_str(log, "hmi_level")) == {"NONE"}
    assert set(_str(log, "hmi_reason")) == {"NONE"}
    assert not any(log.rows["request_rmf"]) and not any(log.rows["hazard_lights"])
    assert not any(log.rows["override"])
    assert log.rows["state"][-1] == "ENGAGED"


def test_world_obs_dms_default_keeps_keyword_constructors_working():
    assert WorldObs.__dataclass_fields__["dms"].default == DriverSignals(True, True, 0.0, True)
    assert StackConfig().hmi_enabled is False and StackConfig().legal_speed_cap is False


# ------------------------------------------------ R171 hands-off -> RMF -> stop
def test_r171_hands_off_ladder_timings():
    log = _log(HANDS_OFF_R171)
    t0 = _first_engaged(log)
    t_vis, t_aco = _first(log, "hmi_level", "VISUAL"), _first(log, "hmi_level", "ACOUSTIC")
    t_rmf = _first(log, "hmi_level", "RMF_REQUEST")
    assert t_vis is not None and t_aco is not None and t_rmf is not None
    assert t_vis - t0 == pytest.approx(5.0, abs=2 * DT)
    assert t_aco - t_vis == pytest.approx(10.0, abs=2 * DT)
    assert t_rmf - t_aco == pytest.approx(10.0, abs=2 * DT)      # PROPOSED (text silent)
    assert set(_str(log, "hmi_reason")[_str(log, "hmi_level") == "RMF_REQUEST"]) == {"HANDS_OFF"}


def test_r171_rmf_deceleration_floor_hazard_lamp_and_stop():
    log = _log(HANDS_OFF_R171)
    rmf = np.asarray(log.rows["request_rmf"], bool)
    a_cmd = _col(log, "a_cmd")
    free = ~np.isin(_str(log, "aeb"), AEB_BRAKING)
    assert rmf.any() and not np.isin(_str(log, "aeb"), AEB_BRAKING).any()
    worst = float(np.min(a_cmd[rmf & free & np.isfinite(a_cmd)]))
    assert worst >= A_RMF_FLOOR - 1e-9
    assert all(log.rows["hazard_lights"][int(np.flatnonzero(rmf)[0]):])
    assert "MRM" in set(_str(log, "state")) and log.rows["state"][-1] == "SAFE_STOP"
    assert _col(log, "v")[-1] == pytest.approx(0.0, abs=0.2)
    assert not log.collided and overlap_ticks(log) == []


# ------------------------------------------------ R79_B1 ladder + hand-back
def test_r79_b1_ladder_uses_15s_and_30s_and_never_requests_an_rmf():
    log = _log(HANDS_OFF_R79)
    t0 = _first_engaged(log)
    assert _first(log, "hmi_level", "VISUAL") - t0 == pytest.approx(15.0, abs=2 * DT)
    assert _first(log, "hmi_level", "ACOUSTIC") - t0 == pytest.approx(30.0, abs=2 * DT)
    assert "RMF_REQUEST" not in set(_str(log, "hmi_level"))
    assert not any(log.rows["request_rmf"]) and not any(log.rows["hazard_lights"])
    assert log.rows["state"][-1] == "ENGAGED"


def test_r79_b1_deactivation_request_hands_back_to_the_driver():
    """The 60 s deactivation deadline (30 s after the acoustic warning) ends in STANDBY."""
    sc = replace(_sc(HANDS_OFF_R79), t_end=70.0)
    log = run_scenario(sc, 0, LEGAL)
    t0 = _first_engaged(log)
    idx = np.flatnonzero(_str(log, "state_pre") == "ENGAGED")
    last_engaged = float(_col(log, "t")[idx[-1]])
    assert last_engaged - t0 == pytest.approx(60.0, abs=3 * DT)
    i = int(idx[-1])                                            # last tick started ENGAGED
    assert _str(log, "state")[i] == "STANDBY"
    assert _str(log, "tr")[i] in ("T7", "T14")
    assert log.rows["state"][-1] == "STANDBY"


# ------------------------------------------------ eyes-off and unresponsive driver
def test_eyes_off_ladder_reaches_acoustic_and_resets():
    log = _log(EYES_OFF)
    t_vis, t_aco = _first(log, "hmi_level", "VISUAL"), _first(log, "hmi_level", "ACOUSTIC")
    assert t_vis is not None and t_aco is not None
    assert t_aco - t_vis == pytest.approx(3.0, abs=2 * DT)
    assert set(_str(log, "hmi_reason")[_str(log, "hmi_level") != "NONE"]) == {"EYES_OFF"}
    assert _first(log, "hmi_level", "RMF_REQUEST") is None      # eyes back on road at 14 s
    assert log.rows["hmi_level"][-1] == "NONE"                  # timer reset when cleared


def test_unresponsive_driver_requests_an_rmf_at_the_acoustic_onset():
    log = _log(UNRESPONSIVE)
    t0 = _first_engaged(log)
    t_rmf = _first(log, "hmi_level", "RMF_REQUEST")
    assert t_rmf - t0 == pytest.approx(15.0, abs=2 * DT)        # PROPOSED shortcut, not text
    assert "ACOUSTIC" not in set(_str(log, "hmi_level"))
    assert "MRM" in set(_str(log, "state")) and log.rows["state"][-1] == "SAFE_STOP"
    assert not log.collided


# ------------------------------------------------ driver torque override
def test_torque_override_hands_back_and_is_not_jerk_limited():
    log = _log(OVERRIDE)
    states = _str(log, "state")
    assert "ENGAGED" in set(states) and states[-1] == "STANDBY"
    ovr = np.flatnonzero(np.asarray(log.rows["override"], bool))
    assert ovr.size == 1                                        # flagged on the hand-back tick
    assert states[ovr[0]] == "STANDBY"
    assert abs(_col(log, "driver_torque")[ovr[0]]) >= 3.0        # T_override, PROPOSED
    assert _col(log, "driver_torque")[ovr[0]] > 0.0              # driver steers further right
    assert not log.collided


def test_mrm_and_driver_paths_bypass_the_lateral_jerk_limit():
    """comfort_delta only guards ENGAGED/DEGRADED: MRM and the driver keep the physical rate."""
    p, env, dt = VehicleParams(), EnvelopeConfig(), DT
    hist = tuple(0.0 for _ in range(round(env.t_jerk_window / dt)))
    step_phys = p.delta_rate_max * dt
    target = 0.10

    def delta(state: S, driver: float = 0.0) -> float:
        inp = ArbiterInputs(state=state, v=20.0, lat={LatSource.MPC: target},
                            a_speed=None, delta_driver=driver)
        out, _ = arbiter_step(inp, ArbiterMemory(delta_hist=hist), dt, p, env,
                              ArbiterConfig())
        return out.cmd.delta

    engaged, mrm, driver = delta(S.ENGAGED), delta(S.MRM), delta(S.STANDBY, target)
    assert engaged < mrm == pytest.approx(step_phys)
    assert driver == pytest.approx(physical_delta(target, 0.0, 20.0, dt, p, env))


# ------------------------------------------------ legal speed cap + Thai motorway overtake
def test_legal_speed_cap_bounds_the_closed_loop_speed():
    capped = _log(MOTORWAY)
    free = run_scenario(_sc(MOTORWAY), 0, replace(LEGAL, legal_speed_cap=False))
    assert float(np.max(_col(free, "v"))) > 35.0                 # v_set 130 km/h, no cap
    assert _col(capped, "v")[-1] == pytest.approx(120.0 / 3.6, abs=0.1)
    assert float(np.max(_col(capped, "v"))) < float(np.max(_col(free, "v")))


def test_thai_motorway_overtake_keeps_left_and_overtakes_right():
    log = _log(MOTORWAY)
    beh, lamp = _str(log, "beh"), _str(log, "indicator_cmd")
    assert "LANE_CHANGE" in set(beh)
    assert _col(log, "beh_lane")[-1] == 1.0                       # lane +1 = right (y right)
    assert _col(log, "e_y_ref")[-1] == pytest.approx(3.5)
    assert set(lamp) == {"NONE", "RIGHT"}
    assert overlap_ticks(log) == [] and not log.collided
    assert log.rows["state"][-1] == "ENGAGED"


# ------------------------------------------------ the RMF checks can fail
def _synthetic(n: int = 20, rmf_from: int = 5, a_cmd: float = -3.0,
               hazard: bool = True) -> RunLog:
    log = RunLog("synthetic", 0, DT)
    for i in range(n):
        log.add(t=i * DT, a_cmd=a_cmd if i >= rmf_from else 0.0,
                request_rmf=i >= rmf_from, hazard_lights=(i >= rmf_from) if hazard else False,
                aeb="OFF")
    return log


def test_rmf_checks_pass_and_fail():
    assert all(c.ok for c in check_rmf(_synthetic()))
    floor = check_rmf(_synthetic(a_cmd=-5.0))[0]
    assert not floor.ok and floor.name == "RMF decel floor"
    lamp = check_rmf(_synthetic(hazard=False))[1]
    assert not lamp.ok and lamp.name == "RMF hazard lamp"
    assert check_rmf(RunLog("empty", 0, DT))[0].not_applicable
