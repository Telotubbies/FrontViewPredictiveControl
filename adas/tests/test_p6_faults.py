from dataclasses import replace

import pytest

from adas.sim import fault_suite as fs
from adas.sim import runner
from adas.sim.runner import RunConfig, run_scenario
from adas.sim.scenario import Faults

CASES = [(f, i) for f in fs.FAULTS for i in range(3)]


def test_unknown_fault_rejected():
    with pytest.raises(ValueError):
        fs.run_fault("nope", fs.scenarios()[0])


@pytest.mark.parametrize("fault,i", CASES)
def test_fault_outcome(fault, i):
    r = fs.run_fault(fault, fs.scenarios()[i])
    assert r.safe_stop, (f"{r.fault}/{r.scenario}: collided={r.collided} v_end={r.v_end:.2f} "
                         f"t_mrm={r.t_mrm} ran_red={r.ran_red} shield_bypass={r.shield_bypass}")


def test_latency_nominal_continues_and_budget_stops():
    sc = fs.scenarios()[0]
    nom, bud = (fs.run_fault(f, sc) for f in ("latency_2x_nominal", "latency_2x_budget"))
    assert nom.v_end > 10.0 and nom.t_mrm != nom.t_mrm       # still cruising, never MRM (nan)
    assert bud.v_end <= fs.V_STOP and bud.t_mrm <= fs.T_REACT


def test_shield_in_loop_is_not_vacuous():
    sc = replace(fs.shield_scenario(), faults=Faults(frame_stall=((fs.T_FAULT, fs.T_END + 1.0),)))
    off = run_scenario(sc, 0, RunConfig(lattice_enabled=True, health_enabled=True))
    assert off.collided                                       # without the shield: crash
    r = fs.run_fault("camera_drop", fs.shield_scenario())
    assert r.shield_ticks > 0 and r.shield_bypass == 0 and not r.collided and r.safe_stop


def test_shield_off_is_the_default_and_logs_no_shield_columns():
    assert not RunConfig().shield_in_loop and not RunConfig().light_plausibility
    log = run_scenario(fs.scenarios()[0], 0, RunConfig())
    assert "shield_a" not in log.rows


def test_bypass_check_detects_a_tampered_plant_input():
    class L:
        def col(self, k):
            import numpy as np
            return np.array([0.1, 0.2] if k == "shield_delta" else [1.0, 2.0])
    assert fs._bypass_count(L(), [(0.1, 1.0), (0.2, 2.0)]) == 0
    assert fs._bypass_count(L(), [(0.1, 1.0), (0.2, 2.5)]) == 1


def test_light_glitch_runs_the_red_without_plausibility():
    cfg = RunConfig(lattice_enabled=True, health_enabled=True, signals_enabled=True)
    with fs._patched(runner, "_world_obs", fs._signals_wrapper("light_red_as_green")):
        log = run_scenario(fs.scenarios()[0], 0, cfg)
    assert log.col("sig_ran_red").any()                       # the fault is real
