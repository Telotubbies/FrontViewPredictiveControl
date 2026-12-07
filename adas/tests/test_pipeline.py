"""Contract tests for the extracted per-tick stack (adas/sim/pipeline.py) [SIM-SURROGATE].

What is covered here:
  * stack_step is a pure step: it returns a command and mutates neither WorldObs nor StackMemory;
  * the stack memory round-trips (deepcopy/replace) and two equal memories give equal next steps;
  * the runner really drives stack_step: `state_pre` is the previous tick's `state` (INIT at
    tick 0) and the `tr` column is non-empty exactly on the ticks where the state changed;
  * the runner reproduces its own log (all columns except the wall-clock time);
  * est mode records the EKF initial station prior (log.meta["s0_prior"]).

Bit identity against the PRE-refactor runner is checked offline (same code, same seeds):
`gt_identity_J.py <runner_before_J.py>` over adas.sim.scenario.catalogue() and
`est_identity_J.py` over adas.sim.scenario.loc_catalogue(), seeds 0 and 1 - "diffs 0" with
the "wall" column excluded. That check cannot live in the repo: it needs the old runner.
"""
from __future__ import annotations

import copy
import math
from dataclasses import fields, replace

import numpy as np
import pytest

from adas.control.common import make_lateral_input
from adas.core.types import DriverInput
from adas.sim.lateral_harness import initial_state_on_path
from adas.sim.pipeline import WorldObs, stack_init, stack_setup, stack_step
from adas.sim.runner import EGO_S0, LOC_RNG_STREAM, RunConfig, run_scenario
from adas.sim.scenario import catalogue, loc_catalogue

SEED = 0
N_HYST_TICKS = 21            # default t_hyst = 1.0 s at dt = 0.05 s -> engaged after this


def _rig(loc_mode: str = "gt", t: float = 0.0, k: int = 0):
    """A straight-road WorldObs plus a fresh memory (no plant integration involved)."""
    sc = catalogue()[0]                       # LK-straight-30, e_y0 = 0.3
    cfg = RunConfig(loc_mode=loc_mode)
    path = sc.road()
    plant = initial_state_on_path(path, cfg.p, EGO_S0, sc.e_y0, 10.0, 0.0)
    truth = make_lateral_input(plant, path, cfg.p)
    overhang = 0.5 * (cfg.p.length - cfg.p.wheelbase)
    obs = WorldObs(t=t, k=k, truth=truth, v=plant.v, r=plant.r, delta=plant.delta,
                   pose=(plant.x, plant.y, plant.psi), actors=(), signs=(), poles=(),
                   s_front=truth.rear.s + cfg.p.wheelbase + overhang,
                   s_back=truth.rear.s - overhang, ego_l=truth.rear.e_y, collided=False,
                   driver=DriverInput(engage_request=True), delta_driver=0.0, a_driver=0.0)
    setup = stack_setup(sc, path)
    mem = stack_init(setup, cfg, np.random.default_rng((SEED, LOC_RNG_STREAM)), truth.rear.s)
    return obs, mem, setup, cfg


def _step(obs, mem, setup, cfg):
    return stack_step(obs, mem, setup, cfg, np.random.default_rng(SEED),
                      np.random.default_rng((SEED, LOC_RNG_STREAM)))


def test_stack_step_returns_a_command():
    obs, mem, setup, cfg = _rig()
    out, _ = _step(obs, mem, setup, cfg)
    assert out.cmd is not None                     # INIT writes a brake + hand-brake command
    assert out.state_pre.value == "INIT" and out.state.value == "STANDBY"
    assert math.isnan(out.v_target)                # the speed chain re-initialises outside NOMINAL
    assert math.isfinite(out.wall) and out.wall >= 0.0


def test_stack_step_does_not_mutate_its_inputs():
    obs, mem, setup, cfg = _rig()
    obs_fields = [getattr(obs, f.name) for f in fields(obs)]
    mem_fields = [getattr(mem, f.name) for f in fields(mem)]
    objs_before = list(mem.objs)
    out, new_mem = _step(obs, mem, setup, cfg)
    assert [getattr(obs, f.name) for f in fields(obs)] == obs_fields
    assert [getattr(mem, f.name) for f in fields(mem)] == mem_fields
    assert mem.objs == objs_before                 # the held object list is not updated in place
    assert new_mem is not mem
    assert out.cmd is not None


def test_stack_step_reaches_engaged_through_the_same_memory():
    obs, mem, setup, cfg = _rig()
    states, pre_ok = [], True
    for k in range(N_HYST_TICKS + 5):
        state_before = mem.state
        out, mem = _step(replace(obs, t=k * cfg.dt, k=k), mem, setup, cfg)
        pre_ok = pre_ok and out.state_pre is state_before
        states.append(out.state.value)
    assert "ENGAGED" in states                     # supervisor engaged from the stack alone
    assert pre_ok                                  # state_pre is the memory state before the step
    assert mem.state.value == states[-1]           # the returned memory carries the post state


def test_stack_memory_round_trips():
    obs, mem, setup, cfg = _rig()
    for _ in range(3):                             # get past the first transitions
        _, mem = _step(obs, mem, setup, cfg)
    copy_mem = copy.deepcopy(mem)
    assert copy_mem == mem and replace(mem) == mem
    out_a, mem_a = _step(obs, mem, setup, cfg)
    out_b, mem_b = _step(obs, copy_mem, setup, cfg)
    assert mem_a == mem_b
    assert out_a.cmd == out_b.cmd and out_a.state == out_b.state
    assert out_a.v_target == out_b.v_target or (math.isnan(out_a.v_target)
                                                and math.isnan(out_b.v_target))


def _short(sc, t_end: float = 3.0):
    return replace(sc, t_end=t_end)


def test_runner_state_pre_is_the_previous_state():
    log = run_scenario(_short(catalogue()[0]), SEED)
    st, pre = log.rows["state"], log.rows["state_pre"]
    assert len(st) == len(pre) > 0
    assert pre[0] == "INIT"
    assert all(pre[i] == st[i - 1] for i in range(1, len(st)))
    assert any(pre[i] != st[i] for i in range(len(st)))     # at least one transition happened


def test_runner_transition_column_marks_the_state_change():
    log = run_scenario(_short(catalogue()[0]), SEED)
    for s, p, tr in zip(log.rows["state"], log.rows["state_pre"], log.rows["tr"]):
        assert (tr != "") == (s != p)


def test_runner_reproduces_its_own_log():
    sc = _short(catalogue()[0])
    a, b = run_scenario(sc, 3), run_scenario(sc, 3)
    assert sorted(a.rows) == sorted(b.rows)
    for name in a.rows:
        if name != "wall":
            assert a.rows[name] == b.rows[name], name


def test_est_mode_records_the_loc_initial_prior():
    sc = loc_catalogue()[0]
    cfg = RunConfig(loc_mode="est")
    path = sc.road()
    plant = initial_state_on_path(path, cfg.p, EGO_S0, sc.e_y0, sc.v0, sc.e_psi0)
    rng_loc = np.random.default_rng((SEED, LOC_RNG_STREAM))
    s0 = make_lateral_input(plant, path, cfg.p).rear.s + cfg.loc.p0_std[0] * rng_loc.normal()
    log = run_scenario(sc, SEED, cfg)
    assert log.meta["s0_prior"] == s0
    assert "s0_prior" not in run_scenario(catalogue()[0], SEED).meta   # est mode only


def test_unknown_loc_mode_is_rejected_by_stack_init():
    _, _, setup, _ = _rig(loc_mode="gt")
    with pytest.raises(ValueError, match="loc_mode"):
        stack_init(setup, RunConfig(loc_mode="slam"), np.random.default_rng(0), 0.0)


def test_behaviour_off_keeps_the_stack_outputs_empty():
    """Default config: no planner output, no lateral reference, no lamp (TASK Q opt-in)."""
    obs, mem, setup, cfg = _rig()
    out, new_mem = _step(obs, mem, setup, cfg)
    assert out.behavior is None and out.e_y_ref == 0.0 and out.indicator == "NONE"
    assert new_mem.beh_mem == mem.beh_mem and new_mem.lc_plan is None


def test_stack_step_is_pure_with_behaviour_enabled():
    obs, mem, setup, _ = _rig()
    cfg = RunConfig(behavior_enabled=True)
    obs_fields = [getattr(obs, f.name) for f in fields(obs)]
    mem_fields = [getattr(mem, f.name) for f in fields(mem)]
    _, new_mem = _step(obs, mem, setup, cfg)
    assert [getattr(obs, f.name) for f in fields(obs)] == obs_fields
    assert [getattr(mem, f.name) for f in fields(mem)] == mem_fields
    assert new_mem is not mem


def test_world_obs_rear_slip_defaults_to_zero():
    """Every field added to WorldObs has a default, so keyword constructors keep working."""
    obs, _, _, _ = _rig()
    assert obs.v_y_rear == 0.0
    assert replace(obs, v_y_rear=-0.4).v_y_rear == -0.4


def test_loc_tick_logs_the_ekf_lateral_estimate():
    obs, mem, setup, _ = _rig(loc_mode="est")
    out, _ = _step(obs, mem, setup, RunConfig(loc_mode="est"))
    assert math.isfinite(out.loc.e_y)
    out_gt, _ = _step(obs, mem, setup, RunConfig(loc_mode="gt"))
    assert math.isnan(out_gt.loc.e_y)
