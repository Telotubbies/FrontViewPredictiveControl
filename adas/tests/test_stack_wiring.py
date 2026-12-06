"""Opt-in wiring of LKA, BSW, lamps, solid lines, TSR gate and M5 in stack_step [SIM-SURROGATE]."""
from __future__ import annotations

import time
from dataclasses import replace

import pytest

from adas.core.types import DriverInput, ObjectKind, ObjectTrack
from adas.features.ldw import LdwOutput, LdwState, Side
from adas.features.bsw import BswMemory, SideMemory
from adas.features.tsr import TsrMemory
from adas.planning import behavior as bh
from adas.sim import pipeline
from adas.supervisor.statechart import SupState
from adas.supervisor.supervisor import SupervisorMemory
from adas.tests.test_pipeline import _rig, _step


def _standby(driver: DriverInput):
    obs, mem, setup, cfg = _rig()
    for k in range(3):                                      # INIT -> STANDBY
        _, mem = _step(replace(obs, t=0.05 * k, k=k, driver=DriverInput()), mem, setup, cfg)
    assert mem.state is SupState.STANDBY
    return replace(obs, t=0.15, k=3, driver=driver), mem, setup, cfg


@pytest.mark.parametrize("enabled, intent, moves", [(True, False, True), (False, False, False),
                                                    (True, True, False)])
def test_lka_overlays_the_driver_angle_only_when_enabled_without_intent(monkeypatch, enabled,
                                                                        intent, moves):
    obs, mem, setup, cfg = _standby(DriverInput(indicator_right=intent))
    monkeypatch.setattr(pipeline, "ldw_step",
                        lambda *a: (LdwOutput(LdwState.WARN, Side.RIGHT, 0.5), a[5]))
    out, _ = _step(obs, mem, setup, replace(cfg, lka_enabled=enabled))
    assert (out.cmd.delta < 0.0) is moves                  # e_y0 = +0.3 right -> steer left
    assert out.lka_active is moves


@pytest.mark.parametrize("driver, lamp", [(DriverInput(), "NONE"),
                                          (DriverInput(indicator_left=True), "LEFT")])
def test_driver_indicator_reaches_the_command(driver, lamp):
    obs, mem, setup, cfg = _standby(driver)
    out, _ = _step(obs, mem, setup, cfg)
    assert out.cmd.indicator == lamp and out.cmd.hazard is False


def test_rmf_lights_the_hazard_lamp_on_the_command():
    obs, mem, setup, cfg = _rig()
    mem = replace(mem, state=SupState.MRM, sup_mem=SupervisorMemory(state=SupState.MRM),
                  rmf_latched=True)
    out, _ = _step(obs, mem, setup, cfg)
    assert out.state is SupState.MRM and out.cmd.hazard


def test_bsw_sees_a_vehicle_alongside_only_when_enabled():
    obs, mem, setup, cfg = _rig()
    obj = ObjectTrack(1, -4.0, 3.5, 0.0, kind=ObjectKind.VEHICLE)
    mem = replace(mem, objs=[obj],
                  bsw_mem=BswMemory(right=SideMemory(False, 1)))
    stalled = replace(obs, stall=True)                     # holds mem.objs
    assert _step(stalled, mem, setup, replace(cfg, bsw_enabled=True))[0].bsw.right_level == 1
    assert _step(stalled, mem, setup, cfg)[0].bsw.right_level == 0


@pytest.mark.parametrize("flag, why", [("bsw_right", "blind spot"),
                                       ("lane_line_solid_right", "solid line")])
def test_right_lane_change_is_refused_and_cancelled(flag, why):
    cfg = bh.BehaviorConfig()
    inp = bh.BehaviorInputs(0.0, 0.05, 20.0, 25.0, 100.0, 4.7, engaged=True, indicator_right=True)
    _, prep = bh.behavior_step(inp, bh.BehaviorMemory(), cfg)
    assert prep.state is bh.BehaviorState.PREPARE_LC
    blocked = replace(inp, **{flag: True})
    for mem in (bh.BehaviorMemory(), prep):
        out, new = bh.behavior_step(blocked, mem, cfg)
        assert new.state is bh.BehaviorState.KEEP and why in out.reason


@pytest.mark.parametrize("origin_blocked, state", [(False, bh.BehaviorState.ABORT_LC),
                                                   (True, bh.BehaviorState.EVADE)])
def test_evade_returns_only_to_a_safe_origin_lane(origin_blocked, state):
    objs = (bh.LaneObject(1, 98.0, 3.5, 20.0),)            # alongside in the target lane
    if origin_blocked:
        objs += (bh.LaneObject(2, 110.0, 0.0, 0.0),)
    inp = bh.BehaviorInputs(0.5, 0.05, 20.0, 20.0, 100.0, 4.7, objs, engaged=True)
    mem = bh.BehaviorMemory(bh.BehaviorState.EVADE, 0, 1)
    assert bh.behavior_step(inp, mem, bh.BehaviorConfig())[1].state is state


def test_tsr_forgets_its_limit_in_fault():
    obs, mem, setup, cfg = _rig()
    mem = replace(mem, tsr_mem=TsrMemory(13.9))
    assert _step(obs, mem, setup, cfg)[0].v_limit == 13.9
    fault = replace(mem, state=SupState.FAULT, sup_mem=SupervisorMemory(state=SupState.FAULT))
    out, new = _step(obs, fault, setup, cfg)
    assert out.state is SupState.FAULT and out.v_limit is None and new.tsr_mem == TsrMemory()


@pytest.mark.parametrize("measured", [True, False])
def test_m5_counts_a_real_overrun_only_when_measuring(monkeypatch, measured):
    obs, mem, setup, cfg = _rig()
    real = pipeline._candidates
    monkeypatch.setattr(pipeline, "_candidates",
                        lambda *a, **k: (time.sleep(0.06), real(*a, **k))[1])
    _, new = _step(obs, mem, setup, replace(cfg, measure_compute=measured))
    assert new.mon_mem.overrun == int(measured)
