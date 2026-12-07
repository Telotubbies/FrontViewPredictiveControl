"""W3 wiring: lattice planner and perception health behind opt-in StackConfig flags."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from adas.carla_bridge import campaign
from adas.carla_bridge.run_carla import LoopConfig, parse_args, with_stack_flags
from adas.safety.perception_health import HealthConfig
from adas.sim.pipeline import StackConfig
from adas.sim.runner import RunConfig, run_scenario
from adas.sim.scenario import Actor, catalogue
from adas.supervisor.statechart import SupState


def _sc(name):
    return next(s for s in catalogue() if s.name == name)


def test_flags_default_off() -> None:
    c = StackConfig()
    assert not c.lattice_enabled and not c.health_enabled
    assert not LoopConfig().imm_tracker
    a = parse_args([])
    assert not a.lattice and not a.perception_health and not a.imm_tracker
    assert with_stack_flags(c, None, False) is c


def test_cli_flags_parse_and_apply() -> None:
    a = parse_args(["--lattice", "--perception-health", "--imm-tracker"])
    assert a.lattice and a.perception_health and a.imm_tracker
    s = with_stack_flags(StackConfig(), None, False, a.lattice, a.perception_health)
    assert s.lattice_enabled and s.health_enabled


def test_campaign_applies_new_flags(monkeypatch, tmp_path) -> None:
    seen = []

    def fake_run(**kw):
        seen.append(kw["cfg"])
        raise RuntimeError("stop")

    monkeypatch.setattr(campaign, "run", fake_run)
    name = campaign.MATRICES["full"](seconds=1.0)[0].name
    campaign.main(["--out", str(tmp_path), "--no-rerun", "--only", name,
                   "--lattice", "--perception-health"])
    assert seen[0].stack.lattice_enabled and seen[0].stack.health_enabled


def test_lattice_stopped_lead_no_collision() -> None:
    # engaged at 5 m/s, stopped car 90 m ahead in lane (the catalogue case is never engaged)
    sc = replace(_sc("AEB-lead-stopped-50"), v0=5.0, t_end=25.0, actors=(Actor(1, 90.0, 0.0),))
    on = run_scenario(sc, 0, RunConfig(lattice_enabled=True))
    off = run_scenario(sc, 0, RunConfig())
    assert not on.collided and on.col("gap").min() > 0.5
    assert np.nanmin(on.col("v_target")) < np.nanmin(off.col("v_target")) - 5.0   # cap binds
    assert on.col("v")[-1] < 0.5                                   # stops behind the obstacle


def _reasons(log) -> str:
    return "|".join(map(str, log.col("reasons")))


def test_health_nominal_run_has_no_ph_reason_and_engages() -> None:
    log = run_scenario(_sc("LK-straight-30"), 0, RunConfig(health_enabled=True))
    assert "PH:" not in _reasons(log)
    assert SupState.ENGAGED.value in set(map(str, log.col("state")))


def test_health_frame_stall_asserts_and_degrades() -> None:
    log = run_scenario(_sc("FLT-frame-stall-50"), 0, RunConfig(health_enabled=True))
    assert "PH:frozen" in _reasons(log)
    assert set(map(str, log.col("state"))) & {SupState.DEGRADED.value, SupState.MRM.value}


def test_health_latency_fault_blocks_engagement() -> None:
    cfg = RunConfig(health_enabled=True, measure_compute=True,
                    health=HealthConfig(lat_budget_ms=1e-6))
    log = run_scenario(_sc("LK-straight-30"), 0, cfg)
    assert "PH:latency" in _reasons(log)
    assert SupState.ENGAGED.value not in set(map(str, log.col("state")))
