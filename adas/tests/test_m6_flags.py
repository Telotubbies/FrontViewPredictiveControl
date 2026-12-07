"""Opt-in --j-kappa-cap / --vru-caution wiring [SIM-SURROGATE]."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from adas.carla_bridge import campaign
from adas.carla_bridge.run_carla import parse_args, with_stack_flags
from adas.core.types import ObjectKind, ObjectTrack
from adas.sim import pipeline
from adas.sim.pipeline import StackConfig
from adas.sim.pipeline import NOMINAL
from adas.tests.test_pipeline import _rig

CYCLIST = ObjectTrack(5, 8.0, 1.8, 0.0, width=0.6, length=1.8, kind=ObjectKind.VEHICLE)


def test_run_carla_parse_defaults_and_flags() -> None:
    d = parse_args([])
    assert d.j_kappa_cap is None and d.vru_caution is False
    p = parse_args(["--j-kappa-cap", "2.5", "--vru-caution"])
    assert p.j_kappa_cap == 2.5 and p.vru_caution is True


def test_flags_reach_the_stack_config() -> None:
    base = StackConfig()
    assert with_stack_flags(base, None, False) is base
    on = with_stack_flags(base, 2.5, True)
    assert on.speed_planner.j_kappa_cap == 2.5 and on.vru_caution is True


def test_campaign_parses_and_applies_flags(monkeypatch, tmp_path) -> None:
    seen = []

    def fake_run(**kw):
        seen.append(kw["cfg"])
        raise RuntimeError("stop")                       # the cell is logged as FAILED

    monkeypatch.setattr(campaign, "run", fake_run)
    name = campaign.MATRICES["full"](seconds=1.0)[0].name
    campaign.main(["--out", str(tmp_path), "--no-rerun", "--only", name,
                   "--j-kappa-cap", "2.5", "--vru-caution"])
    assert seen[0].stack.speed_planner.j_kappa_cap == 2.5 and seen[0].stack.vru_caution
    seen.clear()
    campaign.main(["--out", str(tmp_path), "--no-rerun", "--only", name])
    assert seen[0].stack.speed_planner.j_kappa_cap is None and not seen[0].stack.vru_caution


def _nominal_run(monkeypatch, cfg, objs, n=40):
    monkeypatch.setattr(pipeline, "measure_objects", lambda *a, **k: list(objs))
    obs, mem, setup, _ = _rig()
    rng, rng_loc = np.random.default_rng(1), np.random.default_rng(2)
    outs = []
    for k in range(n):
        out, mem = pipeline.stack_step(replace(obs, t=0.05 * k, k=k), mem, setup, cfg, rng,
                                       rng_loc)
        outs.append(out)
    return outs, setup


def test_caution_caps_v_target_and_off_is_identical(monkeypatch) -> None:
    cfg = _rig()[3]
    off, setup = _nominal_run(monkeypatch, cfg, [CYCLIST])
    dflt, _ = _nominal_run(monkeypatch, cfg, [CYCLIST])
    on, _ = _nominal_run(monkeypatch, replace(cfg, vru_caution=True), [CYCLIST])
    nom = [o for o in on if o.state in NOMINAL]
    assert nom, "run never reached NOMINAL"
    assert min(o.v_target for o in nom) < setup.v_set - 1.0
    assert all(math.isclose(a.v_target, b.v_target) or (math.isnan(a.v_target) and math.isnan(b.v_target))
               for a, b in zip(off, dflt))
    assert [o.cmd for o in off] == [o.cmd for o in dflt]
    assert any(o.v_target >= setup.v_set - 1e-9 for o in off if o.state in NOMINAL)
