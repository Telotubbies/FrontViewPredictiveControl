"""Closed-loop integration of the localization stack (EKF + map-trust gate + M9) [SIM-SURROGATE].

* loc_mode="gt" (default) must not touch the estimator: the regression baseline stays intact
  (bit-identity against the pre-integration runner was verified once offline: 27 scenarios x
  seeds 0, 1, only the wall-clock column differs).
* loc_mode="est" fault scenarios must trip M9 the way MAP_LOCALIZATION_SLAM_DESIGN §9 expects.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from adas.road import tracks
from adas.road.map_view import ConstantCurvatureMap, FaultyMap, map_with_faults
from adas.sim.metrics import evaluate_run
from adas.sim.runner import RunConfig, run_scenario
from adas.sim.scenario import catalogue, loc_catalogue

EST = RunConfig(loc_mode="est")
FAULT_SCENARIOS = ("LOC-map-offset-20m-at-start-50", "LOC-map-offset-20m-50",
                   "LOC-map-kappa-x2-50", "LOC-landmark-blackout-50")


def _loc(name: str):
    return {sc.name: sc for sc in loc_catalogue()}[name]


def _failed(log, sc, cfg) -> list[str]:
    return [f"{c.name}: {c.detail}" for c in evaluate_run(log, sc, cfg)
            if not c.ok and not c.not_applicable]


def _rows_equal(a, b) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
            continue
        if x != y:
            return False
    return True


def test_gt_mode_bypasses_estimator():
    sc = catalogue()[0]
    log = run_scenario(sc, 0)
    assert all(log.col("loc_trust"))
    assert np.array_equal(log.col("s_est"), log.col("s"))
    assert not any(log.col("loc_deg")) and not any(log.col("loc_lost"))
    assert all(v == 0.0 for v in log.col("loc_var_s"))


def test_gt_mode_is_deterministic():
    sc = catalogue()[1]
    a, b = run_scenario(sc, 3), run_scenario(sc, 3)
    for k in a.rows:
        if k != "wall":
            assert _rows_equal(a.rows[k], b.rows[k]), k


def test_unknown_loc_mode_rejected():
    with pytest.raises(ValueError):
        run_scenario(catalogue()[0], 0, RunConfig(loc_mode="slam"))


@pytest.mark.parametrize("name", FAULT_SCENARIOS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_loc_fault_scenarios(name: str, seed: int):
    sc = _loc(name)
    log = run_scenario(sc, seed, EST)
    assert _failed(log, sc, EST) == []


def test_map_offset_at_start_never_trusts_map():
    log = run_scenario(_loc("LOC-map-offset-20m-at-start-50"), 0, EST)
    assert not any(log.col("loc_trust")[5:])
    assert any(log.col("loc_lost"))


def test_local_map_offset_is_trusted_before_the_fault():
    sc = _loc("LOC-map-offset-20m-50")
    log = run_scenario(sc, 0, EST)
    s = np.asarray(log.col("s"))
    trust = np.asarray(log.col("loc_trust"), bool)
    # The fault starts at s=200, but the landmark sensor sees up to lm_range_max=80 m ahead, so
    # shifted landmarks are observable from s~120: losing trust there is early detection, not a
    # false alarm. "Before the fault" therefore means: no faulty landmark is in range yet.
    lm_range = 80.0
    before = (s > 60.0) & (s < sc.faults.map_s_from - lm_range - 5.0)
    assert trust[before].mean() > 0.9
    assert not trust[s > sc.faults.map_s_from + 10.0].any()


def test_faulty_map_region():
    base = ConstantCurvatureMap(0.01)
    fm = FaultyMap(base, ds=20.0, kappa_scale=2.0, s_from=100.0)
    assert fm.kappa_at(50.0) == pytest.approx(0.01)
    assert fm.kappa_at(150.0) == pytest.approx(0.02)
    prof = fm.kappa_profile(90.0, 5.0, 4)          # stations 90, 95, 100, 105
    assert prof.tolist() == pytest.approx([0.01, 0.01, 0.02, 0.02])


def test_faulty_map_offset_shifts_features():
    path = tracks.straight(300.0)
    assert map_with_faults(path, 0.0, 1.0) is path
    fm = map_with_faults(ConstantCurvatureMap(0.0), 20.0, 1.0)
    assert isinstance(fm, FaultyMap) and fm.s_from == -math.inf
