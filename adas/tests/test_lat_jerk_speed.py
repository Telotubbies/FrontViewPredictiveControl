"""Speed cap from the map's curvature step: |kappa(s + v 0.5) - kappa(s)| v^2 / 0.5 <= limit.

Measured on CARLA 1.0 (Town10HD/Town05/Town03/Town04): 57 of 58 lat_jerk failures sit on a map
curvature jump the planner drove at full curve speed. The cap is opt-in (PROPOSED limit)."""
from __future__ import annotations

import dataclasses

from adas.features.speed_planner import SpeedPlannerConfig, curve_speed_envelope
from adas.road.path import Path

WINDOW = 0.5
LIMIT = 2.5   # PROPOSED: half of the 5 m/s^3 check, the rest is the body-slip term (about 0.5x)
STEP_S = 100.0
K_STEP = 0.02


def _step_path() -> Path:
    return Path.from_curvature(lambda s: K_STEP if s < STEP_S else 0.0, 200.0, ds=0.5)


def _cfg(**kw) -> SpeedPlannerConfig:
    return dataclasses.replace(SpeedPlannerConfig(), **kw)


def test_default_config_keeps_the_curve_envelope_unchanged():
    path = _step_path()
    off = curve_speed_envelope(path, 95.0, 9.0, SpeedPlannerConfig())
    assert off == curve_speed_envelope(path, 95.0, 9.0, _cfg(j_kappa_cap=None))
    assert off[0] > 10.0   # the plain a_y cap (sqrt(2.3/0.02) = 10.7) lets the car through


def test_cap_limits_speed_at_a_curvature_step_to_the_jerk_bound():
    cap, _ = curve_speed_envelope(_step_path(), 99.0, 9.0, _cfg(j_kappa_cap=LIMIT))
    assert cap * cap * K_STEP / WINDOW <= LIMIT + 1e-6
    assert cap > 7.0   # not over-braked: sqrt(2.5 0.5 / 0.02) = 7.9 less the jerk lead


def test_cap_binds_gradually_as_the_step_nears():
    cap = [curve_speed_envelope(_step_path(), s, 9.0, _cfg(j_kappa_cap=LIMIT))[0]
           for s in (20.0, 80.0, 99.0)]
    assert cap[0] > cap[1] > cap[2]   # free far away, the braking envelope falls toward the step
    assert cap[0] > 9.0 > cap[2]


def test_cap_ignores_a_constant_curvature_arc():
    arc = Path.from_curvature(lambda s: K_STEP, 200.0, ds=0.5)
    assert (curve_speed_envelope(arc, 50.0, 9.0, _cfg(j_kappa_cap=LIMIT))
            == curve_speed_envelope(arc, 50.0, 9.0, SpeedPlannerConfig()))


def test_surrogate_drive_over_a_curvature_step_has_less_lateral_jerk_with_the_cap():
    from adas.compliance.checks import check_lat_jerk
    from adas.sim.runner import RunConfig, run_scenario
    from adas.sim.scenario import Scenario

    def road() -> Path:
        return Path.from_curvature(lambda s: 0.04 if 80.0 <= s < 200.0 else 0.0, 400.0, ds=0.5)

    sc = Scenario("curvature_step", road, v0=12.0, v_set=12.0, t_end=40.0)
    jerk = {}
    for cap in (None, LIMIT):
        log = run_scenario(sc, 0, RunConfig(speed_planner=_cfg(j_kappa_cap=cap)))
        jerk[cap] = check_lat_jerk({k: log.col(k) for k in ("t", "v", "r", "v_y", "a_y")}).value
    # the surrogate plant shows 4.55 m/s^3 off (CARLA: 5.2-6.9, body-slip term larger)
    assert jerk[LIMIT] < 0.8 * jerk[None]
