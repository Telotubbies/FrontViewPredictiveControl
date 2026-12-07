"""M1: road geometry, Frenet projection and sign conventions (CTL-03 prerequisites)."""
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from adas.core.mathutil import clamp, rate_limit, wrap_angle
from adas.road.path import Path
from adas.road import tracks

R = 50.0


def test_wrap_angle_range():
    for a in np.linspace(-20, 20, 401):
        w = wrap_angle(a)
        assert -math.pi <= w < math.pi
        assert math.isclose(math.sin(w), math.sin(a), abs_tol=1e-12)


def test_clamp_and_rate_limit():
    assert clamp(5.0, -1.0, 1.0) == 1.0
    assert clamp(-5.0, -1.0, 1.0) == -1.0
    assert rate_limit(prev=0.0, target=1.0, max_step=0.1) == pytest.approx(0.1)
    assert rate_limit(prev=0.0, target=-1.0, max_step=0.1) == pytest.approx(-0.1)
    assert rate_limit(prev=0.0, target=0.05, max_step=0.1) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        clamp(0.0, 1.0, -1.0)


def test_straight_projection_signs():
    path = tracks.straight(length=100.0)
    # point to the RIGHT of an eastbound path is +y in CARLA convention
    f = path.project(10.0, 2.0, psi=0.0)
    assert f.s == pytest.approx(10.0)
    assert f.e_y == pytest.approx(2.0)
    assert f.e_psi == pytest.approx(0.0)
    # heading clockwise of the tangent (toward +y) -> e_psi > 0
    assert path.project(10.0, 0.0, psi=0.1).e_psi == pytest.approx(0.1)


def test_right_turn_has_positive_curvature_and_turns_toward_plus_y():
    path = tracks.arc(radius=R, angle=math.pi / 2, turn="right")
    assert path.kappa_at(10.0) == pytest.approx(1.0 / R, rel=1e-9)
    end = path.point_at(path.length)
    assert end.x == pytest.approx(R, abs=1e-6)
    assert end.y == pytest.approx(R, abs=1e-6)
    assert end.psi == pytest.approx(math.pi / 2, abs=1e-9)


def test_left_turn_negative_curvature():
    path = tracks.arc(radius=R, angle=math.pi / 2, turn="left")
    assert path.kappa_at(5.0) == pytest.approx(-1.0 / R)
    assert path.point_at(path.length).y == pytest.approx(-R, abs=1e-6)


@settings(max_examples=200, deadline=None)
@given(theta=st.floats(0.05, math.pi / 2 - 0.05), offset=st.floats(-3.0, 3.0))
def test_arc_projection_matches_analytic(theta, offset):
    """Right arc centred at (0, R): point at angle theta with radial offset."""
    path = tracks.arc(radius=R, angle=math.pi / 2, turn="right")
    # path point at arc angle theta: (R sin th, R - R cos th); right normal points to centre
    rad = R - offset  # offset > 0 means toward centre (= right of path)
    x = rad * math.sin(theta)
    y = R - rad * math.cos(theta)
    f = path.project(x, y, psi=theta)
    assert f.s == pytest.approx(R * theta, abs=1e-6)
    assert f.e_y == pytest.approx(offset, abs=1e-6)
    assert f.e_psi == pytest.approx(0.0, abs=1e-9)
    assert f.kappa == pytest.approx(1.0 / R, rel=1e-9)


def test_projection_with_hint_is_local():
    path = tracks.s_curve(radius=40.0, angle=math.pi / 3, straight=20.0)
    p = path.point_at(55.0)
    f = path.project(p.x, p.y, psi=p.psi, s_hint=54.0)
    assert f.s == pytest.approx(55.0, abs=1e-6)


def test_clothoid_curvature_is_linear_in_s():
    path = tracks.clothoid(kappa_end=0.02, length=50.0, lead_in=10.0)
    assert path.kappa_at(5.0) == pytest.approx(0.0, abs=1e-12)
    assert path.kappa_at(35.0) == pytest.approx(0.01, rel=0.02)


def test_path_rejects_bad_input():
    with pytest.raises(ValueError):
        Path.from_curvature(lambda s: 0.0, length=-1.0)
    with pytest.raises(ValueError):
        Path.from_curvature(lambda s: float("nan"), length=10.0)


def _two_lap_circle() -> Path:
    r = 100.0
    return Path.from_curvature(lambda s: 1.0 / r, 4.0 * math.pi * r)


def test_stations_returns_one_station_per_lap():
    path = _two_lap_circle()
    lap = 2.0 * math.pi * 100.0
    p = path.point_at(100.0)
    st = path.stations(p.x, p.y)
    assert len(st) == 2
    assert st[1] - st[0] == pytest.approx(lap, abs=1.0)


def test_stations_on_a_straight_equals_project():
    path = tracks.straight(length=100.0)
    st = path.stations(40.0, 0.7)
    assert len(st) == 1
    assert st[0] == pytest.approx(path.project(40.0, 0.7, 0.0).s, abs=0.01)


def test_stations_drops_a_crossing_leg_farther_than_tol():
    from adas.carla_bridge.bridge import path_from_poses
    leg_a = [(float(x), 0.0, 0.0) for x in range(0, 101)]
    leg_b = [(50.0, 60.0 - j, 90.0) for j in range(0, 56)]      # ends 5 m from leg A
    path = path_from_poses(leg_a + leg_b)
    st = path.stations(50.0, 0.0)
    assert len(st) == 1 and st[0] == pytest.approx(50.0, abs=0.01)


def test_stations_keeps_both_laps_when_the_second_runs_one_lane_over():
    from adas.carla_bridge.bridge import path_from_poses
    lap = [(r * math.sin(a), r - r * math.cos(a), math.degrees(a))
           for r, a in ((100.0 + 3.0 * min(1.0, max(0.0, i - 300) / 60.0),
                         i * 2.0 * math.pi / 360.0) for i in range(700))]
    path = path_from_poses(lap)
    a = math.radians(90.0)
    st = path.stations(100.0 * math.sin(a), 100.0 - 100.0 * math.cos(a))
    assert len(st) == 2 and st[1] - st[0] > 600.0


def test_stations_rejects_a_non_finite_point():
    with pytest.raises(ValueError, match="Path.stations"):
        _two_lap_circle().stations(float("nan"), 0.0)
