"""Crossing-VRU AEB target prediction: predictive in-path, sensor lateral rate, CARLA v_l.

[SIM-SURROGATE] The surrogate runner feeds ActorTruth.v_l from a central difference of the
scripted lateral() actor (adas/sim/runner.py _lateral_rate), so a scripted crossing actor does
reach the AEB in closed loop; the last test here exercises exactly that. ObjectTrack.y_rel /
v_rel_y are PATH-RELATIVE (offset/rate w.r.t. the ego path), so no curvature term appears in
the corridor tests. [SIM-SURROGATE]
"""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import adas.sim.pipeline as pipeline
from adas.carla_bridge.world import actor_truth
from adas.core.types import ObjectKind, ObjectTrack
from adas.features.target_selection import (TargetConfig, TargetMemory, in_path,
                                            nearest_in_path, predictive_in_path,
                                            select_acc_target)
from adas.road import tracks
from adas.sim.runner import run_scenario
from adas.sim.scenario import EGO_FRONT0, Actor, Scenario
from adas.sim.sensors import ActorTruth, SensorConfig, measure_objects

CFG = TargetConfig()
HALF_PED = 0.5 * (CFG.corridor_width + 0.6)      # corridor half width seen by a 0.6 m wide ped


def _obj(track_id: int = 1, x_rel: float = 20.0, y_rel: float = 3.0, v_rel_y: float = 0.0,
         v_rel_x: float = -15.0, kind: ObjectKind = ObjectKind.PEDESTRIAN,
         length: float = 0.6, width: float = 0.6) -> ObjectTrack:
    return ObjectTrack(track_id=track_id, x_rel=x_rel, y_rel=y_rel, v_rel_x=v_rel_x,
                       v_rel_y=v_rel_y, length=length, width=width, kind=kind)


# ---------------------------------------------------------------- predictive in-path (AEB)

def test_crossing_pedestrian_enters_in_time_is_a_candidate():
    """20 m gap, ego 15 m/s -> t_reach = 1.33 s; ped walks left at 0.8 m/s from 2.5 m."""
    ped = _obj(y_rel=2.5, v_rel_y=-0.8)
    assert not in_path(ped, 0.0, CFG)                        # position-only corridor misses it
    assert 2.5 - 0.8 * (20.0 / 15.0) < HALF_PED              # it would be inside on arrival
    assert predictive_in_path(ped, 0.0, CFG)


def test_pedestrian_that_crosses_out_before_the_ego_arrives_is_not_a_candidate():
    """Started far right, sprinting left: inside the corridor at some point but gone at t_reach."""
    ped = _obj(x_rel=20.0, y_rel=8.0, v_rel_y=-10.0)         # y(1.33 s) = -5.3 m
    assert not in_path(ped, 0.0, CFG)
    assert not predictive_in_path(ped, 0.0, CFG)


def test_pedestrian_that_reaches_the_corridor_too_late_is_not_a_candidate():
    """Ped at 6 m right, 1.5 m/s: only 2 m of travel by t_reach, still outside the corridor."""
    ped = _obj(x_rel=20.0, y_rel=6.0, v_rel_y=-1.5)
    assert not predictive_in_path(ped, 0.0, CFG)


def test_parallel_adjacent_lane_car_is_not_a_candidate():
    """Same speed, 3.5 m off centre, no lateral rate: never predicted into the corridor."""
    car = _obj(y_rel=3.5, v_rel_x=0.0, v_rel_y=0.0, kind=ObjectKind.VEHICLE, width=1.85)
    assert not in_path(car, 0.0, CFG)
    assert not predictive_in_path(car, 0.0, CFG)
    assert not predictive_in_path(replace(car, v_rel_y=0.1), 0.0, CFG)   # slight drift


def test_corridor_is_path_relative_so_a_same_lane_object_on_a_curve_is_in_path():
    """y_rel = 0 means 'on the ego path' on a curve too: the kappa term must not be added.

    In the vehicle frame the path at 40 m on this R = 200 m curve sits at y = +4 m; the old
    |y_rel - kappa x^2 / 2| form therefore rejected a same-lane object and accepted the
    adjacent-lane one, which is the pre-fix bug.
    """
    kappa, x = 1.0 / 200.0, 40.0
    same_lane = _obj(x_rel=x, y_rel=0.0, v_rel_x=0.0, kind=ObjectKind.VEHICLE, width=1.85)
    adjacent = _obj(x_rel=x, y_rel=3.5, v_rel_x=0.0, kind=ObjectKind.VEHICLE, width=1.85)
    assert in_path(same_lane, kappa, CFG)
    assert not in_path(adjacent, kappa, CFG)
    assert predictive_in_path(same_lane, kappa, CFG)
    assert not predictive_in_path(adjacent, kappa, CFG)


def test_prediction_horizon_beyond_t_pred_max_is_position_only():
    """A ped 100 m away (ego closing 15 m/s, t_reach 6.7 s) is not tested at the capped time."""
    ped = _obj(x_rel=100.0, y_rel=2.75, v_rel_y=-0.4)        # t_reach = 6.7 s, cap 3 s
    assert 100.0 / 15.0 > CFG.t_pred_max
    assert abs(ped.y_rel - 0.4 * CFG.t_pred_max) < HALF_PED  # a capped-time test would say yes
    assert not in_path(ped, 0.0, CFG)
    assert not predictive_in_path(ped, 0.0, CFG)
    # inside the horizon the same geometry is a candidate
    near = replace(ped, x_rel=10.0, y_rel=HALF_PED + 0.4 * (10.0 / 15.0) - 0.05)
    assert predictive_in_path(near, 0.0, CFG)


def test_opening_object_is_never_predicted_into_path():
    """100 m ahead and not closing (v_rel_x >= 0): position-only decides, no future arrival."""
    car = _obj(x_rel=100.0, y_rel=3.0, v_rel_x=0.0, v_rel_y=-2.0,
               kind=ObjectKind.VEHICLE, width=1.0)
    assert not predictive_in_path(car, 0.0, CFG)
    car = _obj(x_rel=100.0, y_rel=3.0, v_rel_x=+4.0, v_rel_y=-2.0,
               kind=ObjectKind.VEHICLE, width=1.0)
    assert not predictive_in_path(car, 0.0, CFG)


def test_entering_the_corridor_just_after_arrival_is_a_candidate():
    """The ego occupies the station for (ego + obj length)/closing after t_reach.

    15 m/s closing, 20 m gap -> t_reach = 1.333 s, ego occupation until 1.687 s. The ped is
    outside the 1.6 m corridor at t_reach and enters 0.2 s later (y = 1.83 -> 1.6), so the
    point test at t_reach alone would drop it; the swept segment must keep it.
    """
    t_reach = 20.0 / 15.0
    t_enter = t_reach + 0.2
    y0 = HALF_PED + 1.0 * t_enter                            # |v_rel_y| = 1 m/s toward the ego
    ped = _obj(x_rel=20.0, y_rel=y0, v_rel_y=-1.0, v_rel_x=-15.0)
    assert not in_path(ped, 0.0, CFG)
    assert abs(y0 - 1.0 * t_reach) > HALF_PED                 # still outside at t_reach
    assert t_enter < t_reach + (CFG.ego_length + 0.6) / 15.0  # and inside the occupation
    assert predictive_in_path(ped, 0.0, CFG)


def test_object_that_left_the_corridor_before_arrival_is_not_a_candidate():
    """Crossed from 3 m right at 4 m/s: at t_reach it is at -2.33 m, outside the corridor."""
    ped = _obj(x_rel=20.0, y_rel=3.0, v_rel_y=-4.0, v_rel_x=-15.0)
    assert not in_path(ped, 0.0, CFG)
    assert 3.0 - 4.0 * (20.0 / 15.0) < -HALF_PED
    assert not predictive_in_path(ped, 0.0, CFG)


def test_vehicle_lateral_rate_deadband_does_not_filter_pedestrians():
    """0.25 m/s of sideways drift is vehicle noise (PROPOSED deadband 0.3) but real for a ped."""
    car = _obj(x_rel=20.0, y_rel=2.4, v_rel_x=-10.0, v_rel_y=-0.25,
               kind=ObjectKind.VEHICLE, width=1.85)
    assert abs(car.v_rel_y) < CFG.v_y_deadband_vehicle
    assert not predictive_in_path(car, 0.0, CFG)             # drift treated as 0 -> stays out
    assert predictive_in_path(car, 0.0, replace(CFG, v_y_deadband_vehicle=0.0))
    ped = _obj(x_rel=20.0, y_rel=2.0, v_rel_x=-10.0, v_rel_y=-0.25,
               kind=ObjectKind.PEDESTRIAN, width=0.6)
    assert predictive_in_path(ped, 0.0, CFG)                 # deadband is VEHICLE-only


def test_adjacent_lane_on_a_curve_is_not_predicted_into_path():
    """Regression (CARLA vru probe): ego path at 20.6 m is ~18.6 m right on a R=11 m corner.

    The actor's PATH-RELATIVE offset is 2.5 m (adjacent lane). Predicting with the ego-frame
    y_rel (which contains the +18.6 m path offset) made it look in-path; the path-relative
    form must not.
    """
    kappa, x = 0.0876, 20.6
    car = _obj(x_rel=x, y_rel=2.5, v_rel_x=-4.6, v_rel_y=0.0,
               kind=ObjectKind.VEHICLE, width=1.0)
    assert not in_path(car, kappa, CFG)
    assert not predictive_in_path(car, kappa, CFG)


def test_object_already_passed_is_not_predicted_back_into_path():
    """Regression (CARLA vru_cyc_40): x_rel < 0 gave a negative t_reach and a false FCW."""
    passed = _obj(x_rel=-1.08, y_rel=-18.10, v_rel_x=-0.258, v_rel_y=-4.083,
                  kind=ObjectKind.VEHICLE, length=1.84, width=0.66)
    assert not predictive_in_path(passed, 0.0, CFG)


def test_sign_behind_and_out_of_range_objects_are_never_candidates():
    sign = _obj(y_rel=0.0, kind=ObjectKind.SIGN)
    assert not predictive_in_path(sign, 0.0, CFG)
    assert not predictive_in_path(_obj(x_rel=-10.0, v_rel_y=-5.0), 0.0, CFG)
    assert not predictive_in_path(_obj(x_rel=CFG.x_max, v_rel_y=-5.0), 0.0, CFG)


def test_predictive_selection_is_opt_in_only():
    """nearest_in_path keeps its position-only default; ACC never sees the crossing ped."""
    ped = _obj(track_id=9, y_rel=2.5, v_rel_y=-0.8)
    assert nearest_in_path([ped], 0.0, CFG) is None
    assert nearest_in_path([ped], 0.0, CFG, predictive=True).track_id == 9
    tgt, _ = select_acc_target([ped], 0.0, TargetMemory(), CFG)
    assert tgt is None


# ------------------------------------------------------------------ sensor lateral rate

def _truth(**kw) -> ActorTruth:
    base = dict(track_id=1, s_rear=30.0, l=3.0, v=5.0, a=0.0, length=0.6, width=0.6,
                kind=ObjectKind.PEDESTRIAN, v_l=0.0)
    return ActorTruth(**{**base, **kw})


def test_measure_objects_populates_v_rel_y_from_actor_truth():
    objs = measure_objects([_truth(v_l=0.7)], 0.0, -5.0, 0.0, 10.0, 0.0,
                           np.random.default_rng(0), SensorConfig())
    assert len(objs) == 1 and objs[0].v_rel_y == pytest.approx(0.7)


def test_sigma_vy_zero_keeps_the_existing_rng_stream():
    rng = np.random.default_rng(11)
    measure_objects([_truth(v_l=0.2)], 0.0, -5.0, 0.0, 10.0, 0.0, rng, SensorConfig())
    ref = np.random.default_rng(11)
    ref.normal(size=2)                                        # the pre-change draw only
    assert rng.normal() == ref.normal()


def test_sigma_vy_adds_one_extra_draw_and_noise_on_v_rel_y():
    cfg = SensorConfig(sigma_vy=0.3)
    rng = np.random.default_rng(5)
    obj = measure_objects([_truth(v_l=0.7)], 0.0, -5.0, 0.0, 10.0, 0.0, rng, cfg)[0]
    ref = np.random.default_rng(5)
    n = ref.normal(size=2)
    expected = 0.7 + 0.3 * ref.normal()
    assert obj.v_rel_y == pytest.approx(expected)
    assert obj.x_rel == pytest.approx(30.0 + cfg.sigma_x * n[0])
    assert obj.v_rel_x == pytest.approx(5.0 - 10.0 + cfg.sigma_v * n[1])


@pytest.mark.parametrize("kappa", [1.0 / 11.4, 1.0 / 250.0])
def test_same_lane_object_on_a_curve_is_in_path_through_measure_objects(kappa: float) -> None:
    """Regression for the object-frame bug: y_rel from measure_objects is PATH-RELATIVE.

    measure_objects forms y_rel = a.l - ego_l, so a same-lane actor has y_rel = 0 whatever the
    curvature. The old |y_rel - kappa x^2 / 2| test rejected it: 3.2 m off at 40 m on R = 250 m
    and 17.5 m off at 20 m on R = 11.4 m, while accepting an adjacent-lane car at 3.5 m.
    """
    ego_l, ego_front, v_ego = 0.3, 0.0, 10.0
    same_lane = [
        ActorTruth(1, 20.0, ego_l, 5.0, 0.0, 4.7, 1.85, ObjectKind.VEHICLE),
        ActorTruth(2, 40.0, ego_l, 5.0, 0.0, 4.7, 1.85, ObjectKind.VEHICLE),
    ]
    adjacent = [
        ActorTruth(3, 20.0, ego_l + 3.5, 5.0, 0.0, 4.7, 1.85, ObjectKind.VEHICLE),
        ActorTruth(4, 20.0, ego_l + 3.5, 0.0, 0.0, 0.6, 0.6, ObjectKind.PEDESTRIAN),
    ]
    objs = measure_objects(same_lane + adjacent, ego_front, -5.0, ego_l, v_ego, 0.0,
                           np.random.default_rng(0), SensorConfig())
    assert [o.y_rel for o in objs[:2]] == pytest.approx([0.0, 0.0])
    for o in objs[:2]:
        assert in_path(o, kappa, CFG)                        # ACC position-only
        assert predictive_in_path(o, kappa, CFG)             # AEB predictive
    for o in objs[2:]:
        assert not in_path(o, kappa, CFG)                    # adjacent lane stays out
        assert not predictive_in_path(o, kappa, CFG)
    tgt, _ = select_acc_target(objs, kappa, TargetMemory(), CFG)
    assert tgt is not None and tgt.track_id == 1             # nearest same-lane lead
    aeb_tgt = nearest_in_path(objs, kappa, CFG, predictive=True)
    assert aeb_tgt is not None and aeb_tgt.track_id == 1


# ---------------------------------------------------------------- CARLA actor lateral truth

class _FakeActor:
    """Only the calls actor_truth makes, with a world-frame velocity."""
    id = 77
    type_id = "vehicle.lincoln.mkz"

    def __init__(self, x: float, y: float, vx: float, vy: float,
                 extent: tuple[float, float] = (2.0, 0.9)) -> None:
        self._x, self._y, self._vx, self._vy = x, y, vx, vy
        self.bounding_box = SimpleNamespace(
            extent=SimpleNamespace(x=extent[0], y=extent[1], z=0.8))

    def get_transform(self):
        return SimpleNamespace(location=SimpleNamespace(x=self._x, y=self._y, z=0.0),
                               rotation=SimpleNamespace(yaw=0.0))

    def get_velocity(self):
        return SimpleNamespace(x=self._vx, y=self._vy, z=0.0)

    def get_acceleration(self):
        return SimpleNamespace(x=0.0, y=0.0, z=0.0)


def test_carla_actor_truth_projects_velocity_on_the_path_normal():
    path = tracks.straight(200.0)
    right = actor_truth(path, _FakeActor(20.0, 3.0, 1.0, 0.5))
    assert right.v == pytest.approx(1.0)                     # tangent component
    assert right.v_l == pytest.approx(0.5)                   # +y is the right normal
    left = actor_truth(path, _FakeActor(20.0, -3.0, 0.4, -0.3))
    assert left.v == pytest.approx(0.4)
    assert left.v_l == pytest.approx(-0.3)


def test_carla_crossing_pedestrian_is_predicted_into_path():
    """World truth of the VRU campaign geometry -> measured track -> AEB candidate before entry."""
    path = tracks.straight(200.0)
    walker = _FakeActor(20.0, 2.4, 0.0, -0.7, extent=(0.3, 0.3))   # 0.6 x 0.6 m footprint
    walker.type_id = "walker.pedestrian.0001"
    truth = actor_truth(path, walker)
    assert truth.kind is ObjectKind.PEDESTRIAN and truth.v_l == pytest.approx(-0.7)
    objs = measure_objects([truth], 0.0, -5.0, 0.0, 15.0, 0.0, np.random.default_rng(0),
                           SensorConfig())
    assert predictive_in_path(objs[0], 0.0, CFG)
    assert not in_path(objs[0], 0.0, CFG)


# ------------------------------------------------------ closed-loop surrogate crossing

def _crossing_ped_scenario(gap: float = 30.6, t_start: float = 0.7) -> Scenario:
    """Straight road, ego at 50 km/h, a pedestrian crossing at 1.39 m/s from 1.5 m off the edge."""
    def lateral(t: float) -> float:
        return 3.25 if t < t_start else max(3.25 - 1.39 * (t - t_start), -4.0)

    return Scenario("Z_crossing_ped", lambda: tracks.straight(400.0), v0=13.9, v_set=13.9,
                    t_end=8.0, actors=(Actor(1, EGO_FRONT0 + gap, 0.0, lateral=lateral,
                                             length=0.6, width=0.6, kind="pedestrian"),))


def _aeb_summary(log) -> dict:
    t = np.asarray(log.rows["t"], float)
    aeb = np.asarray(log.rows["aeb"], str)
    gap = np.asarray(log.rows["gap"], float)
    on = aeb != "OFF"
    brake = np.isin(aeb, ("PARTIAL", "FULL", "HOLD"))
    return {
        "first": float(t[np.argmax(on)]) if on.any() else math.nan,
        "first_brake": float(t[np.argmax(brake)]) if brake.any() else math.nan,
        "levels": sorted(set(aeb.tolist()) - {"OFF"}),
        "min_gap": float(np.nanmin(gap)),
        "collided": bool(log.collided),
        "v_end": float(log.rows["v"][-1]),
    }


def test_surrogate_crossing_pedestrian_is_braked_without_collision(monkeypatch) -> None:
    """[SIM-SURROGATE] End to end: the runner's v_l reaches the AEB and the ego stops short.

    The same scenario is run position-only for comparison; the predictive candidate set is a
    superset of the position-only one, so its first stage cannot be later on the same seed.
    """
    sc = _crossing_ped_scenario()
    pred = _aeb_summary(run_scenario(sc, seed=0))
    orig = pipeline.nearest_in_path
    monkeypatch.setattr(pipeline, "nearest_in_path",
                        lambda objs, kappa, cfg, predictive=False: orig(objs, kappa, cfg, False))
    pos = _aeb_summary(run_scenario(sc, seed=0))
    assert {"PARTIAL", "FULL"} & set(pred["levels"])          # it braked
    assert not pred["collided"] and pred["min_gap"] > 0.0     # and stopped short
    assert pred["first"] <= pos["first"] + 1e-9
