"""CARLA world adapter -> shared ADAS stack, without a server: truth conversions and a tick.

adas/carla_bridge/world.py turns CARLA truth into the WorldObs the pipeline consumes. These
tests drive the adapter with CARLA-shaped fakes and then push the result through the REAL
adas/sim/pipeline.stack_step, so the contract with the stack (keyword fields, actor truth, the
collision flag, the landmark poles) is checked without CARLA. [SIM-CARLA, not validated]
"""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from adas.carla_bridge.bridge import (
    path_from_poses,
    plant_state_from_truth,
    route_with_lead_in,
)

from adas.carla_bridge.world import (
    VRU_SPEED,
    CarlaWorld,
    _lane_at,
    actor_kind,
    actor_truth,
    bumper_stations,
    crossing_due,
    longitudinal_accel,
    read_ego,
    spawn_npcs,
    standstill_speed,
    synthetic_poles,
    truth_gap,
    vru_lateral_start,
    vru_plan,
    vru_spawn_pose,
    vru_speed,
)
from adas.control.common import make_lateral_input
from adas.core.types import ObjectKind
from adas.road.path import Path
from adas.sim.pipeline import StackConfig, stack_init, stack_setup, stack_step
from adas.sim.scenario import Scenario

LANE_TYPE = SimpleNamespace(Driving="DRIVING")
CARLA = SimpleNamespace(
    LaneType=LANE_TYPE,
    LaneChange=SimpleNamespace(NONE="NONE", Left="LEFT", Right="RIGHT", Both="BOTH"))
MAP = SimpleNamespace(get_waypoint=lambda loc: SimpleNamespace(lane_change="LEFT"))


class _FakeActor:
    """CARLA actor shape the adapter reads: transform, velocity, accel, bounding box."""

    def __init__(self, actor_id: int = 7, x: float = 0.0, y: float = 0.0, yaw_deg: float = 0.0,
                 vx: float = 0.0, vy: float = 0.0, ax: float = 0.0, ay: float = 0.0,
                 length: float = 4.9, width: float = 1.9) -> None:
        self.id = actor_id
        self._tf = SimpleNamespace(location=SimpleNamespace(x=x, y=y, z=0.0),
                                   rotation=SimpleNamespace(yaw=yaw_deg))
        self._vel = SimpleNamespace(x=vx, y=vy, z=0.0)
        self._acc = SimpleNamespace(x=ax, y=ay, z=0.0)
        self.bounding_box = SimpleNamespace(
            extent=SimpleNamespace(x=0.5 * length, y=0.5 * width, z=0.7))

    def get_transform(self):
        return self._tf

    def get_velocity(self):
        return self._vel

    def get_acceleration(self):
        return self._acc

    def get_angular_velocity(self):
        return SimpleNamespace(x=0.0, y=0.0, z=math.degrees(self._yaw_rate))

    _yaw_rate = 0.0


def _session(vehicle: _FakeActor, npcs: list[_FakeActor] | None = None,
             collided: bool = False) -> SimpleNamespace:
    return SimpleNamespace(vehicle=vehicle, npcs=list(npcs or ()), collided=collided,
                           steer_angle_rad=lambda: 0.0, carla=CARLA, map=MAP)


def test_synthetic_poles_alternate_sides_every_spacing() -> None:
    poles = synthetic_poles(100.0, spacing=25.0, offset=4.0)
    assert poles == ((25.0, 4.0), (50.0, -4.0), (75.0, 4.0))
    assert all(abs(lat) == 4.0 for _, lat in synthetic_poles(500.0))
    assert synthetic_poles(20.0) == ()                   # shorter than one spacing
    with pytest.raises(ValueError):
        synthetic_poles(0.0)


def test_bumper_stations_use_the_runner_overhang() -> None:
    p = StackConfig().p                                 # wheelbase 2.8 m, length 4.7 m
    s_front, s_back = bumper_stations(10.0, p)
    assert s_front == pytest.approx(10.0 + 2.8 + 0.95)
    assert s_back == pytest.approx(10.0 - 0.95)


def test_actor_truth_projects_station_offset_speed_and_size() -> None:
    path = Path.from_curvature(lambda s: 0.0, 100.0)
    npc = _FakeActor(11, x=50.0, y=1.2, vx=4.0, vy=0.0, ax=-1.0, ay=0.0)
    a = actor_truth(path, npc)
    assert a.track_id == 11
    assert a.s_rear == pytest.approx(50.0 - 2.45)       # station of the rear bumper
    assert a.l == pytest.approx(1.2)                    # > 0 = right of the lane centre
    assert a.v == pytest.approx(4.0)                    # speed along the path tangent
    assert a.a == pytest.approx(-1.0)
    assert (a.length, a.width) == pytest.approx((4.9, 1.9))   # 2 * bounding_box.extent


def test_truth_gap_ignores_other_lanes_and_counts_an_overlap_as_zero() -> None:
    p = StackConfig().p
    path = Path.from_curvature(lambda s: 0.0, 200.0)
    ahead = actor_truth(path, _FakeActor(1, x=40.0, y=0.0))
    beside = actor_truth(path, _FakeActor(2, x=40.0, y=3.5))     # adjacent lane
    assert truth_gap((ahead, beside), s_front=20.0, s_back=17.0, ego_l=0.0, p=p) == \
        pytest.approx(40.0 - 2.45 - 20.0)
    overlapping = actor_truth(path, _FakeActor(3, x=25.0, y=0.0))
    assert truth_gap((overlapping,), s_front=24.0, s_back=21.0, ego_l=0.0, p=p) == 0.0
    assert truth_gap((), s_front=0.0, s_back=0.0, ego_l=0.0, p=p) == math.inf


def test_read_ego_returns_truth_and_the_measured_acceleration() -> None:
    ego = _FakeActor(0, x=3.0, y=-1.0, yaw_deg=90.0, vx=0.0, vy=6.0, ax=0.0, ay=2.0)
    tick = read_ego(_session(ego))
    assert tick.truth.psi == pytest.approx(math.pi / 2)
    assert tick.truth.v == pytest.approx(6.0)           # heading +y: the +y velocity is forward
    assert tick.a == pytest.approx(2.0)                 # world accel projected on the heading
    assert tick.delta == pytest.approx(0.0)             # the session reports the wheel angle
    assert longitudinal_accel(ego, 0.0) == pytest.approx(0.0)


class _Wp:
    """Waypoint stand-in with the lane queries spawn_npcs uses."""

    def __init__(self, x: float = 0.0, lane_id: int = -4, lane_type: str = "DRIVING",
                 left: _Wp | None = None, right: _Wp | None = None) -> None:
        self.road_id, self.lane_id, self.lane_type = 1, lane_id, lane_type
        self.left, self.right = left, right
        self.transform = SimpleNamespace(location=SimpleNamespace(x=x, y=0.0, z=0.0),
                                         rotation=SimpleNamespace(yaw=0.0))

    def next(self, distance: float) -> list[_Wp]:
        return [] if distance > 100.0 else [_Wp(self.transform.location.x + distance)]

    def get_left_lane(self):
        return self.left

    def get_right_lane(self):
        return self.right


def test_lane_at_keeps_only_same_direction_driving_lanes() -> None:
    ego = _Wp(0.0, lane_id=-4)
    ego.left = _Wp(-3.5, lane_id=-3)                    # same direction, driving
    ego.right = _Wp(3.5, lane_id=5)                     # opposite direction (positive id)
    assert _lane_at(ego, 0, CARLA) is ego
    assert _lane_at(ego, 1, CARLA) is ego.left
    assert _lane_at(ego, -1, CARLA) is None             # wrong direction: skipped
    ego.right = _Wp(3.5, lane_id=3, lane_type="SIDEWALK")
    assert _lane_at(ego, -1, CARLA) is None             # not a driving lane


def test_spawn_npcs_cycles_lanes_and_skips_unavailable_ones() -> None:
    ego = _Wp(0.0, lane_id=-4)
    ego.left = _Wp(-3.5, lane_id=-3)
    ego.right = None                                    # no right lane on this road
    spawned: list = []

    class _Sess:
        vehicle = _FakeActor()
        carla = CARLA
        map = SimpleNamespace(get_waypoint=lambda loc: ego)

        def spawn_npc(self, transform, speed=None):
            if transform.location.x > 100.0:            # a blocked spot further ahead
                return None
            actor = SimpleNamespace(id=len(spawned) + 1)
            spawned.append((actor.id, transform.location.x, speed))
            return actor

    ids = spawn_npcs(_Sess(), 3, speed=6.0)
    assert ids == (1, 2)                                # ego lane + left lane; right skipped
    # the left lane's own waypoint sits 3.5 m to the left, so its spawn is 3.5 m back in x
    assert [x for _, x, _ in spawned] == pytest.approx([30.0, 26.5])
    assert all(speed == 6.0 for _, _, speed in spawned)


def _stack_setup(path: Path, v_set: float = 8.0):
    sc = Scenario("carla-stack", lambda: path, v0=5.0, v_set=v_set, t_end=1.0,
                  poles=synthetic_poles(path.length))
    return stack_setup(sc, path), sc


def test_route_with_lead_in_starts_the_path_behind_the_ego() -> None:
    """A path that starts at the ego clamps the station for the first metres; start 5 m back."""
    start, behind = _Wp(5.0, lane_id=-4), _Wp(0.0, lane_id=-4)
    start.previous = lambda distance: [behind]
    assert route_with_lead_in(start, 5.0) is behind
    assert route_with_lead_in(start, 0.0) is start          # opted out
    start.previous = lambda distance: []                     # start of the lane
    assert route_with_lead_in(start, 5.0) is start


def test_standstill_band_removes_only_the_backwards_creep() -> None:
    """CARLA creeps backwards at standstill; the stack assumes a forward gear (AEB v >= 0)."""
    assert standstill_speed(-0.05) == 0.0
    assert standstill_speed(0.04) == 0.0
    assert standstill_speed(5.0) == pytest.approx(5.0)
    assert standstill_speed(-0.5) == pytest.approx(-0.5)     # a real reverse stays visible


def test_standby_driver_model_holds_the_start_speed_not_the_cruise_speed() -> None:
    """a_driver follows runner.py: gain * (v0 - v) with v0 the ego's start speed, so a run that
    never engages coasts to a stop instead of accelerating without a steering model."""
    cfg = StackConfig()
    path = Path.from_curvature(lambda s: 0.0, 100.0)
    sess = _session(_FakeActor(0, x=0.0, y=0.0, vx=4.0))
    world = CarlaWorld(sess, path, cfg.p, v0=0.0)
    ego = read_ego(sess)
    inp = make_lateral_input(plant_state_from_truth(ego.truth, ego.delta), path, cfg.p, 0.0)
    assert world.obs(0.0, 0, inp, ego).a_driver == pytest.approx(-2.0)   # 0.5 * (0 - 4)


def test_world_obs_is_consumable_by_stack_step() -> None:
    """The adapter's WorldObs must be consumable by stack_step (keyword-only fields)."""
    cfg = StackConfig()
    path = Path.from_curvature(lambda s: 0.0, 200.0)
    ego_actor = _FakeActor(0, x=0.0, y=0.0, vx=5.0)
    lead = _FakeActor(9, x=40.0, y=0.0, vx=4.0)
    sess = _session(ego_actor, [lead])
    world = CarlaWorld(sess, path, cfg.p, v0=0.0, poles=synthetic_poles(path.length))
    ego = read_ego(sess)
    inp = make_lateral_input(plant_state_from_truth(ego.truth, ego.delta), path, cfg.p, 0.0)
    obs = world.obs(0.05, 1, inp, ego)
    assert obs.signs == ()                              # no sign layer in the bridge
    assert obs.truth.rear.e_y == pytest.approx(0.0)     # on the centreline: CARLA truth
    assert obs.s_front > obs.s_back
    assert len(obs.actors) == 1 and obs.actors[0].track_id == 9
    assert truth_gap(obs.actors, obs.s_front, obs.s_back, obs.ego_l, cfg.p) == \
        pytest.approx(40.0 - 2.45 - obs.s_front)

    setup, _ = _stack_setup(path)
    rng, rng_loc = np.random.default_rng(0), np.random.default_rng((0, 7))
    mem = stack_init(setup, cfg, rng_loc, 0.0)
    out, new_mem = stack_step(obs, mem, setup, cfg, rng, rng_loc)
    assert out.cmd is not None                           # INIT still writes a brake command
    assert new_mem is not mem
    assert np.isfinite(out.loc.s)


def test_carla_obs_localization_est_sees_the_synthetic_landmarks() -> None:
    cfg = replace(StackConfig(), loc_mode="est")
    path = Path.from_curvature(lambda s: 0.0, 200.0)
    sess = _session(_FakeActor(0, x=0.0, y=0.0, vx=5.0))
    world = CarlaWorld(sess, path, cfg.p, v0=0.0, poles=synthetic_poles(path.length))
    ego = read_ego(sess)
    inp = make_lateral_input(plant_state_from_truth(ego.truth, ego.delta), path, cfg.p, 0.0)
    setup, _ = _stack_setup(path)
    rng, rng_loc = np.random.default_rng(0), np.random.default_rng((0, 7))
    mem = stack_init(setup, cfg, rng_loc, 0.0)
    out, _ = stack_step(world.obs(0.0, 0, inp, ego), mem, setup, cfg, rng, rng_loc)
    assert out.loc.n_lm >= 1                             # the first pole is 25 m ahead
    assert out.loc.var_s > 0.0                           # the EKF has a prior variance


def test_collision_flag_comes_from_the_carla_sensor_not_from_geometry() -> None:
    cfg = StackConfig()
    path = Path.from_curvature(lambda s: 0.0, 100.0)
    sess = _session(_FakeActor(0, x=0.0, y=0.0, vx=5.0), collided=True)
    world = CarlaWorld(sess, path, cfg.p)
    ego = read_ego(sess)
    inp = make_lateral_input(plant_state_from_truth(ego.truth, ego.delta), path, cfg.p, 0.0)
    assert world.obs(0.0, 0, inp, ego).collided is True


def test_lead_brake_takes_the_closest_npc_in_the_ego_lane_at_the_trigger() -> None:
    cfg = StackConfig()
    path = Path.from_curvature(lambda s: 0.0, 200.0)
    near = _FakeActor(1, x=35.0, y=0.0, vx=4.0)
    far = _FakeActor(2, x=80.0, y=0.0, vx=4.0)
    beside = _FakeActor(3, x=20.0, y=3.5, vx=4.0)        # closer, but in the next lane
    braked: list[int] = []

    class _Sess:
        vehicle = _FakeActor()
        npcs = [near, far, beside]
        collided = False
        carla = CARLA

        def brake_npc(self, actor, brake=1.0):
            braked.append(actor.id)

    world = CarlaWorld(_Sess(), path, cfg.p, npc=3, lead_brake_t=8.0)
    assert world.brake_lead(7.9, s_front=0.0, ego_l=0.0) is False
    assert braked == []
    assert world.brake_lead(8.0, s_front=0.0, ego_l=0.0) is True
    assert braked == [1]                                 # the ego-lane lead, not "beside"
    assert world.brake_lead(8.05, s_front=0.0, ego_l=0.0) is True
    assert braked == [1, 1]                              # held, never re-picked


# ------------------------------------------------------------------ vulnerable road users

def test_walker_truth_is_a_pedestrian_and_a_bicycle_stays_a_vehicle() -> None:
    """ObjectKind has no cyclist member: a CARLA bicycle is a carla.Vehicle -> VEHICLE."""
    path = Path.from_curvature(lambda s: 0.0, 100.0)
    walker = _FakeActor(21, x=20.0, y=2.0, vy=-1.3, length=0.6, width=0.7)
    walker.type_id = "walker.pedestrian.0001"
    a = actor_truth(path, walker)
    assert a.kind is ObjectKind.PEDESTRIAN
    assert (a.length, a.width) == pytest.approx((0.6, 0.7))    # 2 * bounding_box.extent
    assert a.s_rear == pytest.approx(20.0 - 0.3)               # rear edge of the footprint
    assert a.l == pytest.approx(2.0)                           # > 0 = right of the centre
    assert a.v == pytest.approx(0.0)      # crossing across the path: no along-path speed
    bike = _FakeActor(22, x=20.0, y=2.0, length=1.7, width=0.6)
    bike.type_id = "vehicle.gazelle.omafiets"
    assert actor_truth(path, bike).kind is ObjectKind.VEHICLE
    assert actor_truth(path, _FakeActor(23)).kind is ObjectKind.VEHICLE   # no type_id
    assert actor_kind(walker) is ObjectKind.PEDESTRIAN


def test_vru_speeds_are_the_proposed_test_values() -> None:
    assert vru_speed("pedestrian") == pytest.approx(5.0 / 3.6)     # 5 km/h
    assert vru_speed("cyclist") == pytest.approx(15.0 / 3.6)       # 15 km/h
    assert VRU_SPEED["pedestrian"] < VRU_SPEED["cyclist"]
    with pytest.raises(ValueError, match="kind"):
        vru_speed("none")


def test_vru_plan_meets_the_ego_at_the_crossing_point_after_ttc() -> None:
    """The station is v_set * ttc ahead; the crossing starts t_cross before the ego arrives."""
    l0 = vru_lateral_start(3.5)                          # 3.5 m lane: 1.75 + 1.5 = 3.25 m
    assert l0 == pytest.approx(3.25)
    plan = vru_plan(s_front=10.0, v_ego=13.9, ttc=4.0, l0=l0, u=vru_speed("pedestrian"))
    assert plan.s == pytest.approx(10.0 + 13.9 * 4.0)    # ego travel in ttc
    assert plan.t_cross == pytest.approx(l0 / (5.0 / 3.6))
    assert plan.u * plan.t_cross == pytest.approx(l0)    # constant-speed crossing
    with pytest.raises(ValueError):
        vru_plan(0.0, 0.0, 4.0, 3.25, 1.4)
    with pytest.raises(ValueError):
        vru_lateral_start(0.0)


def test_crossing_starts_only_when_the_ego_is_t_cross_seconds_away() -> None:
    """At t = 0 the ego is at rest, so a fixed t_start would put the VRU in the lane early."""
    plan = vru_plan(0.0, 4.0, 4.0, 3.25, vru_speed("pedestrian"))   # station 16 m ahead
    assert not crossing_due(plan, s_front=0.0, v_ego=0.0)           # standing ego: no
    assert not crossing_due(plan, s_front=0.0, v_ego=0.4)           # below the min speed
    assert not crossing_due(plan, s_front=0.0, v_ego=2.0)           # 8 s away > 2.34 s
    assert crossing_due(plan, s_front=16.0 - 2.0 * plan.t_cross, v_ego=2.0)
    assert not crossing_due(plan, s_front=20.0, v_ego=5.0)          # already past it


def test_vru_spawn_pose_is_beside_the_lane_and_crosses_toward_the_centre() -> None:
    path = Path.from_curvature(lambda s: 0.0, 200.0)     # straight along +x, yaw 0
    plan = vru_plan(0.0, 10.0, 4.0, 3.25, vru_speed("cyclist"))
    x, y, yaw, dx, dy = vru_spawn_pose(path, plan)
    assert (x, y) == pytest.approx((plan.s, 3.25))       # 3.25 m right of the centreline
    assert yaw == pytest.approx(-90.0)                   # facing the crossing direction
    assert (dx, dy) == pytest.approx((0.0, -1.0))        # toward the lane centre (left)


def test_a_pedestrian_in_path_is_an_aeb_target_of_the_shared_stack() -> None:
    """No VEHICLE-only filter may hide the walker: CarlaWorld.obs -> pipeline AEB."""
    cfg = StackConfig()
    path = Path.from_curvature(lambda s: 0.0, 200.0)
    ego_actor = _FakeActor(0, x=0.0, y=0.0, vx=13.9)
    walker = _FakeActor(31, x=15.0, y=0.2, length=0.6, width=0.7)
    walker.type_id = "walker.pedestrian.0001"
    sess = _session(ego_actor, [walker])
    world = CarlaWorld(sess, path, cfg.p, v0=0.0)
    ego = read_ego(sess)
    inp = make_lateral_input(plant_state_from_truth(ego.truth, ego.delta), path, cfg.p, 0.0)
    obs = world.obs(0.0, 0, inp, ego)
    assert obs.actors[0].kind is ObjectKind.PEDESTRIAN
    setup, _ = _stack_setup(path, v_set=13.9)
    rng, rng_loc = np.random.default_rng(0), np.random.default_rng((0, 7))
    mem = stack_init(setup, cfg, rng_loc, inp.rear.s)
    out, _ = stack_step(obs, mem, setup, cfg, rng, rng_loc)
    assert out.aeb.level.name != "OFF"


def test_vru_truth_projects_near_its_station_on_a_looping_route() -> None:
    """Without the planned station hint the first tick of a looping route snaps far away."""
    r, n = 20.0, 400
    poses = [(r * math.sin(a), r * (1.0 - math.cos(a)), math.degrees(a))
             for a in np.linspace(0.0, 2.2 * math.pi, n)]
    poses.append((0.02, -0.005, 0.0))                      # the route passes back within 1 cm
    path = path_from_poses(poses)
    npc = _FakeActor(41, x=0.02, y=0.005, length=0.0, width=0.0)
    assert actor_truth(path, npc).s_rear > 100.0           # global projection snaps away
    assert abs(actor_truth(path, npc, s_hint=0.0).s_rear) < 5.0   # the hint keeps it at home


def test_route_signs_keep_only_valid_limits_on_the_route() -> None:
    from adas.carla_bridge.world import route_signs

    def mark(x: float, y: float, value: float, unit: str) -> SimpleNamespace:
        wp = SimpleNamespace(transform=SimpleNamespace(location=SimpleNamespace(x=x, y=y)))
        return SimpleNamespace(id="m", value=value, unit=unit, waypoint=wp)

    marks = [mark(60.0, 0.1, 60.0, "km/h"), mark(20.0, 0.0, 30.0, "mph"),
             mark(30.0, 9.0, 30.0, "km/h"), mark(40.0, 0.0, -1.0, "km/h")]
    start = SimpleNamespace(get_landmarks_of_type=lambda d, kind, stop: marks)
    signs = route_signs(Path.from_curvature(lambda s: 0.0, 100.0), start, 100.0)
    assert [(s.s, round(s.speed_limit, 2)) for s in signs] == [(20.0, 13.41), (60.0, 16.67)]


def test_obs_reports_solid_lines_from_the_lane_change_permission() -> None:
    path = Path.from_curvature(lambda s: 0.0, 100.0)
    world = CarlaWorld(_session(_FakeActor(0)), path, StackConfig().p)
    assert world._solid_lines() == (False, True)


# ------------------------------------------------------------------ one vehicle, one lap
_R_LAP = 100.0
_LAP = 2.0 * math.pi * _R_LAP


def _two_lap_path() -> Path:
    return Path.from_curvature(lambda s: 1.0 / _R_LAP, 2.0 * _LAP)


def _actor_at(path: Path, s: float, actor_id: int = 5) -> _FakeActor:
    pt = path.point_at(s)
    return _FakeActor(actor_id, x=pt.x, y=pt.y, yaw_deg=math.degrees(pt.psi),
                      length=0.0, width=1.9)


@pytest.mark.parametrize("s_ego", [100.0, 100.0 + _LAP])
def test_actor_truth_with_ego_station_picks_the_ego_lap(s_ego: float) -> None:
    path = _two_lap_path()
    ahead = actor_truth(path, _actor_at(path, s_ego + 20.0), s_ego=s_ego)
    behind = actor_truth(path, _actor_at(path, s_ego - 20.0), s_ego=s_ego)
    assert ahead.s_rear == pytest.approx(s_ego + 20.0, abs=0.5)
    assert behind.s_rear == pytest.approx(s_ego - 20.0, abs=0.5)


def test_world_obs_and_pick_lead_see_the_near_vehicle_on_lap_two() -> None:
    cfg = StackConfig()
    path = _two_lap_path()
    s_ego = 100.0 + _LAP
    near = _actor_at(path, s_ego + 20.0)
    ego = _FakeActor(0, **{k: v for k, v in zip("xy", (path.point_at(s_ego).x,
                                                       path.point_at(s_ego).y))})
    sess = _session(ego, [near])
    sess.brake_npc = lambda actor, brake=1.0: None
    world = CarlaWorld(sess, path, cfg.p)
    inp = make_lateral_input(plant_state_from_truth(read_ego(sess).truth, 0.0), path, cfg.p,
                             s_ego)
    gap = world.obs(0.0, 0, inp, read_ego(sess)).actors[0].s_rear - inp.rear.s
    assert gap == pytest.approx(20.0, abs=1.0)
    s_front = bumper_stations(s_ego, cfg.p)[0]
    assert world._pick_lead(s_front, 0.0) is near


def test_route_signs_put_one_sign_on_every_lap() -> None:
    from adas.carla_bridge.world import route_signs
    path = _two_lap_path()
    pt = path.point_at(50.0)
    wp = SimpleNamespace(transform=SimpleNamespace(location=SimpleNamespace(x=pt.x, y=pt.y)))
    mark = SimpleNamespace(id="m", value=50.0, unit="km/h", waypoint=wp)
    start = SimpleNamespace(get_landmarks_of_type=lambda d, kind, stop: [mark])
    signs = route_signs(path, start, path.length)
    assert [round(s.s) for s in signs] == [50, round(50.0 + _LAP)]


# ------------------------------------------------------------------ traffic lights
class _LightWp:
    """Fake carla.Waypoint on a path: next() walks the path, landmarks are (id, station, offset)."""

    def __init__(self, path: Path, s: float, marks: list) -> None:
        pt = path.point_at(s)
        self.path, self.s, self.marks = path, s, marks
        self.transform = SimpleNamespace(
            location=SimpleNamespace(x=pt.x, y=pt.y),
            rotation=SimpleNamespace(yaw=math.degrees(pt.psi)))

    def next(self, step: float) -> list:
        return [_LightWp(self.path, self.s + step, self.marks)] if self.s + step <= self.path.length else []

    def get_landmarks_of_type(self, look: float, kind: str, stop: bool) -> list:
        assert kind == "1000001"
        out = []
        for lid, s_m, off in self.marks:
            pt = self.path.point_at(s_m)
            loc = SimpleNamespace(x=pt.x - off * math.sin(pt.psi), y=pt.y + off * math.cos(pt.psi))
            if 0.0 <= s_m - self.s <= look:
                out.append(SimpleNamespace(id=lid, distance=s_m - self.s,
                                           waypoint=SimpleNamespace(
                                               transform=SimpleNamespace(location=loc))))
        return out


def test_route_lights_merge_duplicates_drop_other_branches_and_keep_both_laps() -> None:
    from adas.carla_bridge.lights import route_lights
    path = _two_lap_path()
    marks = [("727", 50.0, 0.0), ("727", 54.0, 0.0), ("731", 160.0, 0.0), ("9", 80.0, 9.0)]
    marks += [(lid, s + _LAP, off) for lid, s, off in marks]
    found = route_lights(path, _LightWp(path, 0.0, marks), 20.0, 40.0)
    assert [(lid, round(s)) for lid, s in found] == [
        ("727", 50), ("731", 160), ("727", round(50 + _LAP)), ("731", round(160 + _LAP))]


class _Light:
    def __init__(self, lid: str, state: str) -> None:
        self.lid, self.state = lid, SimpleNamespace(name=state)

    def get_opendrive_id(self) -> str:
        return self.lid

    def get_state(self):
        return self.state


def test_light_states_map_ids_and_report_unknown_for_a_missing_light() -> None:
    from adas.carla_bridge.lights import light_states
    from adas.planning.signals import LightColor
    world = SimpleNamespace(get_actors=lambda: SimpleNamespace(
        filter=lambda pat: [_Light("727", "Red"), _Light("731", "Green")]))
    lights = (("731", 10.0), ("727", 50.0), ("5", 70.0), ("731", 160.0), ("727", 900.0))
    got = light_states(world, lights, 20.0, 150.0)
    assert [(o.light_id, o.s_stop, o.color) for o in got] == [
        ("727", 50.0, LightColor.RED), ("5", 70.0, LightColor.UNKNOWN),
        ("731", 160.0, LightColor.GREEN)]


def test_world_obs_carries_the_light_states() -> None:
    path = Path.from_curvature(lambda s: 0.0, 300.0)
    sess = _session(_FakeActor(0))
    sess.world = SimpleNamespace(get_actors=lambda: SimpleNamespace(
        filter=lambda pat: [_Light("7", "Yellow")]))
    world = CarlaWorld(sess, path, StackConfig().p, lights=(("7", 60.0),))
    ego = read_ego(sess)
    inp = make_lateral_input(plant_state_from_truth(ego.truth, 0.0), path, StackConfig().p, 0.0)
    assert [o.light_id for o in world.obs(0.0, 0, inp, ego).signals] == ["7"]


class _JunctionWp:
    """Fake lane with a junction at s 100-110: a 20 m step skips it and then prefers the turn."""

    def __init__(self, path: Path, s: float, road: int, turn: bool = False) -> None:
        self.path, self.s, self.road_id, self.lane_id, self.turn = path, s, road, 1, turn
        pt = path.point_at(min(s, 100.0)) if turn else path.point_at(s)
        y = (s - 100.0) if turn else pt.y
        yaw = 90.0 if turn else 0.0
        self.transform = SimpleNamespace(location=SimpleNamespace(x=pt.x, y=y),
                                         rotation=SimpleNamespace(yaw=yaw))

    def next(self, d: float) -> list:
        ns, p = self.s + d, self.path
        if self.turn:
            return [_JunctionWp(p, ns, self.road_id, True)]
        if self.road_id == 1 and ns <= 100.0:
            return [_JunctionWp(p, ns, 1)]
        if self.road_id == 1 and d < 10.0:
            return [_JunctionWp(p, ns, 99), _JunctionWp(p, ns, 98, True)]
        if self.road_id == 99 and ns <= 110.0:
            return [_JunctionWp(p, ns, 99)]
        if self.road_id in (1, 99):               # past the junction: turn road (same id) vs ahead
            return [_JunctionWp(p, ns, 1, True), _JunctionWp(p, ns, 8)]
        return [_JunctionWp(p, ns, 8)] if ns <= p.length else []

    def get_landmarks_of_type(self, look: float, kind: str, stop: bool) -> list:
        if self.turn or not 0.0 <= 150.0 - self.s <= look:
            return []
        loc = SimpleNamespace(x=150.0, y=0.0)
        return [SimpleNamespace(id="L", distance=150.0 - self.s,
                                waypoint=SimpleNamespace(transform=SimpleNamespace(location=loc)))]


def test_route_lights_walk_the_path_step_so_a_junction_takes_the_same_branch() -> None:
    from adas.carla_bridge.lights import route_lights
    path = Path.from_curvature(lambda s: 0.0, 300.0)
    assert route_lights(path, _JunctionWp(path, 0.0, 1), 20.0, 40.0, 1.0) == (("L", 150.0),)
    assert route_lights(path, _JunctionWp(path, 0.0, 1), 20.0, 40.0, 20.0) == ()   # the old walk


def test_world_obs_uses_the_configured_light_look_ahead() -> None:
    path = Path.from_curvature(lambda s: 0.0, 300.0)
    sess = _session(_FakeActor(0))
    sess.world = SimpleNamespace(get_actors=lambda: SimpleNamespace(
        filter=lambda pat: [_Light("7", "Red")]))
    ego = read_ego(sess)
    inp = make_lateral_input(plant_state_from_truth(ego.truth, 0.0), path, StackConfig().p, 0.0)
    for look, expect in ((30.0, []), (120.0, ["7"])):
        world = CarlaWorld(sess, path, StackConfig().p, lights=(("7", 100.0),), d_look=look)
        assert [o.light_id for o in world.obs(0.0, 0, inp, ego).signals] == expect


def test_light_states_keep_a_light_just_crossed_for_the_ran_red_check() -> None:
    from adas.carla_bridge.lights import light_states
    from adas.planning.signals import LightColor
    world = SimpleNamespace(get_actors=lambda: SimpleNamespace(
        filter=lambda pat: [_Light("7", "Red")]))
    got = light_states(world, (("7", 50.0),), 50.5, 80.0)
    assert [(o.light_id, o.color) for o in got] == [("7", LightColor.RED)]


# ---------------- camera light colour (Task 3b) ----------------
def _red_lamp_image() -> "np.ndarray":
    import numpy as np
    img = np.full((720, 1280, 3), 120, np.uint8)
    img[:] = (90, 120, 160)                           # sky
    img[320:400, 624:656] = 15                        # housing = the projected head box
    img[326:346, 632:648] = (255, 30, 30)             # top lamp = red
    return img


class _Rig:
    def __init__(self, image) -> None:
        self.image, self.asked = image, []

    def take(self, frame):
        self.asked.append(frame)
        if self.image is None:
            return None
        return SimpleNamespace(rgb=self.image, cam_to_world=self.c2w)


def _box(x, y, z, yaw=0.0, ext=(0.15, 0.15, 0.4)):
    return SimpleNamespace(location=SimpleNamespace(x=x, y=y, z=z),
                           extent=SimpleNamespace(x=ext[0], y=ext[1], z=ext[2]),
                           rotation=SimpleNamespace(pitch=0.0, yaw=yaw, roll=0.0))


def test_boxes_to_corners_rotates_about_the_centre() -> None:
    import numpy as np
    from adas.carla_bridge.lights import boxes_to_corners
    c = boxes_to_corners(_box(10.0, 5.0, 4.0, yaw=90.0, ext=(1.0, 0.5, 0.25)))
    assert c.shape == (8, 3) and np.allclose(c.mean(axis=0), (10.0, 5.0, 4.0))
    assert np.isclose(np.ptp(c[:, 0]), 1.0) and np.isclose(np.ptp(c[:, 1]), 2.0)   # x,y swapped
    assert np.isclose(np.ptp(c[:, 2]), 0.5)


def _light_eye(image, boxes, actor_at=(8.0, 0.0, 4.0), fov=90.0):
    import numpy as np
    from adas.carla_bridge.lights import LightEye
    rig = _Rig(image)
    rig.c2w = np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 4.0], [0, 0, 0, 1]])
    actor = SimpleNamespace(
        get_opendrive_id=lambda: "7", get_light_boxes=lambda: boxes,
        get_location=lambda: SimpleNamespace(x=actor_at[0], y=actor_at[1], z=actor_at[2]))
    world = SimpleNamespace(get_actors=lambda: SimpleNamespace(filter=lambda pat: [actor]))
    return LightEye(rig, world, fov), rig


def test_light_eye_reads_the_colour_and_keeps_it_out_of_the_observation() -> None:
    from adas.planning.signals import LightColor, SignalObs
    sig = (SignalObs("7", 8.0, LightColor.GREEN),)
    eye, rig = _light_eye(_red_lamp_image(), [_box(8.0, 0.0, 4.0, 0.0, (0.15, 0.2, 0.5))])
    eye.look(5, sig, 0.0, 80.0)
    assert rig.asked == [5] and eye.errors == 0
    assert eye.trace[0][0] == "RED" and eye.trace[0][1] > 0.5 and sig[0].color is LightColor.GREEN


def test_light_eye_logs_empty_without_a_light_and_unknown_without_an_image() -> None:
    import math
    from adas.planning.signals import LightColor, SignalObs
    eye, _ = _light_eye(None, [_box(8.0, 0.0, 4.0)])
    eye.look(5, (), 0.0, 80.0)
    eye.look(None, (SignalObs("7", 8.0, LightColor.RED),), 0.0, 80.0)
    eye.look(6, (SignalObs("7", 8.0, LightColor.RED),), 0.0, 80.0)
    assert eye.trace[0][0] == "" and math.isnan(eye.trace[0][1])
    assert [t[0] for t in eye.trace[1:]] == ["UNKNOWN", "UNKNOWN"] and eye.errors == 0


def test_light_eye_counts_an_exception_and_goes_on() -> None:
    from adas.planning.signals import LightColor, SignalObs
    eye, _ = _light_eye(_red_lamp_image(), [_box(900.0, 0.0, 4.0)])   # box far from its actor
    eye.look(5, (SignalObs("7", 8.0, LightColor.RED),), 0.0, 80.0)
    assert eye.errors == 1 and "far" in eye.last_error and eye.trace[0][0] == "UNKNOWN"


def test_summary_reports_light_agreement_and_counts() -> None:
    import numpy as np
    from adas.carla_bridge.run_carla import summary
    cols = {"e_y": np.zeros(4), "sig_color": np.array(["RED", "RED", "GREEN", ""], dtype=object),
            "cam_sig_color": np.array(["RED", "UNKNOWN", "RED", ""], dtype=object),
            "cam_light_errors": np.array([2.0])}
    text = summary(cols)
    assert "light cam: agree 50%" in text and "2 ticks compared" in text
    assert "1 UNKNOWN" in text and "2 errors" in text
