"""CARLA bridge: pure conversions without a server, a fake-CARLA session, and one live test.

The conversion tests build CARLA-shaped objects (a transform with location/yaw and a waypoint
chain with next(ds)) so the conversion layer is exercised without the carla wheel. The session
tests inject a fake `carla` module to cover the failure paths that need no server (blocked spawn
after sync mode was applied, destroy() raising, double close, a body exception). The mocked-run
tests replace CarlaSession so the early-end bookkeeping and the logged schema are checked without
a server. The integration test runs 5 s on Town04_Opt and is skipped unless CARLA_HOST is set
and the port answers. [SIM-CARLA, not validated]
"""
from __future__ import annotations

import math
import os
import socket
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from adas.carla_bridge import run_carla
from adas.carla_bridge.bridge import (
    AccelMapConfig,
    CarlaSession,
    EgoTruth,
    accel_to_pedals,
    branch_choice,
    control_from_command,
    delta_to_steer,
    effective_max_steer_deg,
    offset_pose,
    path_along_lane,
    path_from_carla_waypoints,
    path_from_poses,
    pick_spawn_point,
    plant_state_from_truth,
    route_label,
    route_start_waypoint,
    truth_from_carla,
    yaw_deg_to_psi,
)
from adas.carla_bridge.run_carla import COLUMNS, LoopConfig, run, summary, write_rerun, write_run
from adas.carla_bridge.world import (VruRig, crossing_due, vru_lateral_start, vru_plan,
                                     vru_speed)
from adas.control.common import make_lateral_input
from adas.road.path import Path
from adas.supervisor.statechart import SupState

R_ARC = 40.0


def _fake_waypoint(x: float, y: float, yaw_deg: float) -> SimpleNamespace:
    """CARLA Waypoint shape used by the bridge (only .transform is read)."""
    return SimpleNamespace(transform=SimpleNamespace(
        location=SimpleNamespace(x=x, y=y, z=0.0),
        rotation=SimpleNamespace(pitch=0.0, yaw=yaw_deg, roll=0.0)))


def _arc_waypoints(radius: float = R_ARC, n: int = 40,
                   total_angle: float = math.pi / 2) -> list[SimpleNamespace]:
    """Right-turn arc: start at the origin heading +x, centre at (0, +radius)."""
    return [_fake_waypoint(radius * math.sin(a), radius * (1.0 - math.cos(a)), math.degrees(a))
            for a in np.linspace(0.0, total_angle, n + 1)]


def test_yaw_maps_to_psi_without_sign_flip() -> None:
    # CARLA is Z-up left-handed: +yaw turns +x toward +y (right), the adas psi sense.
    assert yaw_deg_to_psi(0.0) == pytest.approx(0.0)
    assert yaw_deg_to_psi(90.0) == pytest.approx(math.pi / 2)
    assert yaw_deg_to_psi(-90.0) == pytest.approx(-math.pi / 2)
    assert yaw_deg_to_psi(450.0) == pytest.approx(math.pi / 2)


def test_truth_decomposes_world_velocity_in_body_frame() -> None:
    t = truth_from_carla(SimpleNamespace(x=1.0, y=2.0), 0.0,
                         SimpleNamespace(x=3.0, y=4.0), SimpleNamespace(z=90.0))
    assert (t.x, t.y, t.psi) == pytest.approx((1.0, 2.0, 0.0))
    assert t.v == pytest.approx(3.0)      # forward component
    assert t.v_y == pytest.approx(4.0)    # > 0 = to the right
    assert t.r == pytest.approx(math.pi / 2)          # deg/s -> rad/s
    t90 = truth_from_carla(SimpleNamespace(x=0.0, y=0.0), 90.0,
                           SimpleNamespace(x=3.0, y=4.0), SimpleNamespace(z=0.0))
    assert t90.v == pytest.approx(4.0)    # heading +y, so +y velocity is forward
    assert t90.v_y == pytest.approx(-3.0)  # and +x velocity is now to the LEFT


def test_plant_state_from_truth_carries_pose_and_rates() -> None:
    s = plant_state_from_truth(EgoTruth(1.0, 2.0, 0.1, 5.0, 0.2, 0.3), delta=0.05, a=1.0)
    assert (s.x, s.y, s.psi, s.v, s.v_y, s.r, s.delta, s.a) == pytest.approx(
        (1.0, 2.0, 0.1, 5.0, 0.2, 0.3, 0.05, 1.0))


def test_delta_to_steer_normalises_to_wheel_limit_and_clips() -> None:
    assert delta_to_steer(math.radians(17.5), 35.0) == pytest.approx(0.5)
    assert delta_to_steer(math.radians(17.5), 70.0) == pytest.approx(0.25)
    assert delta_to_steer(math.radians(-35.0), 35.0) == pytest.approx(-1.0)
    assert delta_to_steer(1.0, 35.0) == pytest.approx(1.0)      # clipped
    assert delta_to_steer(-1.0, 35.0) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        delta_to_steer(0.1, 0.0)


def test_steer_command_compensates_the_measured_speed_ratio() -> None:
    # server probe: steer 0.2 at 50 km/h gave (10.00 + 10.27) / 2 deg on the MKZ
    eff = effective_max_steer_deg(70.0, 50 / 3.6)
    assert delta_to_steer(math.radians(10.135), eff) == pytest.approx(0.2, abs=0.001)
    assert effective_max_steer_deg(70.0, 0.0) > eff > effective_max_steer_deg(70.0, 40.0) > 0.0


def test_accel_to_throttle_and_brake() -> None:
    cfg = AccelMapConfig()
    assert accel_to_pedals(0.0, cfg) == (pytest.approx(0.0), pytest.approx(0.0))
    assert accel_to_pedals(1.5, cfg) == (pytest.approx(0.5), pytest.approx(0.0))
    assert accel_to_pedals(-0.5 * cfg.a_brake_max, cfg) == (pytest.approx(0.0),
                                                           pytest.approx(0.5))
    assert accel_to_pedals(100.0, cfg) == (pytest.approx(1.0), pytest.approx(0.0))   # clipped
    assert accel_to_pedals(-100.0, cfg) == (pytest.approx(0.0), pytest.approx(1.0))
    ctrl = control_from_command(math.radians(-17.5), -2.0, 35.0, cfg, hand_brake=True)
    assert ctrl.steer == pytest.approx(-0.5)
    assert ctrl.throttle == pytest.approx(0.0)
    assert ctrl.brake == pytest.approx(2.0 / cfg.a_brake_max)
    assert ctrl.hand_brake is True


def test_waypoints_on_an_arc_become_an_exact_path() -> None:
    path = path_from_carla_waypoints(_arc_waypoints())
    assert path.length == pytest.approx(R_ARC * math.pi / 2, rel=1e-3)
    assert path.kappa_at(path.length / 2) == pytest.approx(1.0 / R_ARC, rel=1e-3)
    f = path.project(R_ARC * math.sin(0.5), R_ARC * (1.0 - math.cos(0.5)), 0.5)
    assert f.s == pytest.approx(R_ARC * 0.5, rel=1e-3)
    assert f.e_y == pytest.approx(0.0, abs=1e-3)
    # 1.5 m to the right of the arc centreline -> e_y = +1.5 (right-positive)
    p = path.point_at(path.length / 2)
    off = 1.5
    f_off = path.project(p.x - off * math.sin(p.psi), p.y + off * math.cos(p.psi), p.psi)
    assert f_off.e_y == pytest.approx(off, abs=5e-3)
    assert f_off.e_psi == pytest.approx(0.0, abs=1e-6)


def test_left_turn_arc_has_negative_curvature_and_right_positive_offset() -> None:
    """Review gap: a LEFT turn must come out with kappa < 0 and e_y > 0 to the right."""
    left = [_fake_waypoint(-R_ARC * math.sin(a), R_ARC * (1.0 - math.cos(a)), -math.degrees(a))
            for a in np.linspace(0.0, math.pi / 2, 41)]
    path = path_from_carla_waypoints(left)
    assert path.kappa_at(path.length / 2) == pytest.approx(-1.0 / R_ARC, rel=1e-3)
    p = path.point_at(path.length / 3)          # 1 m to the right of a left-hand arc
    f = path.project(p.x - 1.0 * math.sin(p.psi), p.y + 1.0 * math.cos(p.psi), p.psi)
    assert f.e_y == pytest.approx(1.0, abs=5e-3)
    assert f.e_psi == pytest.approx(0.0, abs=1e-6)


def test_heading_unwraps_across_the_yaw_wrap() -> None:
    """Review gap: yaw 179 -> -179 is +2 deg of turn, not -358 deg."""
    poses = [(0.0, 0.0, 170.0), (1.0, 0.1, 179.0), (2.0, 0.4, -179.0), (3.0, 0.9, -170.0)]
    path = path_from_poses(poses)
    assert path.kappa_at(path.length / 2) > 0.0                 # a right turn throughout
    assert np.all(np.abs(np.diff(path.psi)) < math.radians(15.0))
    assert path.psi[-1] == pytest.approx(math.radians(190.0), abs=1e-6)


def test_path_from_poses_rejects_degenerate_input() -> None:
    with pytest.raises(ValueError):
        path_from_poses([(0.0, 0.0, 0.0)])
    with pytest.raises(ValueError):
        path_from_poses([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])


def test_offset_pose_moves_along_the_right_normal_and_keeps_heading() -> None:
    # psi = 0: right is +y, so e_y0 = +0.5 puts the ego 0.5 m right of the centre.
    assert offset_pose(0.0, 0.0, 0.0, 0.5) == pytest.approx((0.0, 0.5, 0.0))
    assert offset_pose(0.0, 0.0, 0.0, -0.5) == pytest.approx((0.0, -0.5, 0.0))
    # psi = +90 deg (heading +y): right is -x.
    assert offset_pose(10.0, -2.0, math.pi / 2, 0.5) == pytest.approx((9.5, -2.0, math.pi / 2))
    # psi = 180 deg: right is -y, so a LEFT offset (-0.5) moves +y.
    assert offset_pose(3.0, 4.0, math.pi, -0.5) == pytest.approx((3.0, 4.5, math.pi))
    # the shift is perpendicular to the heading and exactly |e_y0| long for an arbitrary heading
    psi, e = 0.7, 1.2
    x, y, _ = offset_pose(1.0, -4.0, psi, e)
    assert math.hypot(x - 1.0, y + 4.0) == pytest.approx(abs(e))
    assert (x - 1.0) * math.cos(psi) + (y + 4.0) * math.sin(psi) == pytest.approx(0.0, abs=1e-12)


def test_pick_spawn_point_is_exact_and_fails_loudly() -> None:
    points = ["p0", "p1", "p2"]
    assert pick_spawn_point(points, 0) == "p0"
    assert pick_spawn_point(points, 2) == "p2"
    # silently falling back to another point would change the route under test
    with pytest.raises(ValueError):
        pick_spawn_point(points, 3)
    with pytest.raises(ValueError):
        pick_spawn_point(points, -1)


def test_route_start_lane_comes_from_the_spawn_pose_not_the_live_pose() -> None:
    """Town10HD spawn 0 is inside a junction: 5 cm of pose noise changes the nearest lane,
    so the reference lane must be queried at the map spawn point only."""
    class _Map:
        def get_waypoint(self, location):
            return "lane296" if location.x == 0.0 else "lane255"

    class _Tf:
        location = SimpleNamespace(x=0.0, y=0.0, z=0.0)

    assert route_start_waypoint(_Map(), _Tf()) == "lane296"
    # the live pose after settling would have moved: querying it would return the other lane
    assert _Map().get_waypoint(SimpleNamespace(x=0.05, y=0.05, z=0.0)) == "lane255"


def test_route_label_names_the_start_road_lane_and_junction() -> None:
    """Review M4: the chosen route must be logged, including a junction start."""
    wp = SimpleNamespace(road_id=296, lane_id=-3, is_junction=True)
    assert route_label(wp) == "road296/lane-3/junction"
    assert route_label(SimpleNamespace(road_id=45, lane_id=2, is_junction=False)) == \
        "road45/lane2"


def test_branch_choice_prefers_the_lane_continuation_then_straight_on() -> None:
    """Review M4: nxt[0] is arbitrary at a junction; the rule must be explicit."""
    prev = _fake_waypoint(0.0, 0.0, 0.0)
    prev.road_id, prev.lane_id = 10, 1
    turn = _fake_waypoint(1.0, -1.0, 45.0)              # a left turn, 45 deg off
    turn.road_id, turn.lane_id = 11, 1
    straight = _fake_waypoint(1.0, 0.0, 2.0)            # the lane continuation
    straight.road_id, straight.lane_id = 10, 1
    assert branch_choice([turn, straight], prev) is straight
    # same road/lane unavailable: the straightest candidate wins, not the first one
    other = _fake_waypoint(1.0, 1.0, 60.0)
    other.road_id, other.lane_id = 12, 1
    assert branch_choice([other, straight], prev) is straight


class _ChainWaypoint:
    """Minimal Waypoint.next stand-in: a straight chain that ends after `n` steps."""

    def __init__(self, index: int, n: int) -> None:
        self.index, self.n = index, n
        self.road_id, self.lane_id, self.is_junction = 10, 1, False
        self.lane_width = 3.5
        self.lane_change = "NONE"
        self.transform = SimpleNamespace(
            location=SimpleNamespace(x=2.0 * index, y=0.0, z=0.0),
            rotation=SimpleNamespace(pitch=0.0, yaw=0.0, roll=0.0))

    def next(self, distance: float) -> list[_ChainWaypoint]:
        return [] if self.index + 1 > self.n else [_ChainWaypoint(self.index + 1, self.n)]


def test_path_along_lane_walks_next_and_stops_at_the_lane_end() -> None:
    path = path_along_lane(_ChainWaypoint(0, n=5), length=100.0, ds=2.0)
    assert path.length == pytest.approx(10.0)          # 5 chain steps of 2 m
    assert path.kappa_at(5.0) == pytest.approx(0.0)


def test_first_projection_at_the_route_start_does_not_snap_to_the_far_end() -> None:
    """Regression for the run_carla s_hint = 0.0 fix: on a looping route the GLOBAL nearest
    point is the far end (Town10: s0 = 781 m); the first projection must stay at the start."""
    r, n = 20.0, 400
    poses = [(r * math.sin(a), r * (1.0 - math.cos(a)), math.degrees(a))
             for a in np.linspace(0.0, 2.2 * math.pi, n)]
    poses.append((0.02, -0.005, 0.0))                  # the route passes back within 1 cm
    path = path_from_poses(poses)
    ego = (0.02, 0.005)                                # a few cm off the start node
    assert path.project(*ego, 0.0).s > 100.0           # a global projection snaps away
    assert path.project(*ego, 0.0, s_hint=0.0).s < 5.0


def test_log_row_writer_fills_the_runner_columns() -> None:
    """The CARLA log reuses the runner's row writer, so a_y = v r and the pose are the truth."""
    from adas.core.types import LatSource
    from adas.sim.runner import RunLog, _log_tick

    p = run_carla.LoopConfig().stack.p
    path = Path.from_curvature(lambda s: 0.0, 100.0)
    truth = EgoTruth(x=2.0, y=0.4, psi=0.1, v=10.0, v_y=0.0, r=0.2)
    inp = make_lateral_input(plant_state_from_truth(truth), path, p)
    log = RunLog("t", 0, 0.05)
    out = SimpleNamespace(
        state=SupState.ENGAGED, state_pre=SupState.ENGAGED, transition=None,
        cmd=SimpleNamespace(delta=0.07, accel=1.5), lat_src=LatSource.MPC, lon_src="SPEED",
        aeb=SimpleNamespace(level=SimpleNamespace(name="NONE"), accel=None, fcw=False),
        acc=SimpleNamespace(mode=SimpleNamespace(value="OFF")),
        ldw=SimpleNamespace(state=SimpleNamespace(value="OFF"), tlc=math.inf),
        health=SimpleNamespace(lane_age=0.0, reasons=()), v_target=8.0, v_limit=None,
        lane=None, wall=0.001, behavior=None, e_y_ref=0.0, indicator="NONE",
        loc=SimpleNamespace(s=1.0, var_s=0.0, trusted=True, health=None, nis=math.nan,
                            n_lm=0, lm_obs=(), v_m=math.nan, r_m=math.nan, e_y=0.0))
    _log_tick(log, SimpleNamespace(t=0.05, truth=inp, v=10.0, pose=(2.0, 0.4, 0.1),
                                   ego_l=inp.rear.e_y, v_y_rear=0.0), out,
              plant_state_from_truth(truth, 0.07, 1.5), (), 1, math.inf, False)
    assert log.col("a_y") == pytest.approx(10.0 * 0.2)
    assert log.col("delta") == pytest.approx(0.07)
    assert str(np.asarray(log.rows["state"])[0]) == "ENGAGED"


# ------------------------------------------------------------------ fake CARLA session

class _FakeSettings:
    """The WorldSettings fields CarlaSession copies verbatim."""

    def __init__(self, synchronous_mode: bool = False) -> None:
        self.synchronous_mode = synchronous_mode
        self.no_rendering_mode = False
        self.fixed_delta_seconds = None
        self.max_culling_distance = 0.0
        self.deterministic_ragdolls = False
        self.tile_stream_distance = 0.0
        self.actor_active_distance = 0.0
        self.spectator_as_ego = True
        self.adjust_signs_height_to_ground = False
        self.deterministic_collisions = False


class _FakeWorldSettings:
    def __init__(self, **kw) -> None:
        self.__dict__.update(kw)


class _FakeActor:
    """Ego / NPC / sensor stand-in: only the calls CarlaSession makes."""
    next_id = 100

    def __init__(self, type_id: str = "vehicle.lincoln.mkz", steer_deg: float = 70.0,
                 destroy_raises: bool = False, is_sensor: bool = False) -> None:
        _FakeActor.next_id += 1
        self.id = _FakeActor.next_id
        self.type_id = type_id
        self.destroyed = False
        self.destroy_raises = destroy_raises
        self.is_sensor = is_sensor
        self.steer_deg = steer_deg
        self.autopilot = None
        self.control = None
        self.steer_calls = 0
        self.velocity = None
        self.spawn_transform = None
        self.actor_origin = SimpleNamespace(x=0.0, y=0.0)   # actor_truth reads this pose
        self.bounding_box = SimpleNamespace(extent=SimpleNamespace(x=0.5, y=0.5, z=0.9))

    def get_transform(self):
        return SimpleNamespace(location=SimpleNamespace(x=self.actor_origin.x,
                                                        y=self.actor_origin.y, z=0.0),
                               rotation=SimpleNamespace(yaw=0.0))

    def get_velocity(self):
        return SimpleNamespace(x=0.0, y=0.0, z=0.0)

    def get_acceleration(self):
        return SimpleNamespace(x=0.0, y=0.0, z=0.0)

    def destroy(self) -> None:
        if self.destroy_raises:
            raise RuntimeError("destroy failed")
        self.destroyed = True

    def get_physics_control(self):
        # Review M5: the front wheels are NOT index 0 on this fake build.
        return SimpleNamespace(wheels=[SimpleNamespace(max_steer_angle=0.0),
                                       SimpleNamespace(max_steer_angle=self.steer_deg)])

    def get_wheel_steer_angle(self, location) -> float:
        self.steer_calls += 1
        return 28.0 if location == "FL" else 30.0

    def listen(self, callback) -> None:
        self.callback = callback

    def apply_control(self, control) -> None:
        self.control = control

    def set_light_state(self, state) -> None:
        self.lights = state

    def set_target_velocity(self, velocity) -> None:
        self.velocity = velocity

    def set_autopilot(self, enabled: bool, port: int | None = None) -> None:
        self.autopilot = enabled


class _FakeBlueprintLibrary:
    def filter(self, pattern: str):
        return [SimpleNamespace(type_id="vehicle.lincoln.mkz")]

    def find(self, name: str):
        return SimpleNamespace(type_id=name)


class _VruBlueprintLibrary(_FakeBlueprintLibrary):
    """Library whose filter() echoes the pattern, so the VRU kind is visible in the type_id."""

    def filter(self, pattern: str):
        return [SimpleNamespace(type_id=pattern.replace("*", "0001"))]


class _FakeMap:
    def __init__(self) -> None:
        self.name = "Carla/Maps/Town04_Opt"

    def get_spawn_points(self):
        tf = SimpleNamespace(location=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                             rotation=SimpleNamespace(yaw=0.0))
        return [tf, tf]

    def get_waypoint(self, location):
        return _ChainWaypoint(0, 30)          # a 60 m straight route (2 m per chain step)


class _FakeWorld:
    def __init__(self, spawn_ok: bool = True, destroy_raises: bool = False) -> None:
        self.settings = _FakeSettings()
        self.applied: list = []
        self.actors: list[_FakeActor] = []
        self.spawn_ok = spawn_ok
        self.destroy_raises = destroy_raises
        self.ticks = 0

    def get_map(self) -> _FakeMap:
        return _FakeMap()

    def get_blueprint_library(self) -> _FakeBlueprintLibrary:
        return _FakeBlueprintLibrary()

    def get_settings(self):
        return self.settings

    def apply_settings(self, settings) -> None:
        self.applied.append(settings)
        self.settings = settings

    def try_spawn_actor(self, blueprint, transform):
        if not self.spawn_ok:
            return None
        actor = _FakeActor(blueprint.type_id, destroy_raises=self.destroy_raises)
        actor.spawn_transform = transform
        self.actors.append(actor)
        return actor

    def spawn_actor(self, blueprint, transform, attach_to=None):
        actor = _FakeActor(blueprint.type_id, destroy_raises=self.destroy_raises,
                           is_sensor=True)
        actor.spawn_transform = transform
        actor.attach_to = attach_to
        self.actors.append(actor)
        return actor

    def get_weather(self):
        return self.weather

    def set_weather(self, weather) -> None:
        self.weather = weather

    weather = "before"

    def tick(self) -> None:
        self.ticks += 1


class _FakeClient:
    world: _FakeWorld | None = None
    tm: object | None = None
    tm_call: tuple[int, int] | None = None

    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port

    def set_timeout(self, timeout: float) -> None:
        pass

    def get_client_version(self) -> str:
        return "1.0.0"

    server_version = "1.0.0"

    def get_server_version(self) -> str:
        return type(self).server_version

    def get_world(self) -> _FakeWorld:
        return _FakeClient.world

    def load_world(self, name: str):
        return _FakeClient.world

    def get_trafficmanager(self, port: int):
        _FakeClient.tm_call = (self.port, port)
        return _FakeClient.tm


class _FakeTM:
    def __init__(self, port: int = 2000) -> None:
        self.port = port
        self.sync: list[bool] = []

    def set_hybrid_physics_mode(self, enabled: bool) -> None:
        pass

    def get_port(self) -> int:
        return self.port

    def set_synchronous_mode(self, enabled: bool) -> None:
        self.sync.append(enabled)

    def set_random_device_seed(self, seed: int) -> None:
        self.seed = seed

    def set_desired_speed(self, actor, speed: float) -> None:
        actor.desired = speed


class _FakeLamp(int):
    LeftBlinker, RightBlinker, Brake = 32, 16, 8


def _fake_carla(world: _FakeWorld, tm: _FakeTM | None = None):
    _FakeClient.world, _FakeClient.tm = world, tm
    return SimpleNamespace(
        Client=_FakeClient, WorldSettings=_FakeWorldSettings, VehicleControl=lambda **kw: kw,
        Transform=lambda *a, **kw: SimpleNamespace(args=a, kw=kw),
        Location=lambda *a, **kw: SimpleNamespace(args=a, kw=kw),
        Rotation=lambda *a, **kw: SimpleNamespace(args=a, kw=kw),
        Vector3D=lambda x=0.0, y=0.0, z=0.0: SimpleNamespace(x=x, y=y, z=z),
        WalkerControl=lambda direction=None, speed=0.0, jump=False: SimpleNamespace(
            direction=direction, speed=speed, jump=jump),
        VehicleWheelLocation=SimpleNamespace(FL_Wheel="FL", FR_Wheel="FR", BL_Wheel="RL"),
        LaneType=SimpleNamespace(Driving="DRIVING"),
        LaneChange=SimpleNamespace(NONE="NONE", Left="LEFT", Right="RIGHT", Both="BOTH"),
        WeatherParameters=SimpleNamespace(HardRainNoon="rain"),
        VehicleLightState=_FakeLamp)


def _inject_carla(monkeypatch, world: _FakeWorld, tm: _FakeTM | None = None) -> None:
    monkeypatch.setitem(sys.modules, "carla", _fake_carla(world, tm))


def test_session_restores_sync_when_the_spawn_fails_after_sync_was_applied(monkeypatch) -> None:
    """Review test gap: a blocked spawn happens AFTER sync mode is on; the server must be left
    asynchronous, and the setup error must win over any cleanup error."""
    world = _FakeWorld(spawn_ok=False)
    _inject_carla(monkeypatch, world)
    with pytest.raises(RuntimeError, match="blocked"):
        with CarlaSession("h", 2000, "Town04_Opt"):
            pytest.fail("body must not run when the spawn failed")
    assert world.settings.synchronous_mode is False
    assert world.applied[-1].synchronous_mode is False


def test_session_close_destroys_every_actor_when_destroy_raises(monkeypatch) -> None:
    """Review L6: one destroy() failure must not leak the other actors or the settings."""
    world = _FakeWorld(destroy_raises=True)
    _inject_carla(monkeypatch, world)
    sess = CarlaSession("h", 2000, "Town04_Opt")
    sess.__enter__()
    failures = sess.close()
    assert len(failures) == 2                       # sensor + ego, both reported
    assert world.settings.synchronous_mode is False
    assert all(a.destroyed is False for a in world.actors)   # every destroy was attempted
    assert sess.vehicle is None and sess.collision_sensor is None


def test_session_close_is_idempotent(monkeypatch) -> None:
    world = _FakeWorld()
    _inject_carla(monkeypatch, world)
    sess = CarlaSession("h", 2000, "Town04_Opt")
    sess.__enter__()
    assert sess.close() == ()
    assert all(a.destroyed for a in world.actors)
    applied = len(world.applied)
    assert sess.close() == ()                       # nothing left to destroy, no re-apply
    assert len(world.applied) == applied


def test_body_exception_is_not_masked_by_cleanup(monkeypatch) -> None:
    world = _FakeWorld(destroy_raises=True)
    _inject_carla(monkeypatch, world)
    with pytest.raises(ValueError, match="body"):
        with CarlaSession("h", 2000, "Town04_Opt"):
            raise ValueError("body")
    assert world.settings.synchronous_mode is False


def test_session_uses_the_measured_front_wheel_angle(monkeypatch) -> None:
    """Review M2: delta_meas comes from the actual front wheels, not the last command."""
    world = _FakeWorld()
    _inject_carla(monkeypatch, world)
    with CarlaSession("h", 2000, "Town04_Opt") as sess:
        assert sess.steer_source == "wheel"
        sess.apply_control(control_from_command(0.0, 0.0, sess.max_steer_deg))
        assert sess.steer_angle_rad() == pytest.approx(math.radians(0.5 * (28.0 + 30.0)))


def test_session_falls_back_to_the_command_without_the_wheel_api() -> None:
    """A build without get_wheel_steer_angle reports the applied command instead."""
    sess = CarlaSession("h", 2000, "Town04_Opt")
    sess.vehicle, sess.max_steer_deg, sess.steer_source = _FakeActor(), 70.0, "command"
    sess._carla = _fake_carla(_FakeWorld())
    sess.apply_control(control_from_command(0.1, 0.0, sess.max_steer_deg))
    assert sess.steer_angle_rad() == pytest.approx(0.1)
    assert sess.vehicle.steer_calls == 0


def test_session_takes_the_steer_limit_from_the_widest_wheel(monkeypatch) -> None:
    """Review M5: wheels[0] is a rear wheel (0 deg) on the real build."""
    world = _FakeWorld()
    _inject_carla(monkeypatch, world)
    with CarlaSession("h", 2000, "Town04_Opt") as sess:
        assert sess.max_steer_deg == pytest.approx(70.0)


def test_session_starts_and_stops_the_traffic_manager_in_sync(monkeypatch) -> None:
    world, tm = _FakeWorld(), _FakeTM(2000)
    _inject_carla(monkeypatch, world, tm)
    sess = CarlaSession("h", 2000, "Town04_Opt", npc_count=1)
    sess.__enter__()
    assert tm.sync == [True]
    assert _FakeClient.tm_call == (2000, 8100)   # not the server's port: same-host bind error
    npc = sess.spawn_npc(SimpleNamespace(), speed=6.0)
    # the TM's desired speed is km/h (measured on the 1.0 server), so 6 m/s -> 21.6
    assert npc is not None and npc.autopilot is True and npc.desired == pytest.approx(21.6)
    sess.brake_npc(npc)
    assert npc.autopilot is False and npc.control["brake"] == pytest.approx(1.0)
    sess.close()
    assert tm.sync == [True, False]
    assert npc.destroyed


# ------------------------------------------------------------------ mocked closed loop

class _FakeEgo:
    """Ego that drives straight along +x at a fixed speed, one tick = one dt."""

    def __init__(self, v: float = 10.0) -> None:
        self.x, self.y, self.v = 0.0, 0.0, v

    def get_transform(self):
        return SimpleNamespace(location=SimpleNamespace(x=self.x, y=self.y, z=0.0),
                               rotation=SimpleNamespace(yaw=0.0))

    def get_velocity(self):
        return SimpleNamespace(x=self.v, y=0.0, z=0.0)

    def get_angular_velocity(self):
        return SimpleNamespace(x=0.0, y=0.0, z=0.0)

    def get_acceleration(self):
        return SimpleNamespace(x=0.0, y=0.0, z=0.0)


class _FakeRunWorld(_FakeWorld):
    """A tick-advancing fake world that can also spawn the VRU; raises after `raise_after`."""

    def __init__(self, ego: _FakeEgo, dt: float, raise_after: int | None = None) -> None:
        super().__init__()
        self.ego, self.dt = ego, dt
        self.raise_after = raise_after

    def get_blueprint_library(self) -> _VruBlueprintLibrary:
        return _VruBlueprintLibrary()

    def tick(self) -> None:
        self.ticks += 1
        if self.raise_after is not None and self.ticks >= self.raise_after:
            raise RuntimeError("body")
        self.ego.x += self.ego.v * self.dt


class _FakeRunSession:
    """Stands in for CarlaSession: a 30 m straight route and a forward-driving ego."""

    raise_after: int | None = None      # set by a test to fail the drive loop after N ticks

    def __init__(self, host: str = "h", port: int = 2000, map_name: str | None = None,
                 dt: float = 0.05, blueprint: str = "", spawn_index: int = 0,
                 timeout: float = 30.0, npc_count: int = 0, tm_port: int | None = None,
                 seed: int = 0, weather: str | None = None) -> None:
        self.lights: list = []
        self.ego = _FakeEgo()
        self.vehicle = self.ego
        self.dt = dt
        self.max_steer_deg = 70.0
        self.steer_source = "wheel"
        self.npcs: list = []
        self.collided = False
        self.cleanup_errors: tuple[str, ...] = ()
        self.spawn_transform = SimpleNamespace(
            location=SimpleNamespace(x=0.0, y=0.0, z=0.0))
        self.map = _FakeMap()
        self.world = _FakeRunWorld(self.ego, dt, raise_after=type(self).raise_after)
        self.carla = _fake_carla(self.world)
        self.controls: list = []

    def __enter__(self) -> _FakeRunSession:
        return self

    def __exit__(self, *exc) -> None:
        pass

    def teleport_lateral(self, e_y: float) -> None:
        self.ego.y = e_y

    def apply_control(self, cmd) -> None:
        self.controls.append(cmd)

    def set_lights(self, indicator: str, hazard: bool, brake: bool) -> None:
        self.lights.append((indicator, hazard, brake))

    def steer_angle_rad(self) -> float:
        return 0.0


@pytest.fixture(scope="module")
def mocked_run() -> dict[str, np.ndarray]:
    """One 6 s run against the fake session: the route ends after ~30 m (path_end)."""
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(run_carla, "CarlaSession", _FakeRunSession)
    try:
        cols = run(map_name="Town04_Opt", cfg=LoopConfig(seconds=6.0, v_set=10.0))
    finally:
        monkeypatch.undo()
    return cols


def test_run_flags_the_early_end_and_the_summary_warns(mocked_run) -> None:
    """Review M1: a path_end/truncated run must be flagged, not reported as a full run."""
    assert str(mocked_run["end_reason"][0]) == "path_end"
    assert mocked_run["expected_ticks"][0] == 120
    assert 0 < mocked_run["t"].size < 120
    text = summary(mocked_run)
    assert "WARNING: ended early (path_end" in text
    assert "[SIM-CARLA, not validated]" in text


def test_log_has_the_runlog_schema(mocked_run) -> None:
    """Review test gap: every documented column exists, and none is empty."""
    missing = [name for name in COLUMNS if name not in mocked_run]
    assert missing == []
    n = mocked_run["t"].size
    assert n > 0
    assert all(len(np.asarray(mocked_run[name])) == n for name in COLUMNS)
    assert str(mocked_run["loc_mode"][0]) == "gt"


def test_run_log_round_trip_keeps_the_columns(mocked_run) -> None:
    run_log = run_carla.run_log_from_columns(mocked_run, scenario="carla_test")
    assert run_log.truncated is True
    assert len(run_log.rows["t"]) == mocked_run["t"].size
    assert "end_reason" not in run_log.rows          # run-level metadata, not per tick


def test_write_run_and_summary(tmp_path) -> None:
    cols = {"t": np.array([0.0, 0.05]), "state": np.array(["INIT", "ENGAGED"]),
            "end_reason": np.array(["time"]), "expected_ticks": np.array([2.0])}
    npz, csv_path = write_run(cols, tmp_path / "run")
    assert list(np.load(npz).files) == ["t", "state"]     # metadata stays out of the table
    assert csv_path.read_text(encoding="utf-8").splitlines()[0] == "t,state"
    assert (tmp_path / "run" / "run.meta.json").exists()
    assert (tmp_path / "run" / "run_hmi.wav").stat().st_size > 44      # what the driver heard
    line = summary({"e_y": np.array([0.1, -0.3]), "state": np.array(["", "ENGAGED"])})
    assert "max|e_y|=0.300" in line and "final state=ENGAGED" in line
    assert "WARNING" not in line                     # no metadata: no early-end claim
    assert summary({}) == "CARLA run: no ticks logged"


def test_loop_config_ties_dt_to_the_mpc() -> None:
    """Review M3: a dt that differs from the MPC dt must fail loudly."""
    with pytest.raises(ValueError, match="MpcConfig.dt"):
        LoopConfig(dt=0.1)
    with pytest.raises(ValueError, match="loc"):
        LoopConfig(loc="ekf")


def test_rerun_recording_of_columns_uses_the_project_exporter(tmp_path) -> None:
    pytest.importorskip("rerun")
    path = Path.from_curvature(lambda s: 0.0, 60.0)
    n = 40
    cols = {
        "t": np.arange(n, dtype=float) * 0.05, "x": np.arange(n, dtype=float) * 0.5,
        "y": np.zeros(n), "psi": np.zeros(n), "state": np.full(n, "ENGAGED"),
        "lat_src": np.full(n, "MPC"), "lon_src": np.full(n, "SPEED"),
        "e_y": np.zeros(n), "e_psi": np.zeros(n), "delta": np.zeros(n),
        "v": np.full(n, 5.0), "a_cmd": np.zeros(n), "a_y": np.zeros(n),
        "kappa": np.zeros(n), "r": np.zeros(n), "aeb": np.full(n, "NONE"),
        "acc": np.full(n, "OFF"), "ldw": np.full(n, "OFF"), "reasons": np.full(n, ""),
        "actors": [()] * n,
    }
    out = write_rerun(cols, path, tmp_path / "run.rrd")
    assert out.exists() and out.stat().st_size > 1000


_HOST = os.environ.get("CARLA_HOST")
_PORT = 2000


def _answering(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _vehicle_ids(host: str, port: int) -> set[int]:
    import carla
    client = carla.Client(host, port)
    client.set_timeout(20.0)
    return {a.id for a in client.get_world().get_actors() if a.type_id.startswith("vehicle.")}


@pytest.mark.skipif(not _HOST, reason="CARLA_HOST not set: live CARLA integration test")
def test_carla_closed_loop_5s_tracks_lane_and_cleans_up() -> None:
    if not _answering(_HOST, _PORT):
        pytest.skip(f"no CARLA server answering on {_HOST}:{_PORT}")
    before = _vehicle_ids(_HOST, _PORT)
    cols = run(host=_HOST, port=_PORT, map_name="Town04_Opt",
               cfg=replace(LoopConfig(), v_set=8.0, seconds=5.0))
    assert cols["t"].size >= 90                        # ~5 s of 50 ms ticks
    assert np.max(np.abs(cols["e_y"])) < 1.0
    assert str(cols["end_reason"][0]) in ("time", "path_end")
    assert _vehicle_ids(_HOST, _PORT) == before        # the ego actor was destroyed
    import carla
    client = carla.Client(_HOST, _PORT)
    client.set_timeout(20.0)
    assert client.get_world().get_settings().synchronous_mode is False


# ------------------------------------------------------------------ VRU rig (walker / bicycle)

class _VruMap:
    """Map shape ego_lane_width / VruRig read: lane width and lane surface height."""

    def get_waypoint(self, location):
        return SimpleNamespace(lane_width=3.5,
                               transform=SimpleNamespace(location=SimpleNamespace(z=0.4)))


class _VruWorld(_FakeWorld):
    def get_blueprint_library(self) -> _VruBlueprintLibrary:
        return _VruBlueprintLibrary()


class _VruSession:
    """Session shape VruRig reads only: carla module, spawn world, map, ego vehicle."""

    def __init__(self, spawn_ok: bool = True) -> None:
        self.world = _VruWorld(spawn_ok=spawn_ok)
        self.carla = _fake_carla(self.world)
        self.vehicle = _FakeActor()
        self.map = _VruMap()
        self.npcs: list = []


def _rig(kind: str = "pedestrian", spawn_ok: bool = True,
         t_vis: float = 0.0) -> tuple[object, object]:
    """(session, VruRig) on a straight 200 m path, ego front bumper at s = 0."""
    sess = _VruSession(spawn_ok)
    path = Path.from_curvature(lambda s: 0.0, 200.0)
    plan = vru_plan(0.0, 10.0, 4.0, vru_lateral_start(3.5), vru_speed(kind), t_vis)
    return sess, VruRig(sess, path, kind, plan)


def test_vru_rig_spawns_a_walker_with_an_unstarted_ai_controller() -> None:
    sess, rig = _rig("pedestrian")
    assert rig.spawn() is True
    assert rig.actor.type_id == "walker.pedestrian.0001"
    assert rig.controller.type_id == "controller.ai.walker"
    assert rig.controller.attach_to is rig.actor              # attached, never started
    loc = rig.actor.spawn_transform.args[0].args              # (x, y, z) of the spawn
    assert loc[0] == pytest.approx(rig.plan.s) and loc[1] == pytest.approx(3.25)
    assert loc[2] == pytest.approx(1.4)                       # lane z 0.4 + walker drop 1.0
    rig.step(0.0, 0.0, 0.0)                     # ego at rest: the crossing is not due yet
    assert not rig.started and math.isnan(rig.started_t)
    assert rig.actor.control.speed == 0.0
    assert rig.actor.control.direction.x == pytest.approx(0.0)
    assert rig.actor.control.direction.y == pytest.approx(-1.0)   # across, toward the centre
    rig.step(1.0, rig.plan.s - 1.9 * rig.plan.t_cross, 2.0)       # ego t_cross away
    assert rig.started and rig.started_t == pytest.approx(1.0)
    assert rig.actor.control.speed == pytest.approx(vru_speed("pedestrian"))
    rig.step(2.0, s_front=0.0, v_ego=0.0)      # latched: a braking ego cannot stop it
    assert rig.actor.control.speed == pytest.approx(vru_speed("pedestrian"))
    assert rig.close() == ()
    assert rig.actor is None and rig.controller is None
    assert all(a.destroyed for a in sess.world.actors)
    assert rig.close() == ()                   # idempotent: nothing left to destroy


def test_visible_crossing_plan_starts_u_t_vis_from_the_lane_centre() -> None:
    """The visible set: l0 = u * t_vis, so t_cross == t_vis and the crossing point is unchanged."""
    u = vru_speed("cyclist")
    plan = vru_plan(10.0, 13.9, 4.0, vru_lateral_start(3.5), u, t_vis=4.0)
    assert plan.l0 == pytest.approx(u * 4.0)                  # 16.67 m right of the centre
    assert plan.l0 > 0.5 * 3.5                                # far outside the lane edge
    assert plan.t_cross == pytest.approx(4.0)                 # 4 s of VRU travel = t_vis
    assert plan.s == pytest.approx(10.0 + 13.9 * 4.0)         # same crossing station
    plain = vru_plan(10.0, 13.9, 4.0, vru_lateral_start(3.5), u)      # sudden emergence, as before
    assert plain.l0 == pytest.approx(3.25) and plain.t_cross == pytest.approx(3.25 / u)
    with pytest.raises(ValueError, match="t_vis"):
        vru_plan(10.0, 13.9, 4.0, 3.25, u, t_vis=-1.0)


def test_visible_crossing_starts_exactly_t_vis_before_the_ego_arrives() -> None:
    """crossing_due fires on t_vis, not on the 3.25 m setback's t_cross."""
    u, t_vis = vru_speed("pedestrian"), 4.0
    plan = vru_plan(0.0, 10.0, 4.0, vru_lateral_start(3.5), u, t_vis)
    assert plan.t_cross == pytest.approx(t_vis)
    assert not crossing_due(plan, plan.s - 8.0 * t_vis - 0.5, 8.0)   # 4.06 s away
    assert crossing_due(plan, plan.s - 8.0 * t_vis, 8.0)             # exactly 4 s away
    assert not crossing_due(plan, 0.0, 0.0)                          # ego at rest


def test_visible_crossing_rig_spawns_outside_the_lane_and_moves_at_t_vis() -> None:
    sess, rig = _rig("pedestrian", t_vis=4.0)
    assert rig.spawn() is True
    loc = rig.actor.spawn_transform.args[0].args
    assert loc[0] == pytest.approx(rig.plan.s)
    assert loc[1] == pytest.approx(vru_speed("pedestrian") * 4.0)    # 5.56 m right of centre
    rig.step(0.0, 0.0, 0.0)
    assert not rig.started and rig.actor.control.speed == 0.0
    rig.step(1.0, rig.plan.s - 8.0 * 4.0 - 0.5, 8.0)        # 4.06 s away: still waiting
    assert not rig.started
    rig.step(1.05, rig.plan.s - 8.0 * 4.0, 8.0)             # t_vis away: starts moving
    assert rig.started and rig.started_t == pytest.approx(1.05)
    assert rig.actor.control.speed == pytest.approx(vru_speed("pedestrian"))
    rig.close()
    assert all(a.destroyed for a in sess.world.actors)


def test_vru_rig_drives_the_bicycle_by_target_velocity_and_has_no_controller() -> None:
    """A bicycle is a carla.Vehicle: carla.Actor.set_target_velocity, no walker controller."""
    _sess, rig = _rig("cyclist")
    assert rig.spawn() is True
    assert rig.actor.type_id == "vehicle.gazelle.omafiets" and rig.controller is None
    rig.step(0.0, 0.0, 0.0)                    # held until the crossing is due
    assert (rig.actor.velocity.x, rig.actor.velocity.y) == (0.0, 0.0)
    rig.step(1.0, rig.plan.s - 1.9 * rig.plan.t_cross, 2.0)
    assert rig.actor.velocity.y == pytest.approx(-vru_speed("cyclist"))
    assert rig.actor.velocity.x == pytest.approx(0.0)
    rig.close()


def test_vru_rig_cleanup_reports_a_failure_and_still_destroys_the_other_actor() -> None:
    sess, rig = _rig("pedestrian")
    assert rig.spawn() is True
    rig.controller.destroy_raises = True                  # only the controller fails
    failures = rig.close()
    assert len(failures) == 1 and "controller" not in failures[0]
    assert rig.actor is None and rig.controller is None
    assert [(a.type_id, a.destroyed) for a in sess.world.actors] == [
        ("walker.pedestrian.0001", True), ("controller.ai.walker", False)]


def test_a_blocked_vru_spawn_fails_loudly_instead_of_running_without_a_vru() -> None:
    sess, rig = _rig("pedestrian", spawn_ok=False)
    assert rig.spawn() is False and rig.actor is None and rig.controller is None
    with pytest.raises(RuntimeError, match="blocked"):
        run_carla.make_vru(sess, Path.from_curvature(lambda s: 0.0, 200.0),
                           LoopConfig(vru="pedestrian"), s_front=0.0)


def test_run_destroys_the_vru_when_the_drive_loop_raises(monkeypatch) -> None:
    """A body exception inside the loop must destroy the walker AND its controller."""
    sessions: list = []

    class _Session(_FakeRunSession):
        raise_after = 23                       # 20 settle ticks, then a few drive ticks

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            sessions.append(self)

    monkeypatch.setattr(run_carla, "CarlaSession", _Session)
    cfg = replace(LoopConfig(), v_set=8.0, seconds=2.0, vru="pedestrian")
    with pytest.raises(RuntimeError, match="body"):
        run(map_name="Town10HD_Opt", cfg=cfg)
    assert len(sessions) == 1
    vru = [(a.type_id, a.destroyed) for a in sessions[0].world.actors]
    assert vru == [("walker.pedestrian.0001", True), ("controller.ai.walker", True)]


# ------------------------------------------------------------------ seed, version, weather, lamps

def test_session_seeds_the_tm_sets_lamps_and_restores_the_weather(monkeypatch) -> None:
    world, tm = _FakeWorld(), _FakeTM()
    _inject_carla(monkeypatch, world, tm)
    with CarlaSession(npc_count=1, seed=7, weather="HardRainNoon") as sess:
        assert tm.seed == 7 and world.weather == "rain"
        sess.set_lights("LEFT", False, True)
        assert sess.vehicle.lights == 32 + 8
        sess.set_lights("NONE", True, False)
        assert sess.vehicle.lights == 32 + 16
        sess.set_lights("RIGHT", False, False)
        assert sess.vehicle.lights == 16
    assert world.weather == "before"


def test_session_refuses_a_version_mismatch_and_an_unknown_weather(monkeypatch) -> None:
    _inject_carla(monkeypatch, _FakeWorld())
    with pytest.raises(ValueError, match="NoSuchSky"), CarlaSession(weather="NoSuchSky"):
        pass
    monkeypatch.setattr(_FakeClient, "server_version", "0.9.15")
    with pytest.raises(RuntimeError, match="0.9.15"), CarlaSession():
        pass


def test_session_does_not_fall_back_to_another_vehicle(monkeypatch) -> None:
    _inject_carla(monkeypatch, _FakeWorld())
    monkeypatch.setattr(_FakeBlueprintLibrary, "filter",
                        lambda self, pattern: [] if "nope" in pattern else ["x"])
    with pytest.raises(RuntimeError, match="nope"), CarlaSession(blueprint="vehicle.nope"):
        pass


def test_blocked_visible_vru_moves_towards_the_lane_and_reports_the_lead(monkeypatch) -> None:
    tried: list[float] = []
    monkeypatch.setattr(run_carla.VruRig, "spawn",
                        lambda self: (tried.append(self.plan.l0), self.plan.l0 < 12.0)[1])
    sess = _FakeRunSession()
    cfg = LoopConfig(vru="cyclist", vru_t_vis=4.0)
    rig = run_carla.make_vru(sess, Path.from_curvature(lambda s: 0.0, 200.0), cfg, 3.0)
    assert tried[0] == pytest.approx(16.67, abs=0.01)
    assert 11.0 < rig.plan.l0 < 12.0 and rig.plan.t_cross == pytest.approx(2.75)


def test_lights_flag_defaults_off_and_enables_the_stack_stop() -> None:
    from adas.carla_bridge.run_carla import run_stack
    assert LoopConfig().lights is False and run_stack(LoopConfig()).signals_enabled is False
    assert run_stack(LoopConfig(lights=True)).signals_enabled is True
    assert {"sig_color", "sig_gap", "sig_id", "sig_stop", "sig_ran_red",
            "solid_left", "solid_right"} <= set(COLUMNS)


def test_light_camera_columns_exist_only_with_a_light_eye() -> None:
    from types import SimpleNamespace

    from adas.carla_bridge.run_carla import LoopConfig, _run_columns
    from adas.sim.runner import RunLog
    log = RunLog("x", 0, 0.05)
    log.rows["t"] = [0.0, 0.05]
    plain = _run_columns(log, None, "time", LoopConfig(), None, None)
    assert "cam_sig_color" not in plain and "cam_sig_conf" not in plain
    eye = SimpleNamespace(trace=[("RED", 0.9), ("", float("nan")), ("GREEN", 0.8)], errors=3)
    cols = _run_columns(log, None, "time", LoopConfig(), None, eye)
    assert list(cols["cam_sig_color"]) == ["RED", ""] and cols["cam_light_errors"][0] == 3.0
