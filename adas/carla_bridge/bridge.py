"""CARLA 1.0 bridge: pure conversions plus a thin synchronous session [SIM-SURROGATE].

The stack in adas/ runs as the client and CARLA is the plant. This module contains
everything that needs no live server (unit-tested) and one context manager that owns the
connection, the map, the ego actor, the NPC fleet, the sensors and the world settings.

Frame and sign convention (verified against CARLA_1.0 PythonAPI/python_api.md and measured on
the 1.0 server on 2026-11-26):
  * carla.Rotation / carla.Transform: "CARLA uses the Unreal Engine coordinates system.
    This is a Z-up left-handed system", yaw = rotation about +Z in degrees. A positive yaw
    therefore rotates +X toward +Y, i.e. clockwise seen from above - the SAME sense as the
    adas psi (rad, clockwise from +x toward +y). So psi = radians(yaw); no negation.
  * carla.Actor.get_angular_velocity returns the world-frame vector in DEG/s (1.0 doc), so
    r [rad/s] = radians(angular_velocity.z). Positive z rotation is the right turn (r > 0).
  * Body velocity from carla.Actor.get_velocity (world frame, m/s) with forward
    f = (cos psi, sin psi) and right n = (-sin psi, cos psi) (the conventions in
    adas/road/path.py): v = v.f, v_y = v.n > 0 right.
  * VehicleControl.steer in [-1, 1] is normalised to the wheel's max_steer_angle (degrees,
    carla.WheelPhysicsControl.max_steer_angle; the front wheels report 70 deg on the 1.0
    build, the rear 0, so the limit is the MAX over all wheels). steer = delta /
    max_steer_angle in radians. Measured: steer = +0.5 raised yaw and reported FL/FR wheel
    angles of +28.2 / +30.6 deg, i.e. the same +delta = steer right sense, so no negation.
  * carla.Vehicle.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel) returns the
    ACTUAL front-wheel angle in DEGREES (measured). steer_angle_rad() uses the mean of the
    two front wheels (Ackermann); the left and right wheel differ by ~2 deg at full lock.
  * carla.BoundingBox.extent is the HALF size (1.0 has no .size), so the actor length/width
    are 2 * extent.x / 2 * extent.y.

[SIM-SURROGATE] Conversions are structural (frames/units), not identified models: the
accel -> throttle/brake map is PROPOSED (see AccelMapConfig) and CARLA's Chaos vehicle
dynamics are not the surrogate plant in adas/vehicle/plant.py.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from adas.core.mathutil import clamp, wrap_angle
from adas.road.path import Path
from adas.vehicle.plant import PlantState

DT_DEFAULT = 0.05
CONNECT_TIMEOUT_S = 30.0
SPAWN_BLUEPRINT = "vehicle.lincoln.mkz*"
NPC_BLUEPRINT = "vehicle.*"
COLLISION_SENSOR = "sensor.other.collision"


@dataclass(frozen=True, slots=True)
class EgoTruth:
    """Ego ground truth in the adas frame: pose of the actor origin + body velocities."""
    x: float
    y: float
    psi: float      # [rad], clockwise from +x toward +y
    v: float        # longitudinal body speed [m/s]
    v_y: float      # lateral body speed [m/s], > 0 right
    r: float        # yaw rate [rad/s], > 0 clockwise (right turn)


@dataclass(frozen=True, slots=True)
class AccelMapConfig:
    """PROPOSED accel -> (throttle, brake) map, NOT identified on CARLA.

    CARLA's pedal -> acceleration relation is nonlinear and depends on gear, speed and the
    Chaos engine model, so a linear normalisation with a full-scale accel per pedal is used:
    throttle = accel / a_throttle_max for accel >= 0, brake = -accel / a_brake_max otherwise.
    Re-identify (a pedal sweep per gear) before drawing any longitudinal conclusion.
    """
    a_throttle_max: float = 3.0     # [m/s^2] full throttle (VehicleParams.a_max)
    a_brake_max: float = 8.83       # [m/s^2] full brake (mu * g of the nominal tyre model)


@dataclass(frozen=True, slots=True)
class VehicleControlCmd:
    """Unit-testable stand-in for carla.VehicleControl (so tests need no CARLA wheel)."""
    throttle: float
    steer: float
    brake: float
    hand_brake: bool = False


def yaw_deg_to_psi(yaw_deg: float) -> float:
    """CARLA yaw (deg, left-handed Z-up) -> adas psi (rad, clockwise). Identity in sign."""
    return wrap_angle(math.radians(yaw_deg))


def truth_from_carla(location, yaw_deg: float, velocity, angular_velocity) -> EgoTruth:
    """Actor transform + world-frame velocity (m/s) + angular velocity (DEG/s) -> EgoTruth."""
    psi = yaw_deg_to_psi(yaw_deg)
    c, s = math.cos(psi), math.sin(psi)
    v = velocity.x * c + velocity.y * s
    v_y = -velocity.x * s + velocity.y * c
    return EgoTruth(float(location.x), float(location.y), psi, float(v), float(v_y),
                    math.radians(float(angular_velocity.z)))


def plant_state_from_truth(truth: EgoTruth, delta: float = 0.0, a: float = 0.0) -> PlantState:
    """EgoTruth -> PlantState. The actor origin is taken as the CoG (CARLA's root is the body
    centre; the rear-axle offset l_r is applied from there by adas/control/common.py)."""
    return PlantState(x=truth.x, y=truth.y, psi=truth.psi, v=truth.v, v_y=truth.v_y,
                      r=truth.r, delta=delta, a=a)


def offset_pose(x: float, y: float, psi: float, e_y: float) -> tuple[float, float, float]:
    """Shift a pose e_y metres along its right normal n = (-sin psi, cos psi); heading unchanged.

    e_y > 0 is the adas 'right of the lane centre' sign, so an e_y0 > 0 start places the ego on
    the right of the reference line and the controllers must steer left (delta < 0) to recover.
    """
    return x - e_y * math.sin(psi), y + e_y * math.cos(psi), psi


def pick_spawn_point(points: Sequence[object], index: int) -> object:
    """Exact spawn point by index. A blocked point must fail loudly: silently falling back to
    another point would change the route under test while keeping the run label."""
    if not 0 <= int(index) < len(points):
        raise ValueError(f"spawn index {index} out of range [0, {len(points)})")
    return points[int(index)]


def route_start_waypoint(carla_map: object, spawn_transform: object) -> object:
    """Reference lane of a run = the lane under the MAP spawn point, not under the live pose.

    Measured on Town10HD_Opt spawn 0 (inside a junction): a 5 cm shift of the query point
    switches the returned lane from road 296 to road 255, i.e. a different street. Taking the
    lane from the spawn transform makes the route a function of (map, spawn index) only, so
    centimetres of post-spawn physics noise can no longer change what is under test."""
    return carla_map.get_waypoint(spawn_transform.location)


def route_label(waypoint: object) -> str:
    """'<road>/<lane>[/junction]': the route the run follows, logged so a junction start (where
    next() offers a branch) is visible in the run metadata instead of being inferred."""
    road = getattr(waypoint, "road_id", "?")
    lane = getattr(waypoint, "lane_id", "?")
    return f"road{road}/lane{lane}{'/junction' if getattr(waypoint, 'is_junction', False) else ''}"


def route_with_lead_in(start_waypoint, back: float = 5.0):
    """Start the reference path `back` metres BEFORE the spawn lane point.

    A path that starts exactly at the ego clamps the projected station for the first metres
    (the rear axle is behind the path start), which biases the landmark ranges fed to
    loc_mode="est" and made the EKF jump ~1 m on Town10HD_Opt. adas/sim/runner.py starts its ego
    5 m into the path for the same reason. Falls back to the spawn point when the lane has no
    predecessor; a branch behind the ego is resolved by branch_choice().
    """
    if back <= 0.0:
        return start_waypoint
    try:
        previous = start_waypoint.previous(back)
    except AttributeError:
        return start_waypoint
    return branch_choice(previous, start_waypoint) if previous else start_waypoint


def _yaw_rad(waypoint: object) -> float:
    return yaw_deg_to_psi(waypoint.transform.rotation.yaw)


def branch_choice(candidates: Sequence[object], previous: object) -> object:
    """Explicit branch rule for path_along_lane (the review's 'nxt[0] is arbitrary' finding).

    At a junction next() returns several successors; taking the first one silently picks a
    street. The rule prefers (1) the lane that continues the previous road and lane id, then
    (2) the smallest heading change (straight on), then (3) the first candidate. Deterministic,
    and the chosen start is logged by route_label().
    """
    def score(wp: object) -> tuple[int, float]:
        same = (getattr(wp, "road_id", None) != getattr(previous, "road_id", None)
                or getattr(wp, "lane_id", None) != getattr(previous, "lane_id", None))
        return int(same), abs(wrap_angle(_yaw_rad(wp) - _yaw_rad(previous)))

    return min(candidates, key=score)


def path_from_poses(poses: Sequence[tuple[float, float, float]]) -> Path:
    """(x, y, yaw_deg) samples along a lane -> adas Path.

    Nodes are the measured positions (they define the lane), headings are unwrapped, and each
    segment curvature is the heading change over the chord length: kappa_i = dpsi_i / ds_i.
    The reconstructed arc between two samples therefore ends at the next measured heading; the
    position error of that reconstruction is O(ds^2 dkappa), negligible at ds <= 2 m.
    """
    if len(poses) < 2:
        raise ValueError("path_from_poses: need at least 2 poses")
    xs = np.array([float(p[0]) for p in poses])
    ys = np.array([float(p[1]) for p in poses])
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise ValueError("path_from_poses: non-finite node position")
    ds = np.hypot(np.diff(xs), np.diff(ys))
    if np.any(ds <= 1e-6):
        raise ValueError("path_from_poses: duplicate consecutive node position")
    psi = np.empty(len(poses))
    psi[0] = yaw_deg_to_psi(poses[0][2])
    for i in range(1, len(poses)):
        psi[i] = psi[i - 1] + wrap_angle(yaw_deg_to_psi(poses[i][2]) - psi[i - 1])
    s = np.concatenate(([0.0], np.cumsum(ds)))
    k = np.diff(psi) / ds
    arrays = [s, xs, ys, psi, k]
    for arr in arrays:
        arr.setflags(write=False)
    return Path(*arrays)


def path_from_carla_waypoints(waypoints: Iterable[object]) -> Path:
    """carla.Waypoint sequence -> Path, using each waypoint's transform (x, y, yaw)."""
    poses = [(wp.transform.location.x, wp.transform.location.y, wp.transform.rotation.yaw)
             for wp in waypoints]
    return path_from_poses(poses)


def path_along_lane(start_waypoint, length: float, ds: float = 1.0) -> Path:
    """Walk the ego lane from start_waypoint with Waypoint.next(ds) for `length` metres.

    Stops early when the lane has no successor (junction without a unique continuation).
    A branch is resolved by branch_choice() (continue the same lane, else straightest); the
    rule is deterministic, so a route is reproducible from (map, spawn index) alone.
    """
    if not (length > 0.0 and ds > 0.0):
        raise ValueError("path_along_lane: length and ds must be > 0")
    wps = [start_waypoint]
    current = start_waypoint
    for _ in range(max(1, int(math.ceil(length / ds)))):
        nxt = current.next(ds)
        if not nxt:
            break
        current = branch_choice(nxt, current)
        wps.append(current)
    return path_from_carla_waypoints(wps)


def delta_to_steer(delta_rad: float, max_steer_deg: float) -> float:
    """Road-wheel angle [rad] -> VehicleControl.steer in [-1, 1] (clipped)."""
    max_rad = math.radians(float(max_steer_deg))
    if not (max_rad > 0.0):
        raise ValueError(f"delta_to_steer: max_steer_deg must be > 0, got {max_steer_deg!r}")
    return clamp(float(delta_rad) / max_rad, -1.0, 1.0)


# Achieved mean front-wheel angle / (steer * max_steer_angle) of vehicle.lincoln.mkz, measured on
# the CARLA 1.0 server at held speed (steer 0.05, +-0.2; the same ratio within 0.002).
# shortcut: one car, |steer| <= 0.2; re-measure when SPAWN_BLUEPRINT changes.
STEER_RATIO_V = (0.0, 10 / 3.6, 20 / 3.6, 30 / 3.6, 50 / 3.6, 70 / 3.6)     # [m/s]
STEER_RATIO = (0.830, 0.804, 0.778, 0.753, 0.724, 0.698)


def effective_max_steer_deg(max_steer_deg: float, v: float) -> float:
    """Wheel angle that steer = 1 really gives at speed v (CARLA scales steering down with v)."""
    return float(max_steer_deg) * float(np.interp(v, STEER_RATIO_V, STEER_RATIO))


def accel_to_pedals(accel: float,
                    cfg: AccelMapConfig = AccelMapConfig()) -> tuple[float, float]:
    """Commanded acceleration [m/s^2] -> (throttle, brake) in [0, 1]. PROPOSED map, see
    AccelMapConfig. One pedal at a time: no overlap, which is what a human-like command means."""
    if accel >= 0.0:
        return clamp(accel / cfg.a_throttle_max, 0.0, 1.0), 0.0
    return 0.0, clamp(-accel / cfg.a_brake_max, 0.0, 1.0)


def control_from_command(delta_rad: float, accel: float, max_steer_deg: float,
                         cfg: AccelMapConfig = AccelMapConfig(),
                         hand_brake: bool = False) -> VehicleControlCmd:
    """adas command (road-wheel delta [rad], accel [m/s^2]) -> pedal/steer command."""
    throttle, brake = accel_to_pedals(accel, cfg)
    return VehicleControlCmd(throttle, delta_to_steer(delta_rad, max_steer_deg), brake,
                             bool(hand_brake))


def carla_control(cmd: VehicleControlCmd, carla_module):
    """VehicleControlCmd -> carla.VehicleControl (kept out of the pure converters)."""
    return carla_module.VehicleControl(throttle=cmd.throttle, steer=cmd.steer, brake=cmd.brake,
                                       hand_brake=cmd.hand_brake)


class CarlaSession:
    """Owns one synchronous CARLA session: connection, map, ego, NPC fleet and sensors.

    The ego is spawned at spawn point `spawn_index` (exact, no fallback) on one map. With
    npc_count > 0 the traffic manager on `tm_port` (default: port + 6100) is put in
    synchronous mode and drives that many NPC vehicles, so they advance with world.tick().
    A collision sensor on the ego latches `collided` from CARLA physics contacts.

    close() destroys every actor this session created (sensor, NPCs, ego) and restores what it
    changed (synchronous_mode ALWAYS False, so a finished or crashed run cannot freeze the
    server; the traffic manager's sync mode off; the weather; every other setting restored verbatim). It
    never raises: cleanup failures are returned and kept in `cleanup_errors`, so a body
    exception is never masked by a destroy() failure, and one failing actor cannot leak the
    rest.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 2000,
                 map_name: str | None = None, dt: float = DT_DEFAULT,
                 blueprint: str = SPAWN_BLUEPRINT, spawn_index: int = 0,
                 timeout: float = CONNECT_TIMEOUT_S, npc_count: int = 0,
                 tm_port: int | None = None, seed: int = 0,
                 weather: str | None = None) -> None:
        if not dt > 0.0:
            raise ValueError("CarlaSession: dt must be > 0")
        if npc_count < 0:
            raise ValueError("CarlaSession: npc_count must be >= 0")
        self.host, self.port, self.map_name, self.dt = host, int(port), map_name, float(dt)
        self.blueprint, self.timeout = blueprint, float(timeout)
        self.spawn_index = int(spawn_index)
        self.npc_count = int(npc_count)
        # the TM listens in THIS process: the server's own port is taken when both share a host
        self.tm_port = int(port) + 6100 if tm_port is None else int(tm_port)
        self.seed, self.weather = int(seed), weather    # TM seed; carla.WeatherParameters preset
        self.client = None
        self.world = None
        self.map = None
        self.vehicle = None
        self.npcs: list[object] = []
        self.collision_sensor = None
        self.collided = False
        self.spawn_transform = None      # exact map spawn pose; route anchor (route_start_waypoint)
        self.max_steer_deg = 0.0
        self.steer_source = "command"    # "wheel" | "command" (what steer_angle_rad returns)
        self.last_cmd_delta = 0.0
        self.cleanup_errors: tuple[str, ...] = ()
        self._settings = None
        self._weather = None             # weather found on the server, restored by close()
        self._lights = None              # last VehicleLightState sent
        self._tm = None
        self._carla = None

    @property
    def carla(self):
        """The carla module of this session (None before __enter__)."""
        return self._carla

    def __enter__(self) -> CarlaSession:
        import carla
        self._carla = carla
        try:
            self._setup(carla)
        except BaseException:
            self.close()                     # restore sync mode, do not mask the setup error
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------ setup
    def _sync_settings(self, carla):
        """This run's settings: synchronous at dt, every other field copied verbatim."""
        old = self._settings
        return carla.WorldSettings(
            synchronous_mode=True, no_rendering_mode=old.no_rendering_mode,
            fixed_delta_seconds=self.dt, max_culling_distance=old.max_culling_distance,
            deterministic_ragdolls=old.deterministic_ragdolls,
            tile_stream_distance=old.tile_stream_distance,
            actor_active_distance=old.actor_active_distance,
            spectator_as_ego=old.spectator_as_ego,
            adjust_signs_height_to_ground=old.adjust_signs_height_to_ground,
            deterministic_collisions=old.deterministic_collisions)

    def _setup(self, carla) -> None:
        self.client = carla.Client(self.host, self.port)
        self.client.set_timeout(self.timeout)
        ours, theirs = self.client.get_client_version(), self.client.get_server_version()
        if ours != theirs:                               # SIM-07
            raise RuntimeError(f"CarlaSession: client {ours} != server {theirs}")
        self.world = self.client.get_world()
        if self.map_name and self.map_name.lower() not in self.world.get_map().name.lower():
            self.world = self.client.load_world(self.map_name)
        self.map = self.world.get_map()
        self._settings = self.world.get_settings()       # captured AFTER the map load
        self.world.apply_settings(self._sync_settings(carla))
        if self.weather is not None:
            preset = getattr(carla.WeatherParameters, self.weather, None)
            if preset is None:
                raise ValueError(f"CarlaSession: unknown weather preset {self.weather!r}")
            self._weather = self.world.get_weather()
            self.world.set_weather(preset)
        self._spawn(carla)
        self._attach_collision(carla)
        if self.npc_count:
            self._start_traffic_manager(carla)
        self.world.tick()                                # first frame under our control

    def _spawn(self, carla) -> None:
        bps = self.world.get_blueprint_library()
        candidates = bps.filter(self.blueprint)
        if not candidates:                               # another car has other parameters
            raise RuntimeError(f"CarlaSession: no blueprint matches {self.blueprint!r}")
        points = self.map.get_spawn_points() or self.world.get_ego_spawn_points()
        if not points:
            raise RuntimeError("CarlaSession: the map has no spawn points")
        tf = pick_spawn_point(points, self.spawn_index)
        actor = self.world.try_spawn_actor(candidates[0], tf)
        if actor is None:
            raise RuntimeError(f"CarlaSession: spawn point {self.spawn_index} is blocked")
        self.vehicle = actor
        self.spawn_transform = tf
        wheels = self.vehicle.get_physics_control().wheels
        if not wheels:
            raise RuntimeError(f"CarlaSession: {self.vehicle.type_id} reports no wheels")
        self.max_steer_deg = max(float(w.max_steer_angle) for w in wheels)
        measured = callable(getattr(self.vehicle, "get_wheel_steer_angle", None))
        self.steer_source = "wheel" if measured else "command"

    def _attach_collision(self, carla) -> None:
        """Latch `collided` from CARLA physics contacts (not a geometric gap test)."""
        bp = self.world.get_blueprint_library().find(COLLISION_SENSOR)
        sensor = self.world.spawn_actor(bp, carla.Transform(), attach_to=self.vehicle)
        sensor.listen(self._on_collision)
        self.collision_sensor = sensor

    def _on_collision(self, event) -> None:
        self.collided = True

    def _start_traffic_manager(self, carla) -> None:
        """Synchronous TM on its own port, so NPCs advance with world.tick()."""
        client = carla.Client(self.host, self.port)
        client.set_timeout(self.timeout)
        self._tm = client.get_trafficmanager(self.tm_port)
        self._tm.set_synchronous_mode(True)
        self._tm.set_hybrid_physics_mode(False)           # server-side TM state outlives a client; never inherit it
        self._tm.set_random_device_seed(self.seed)       # SIM-05

    # ------------------------------------------------------------------ actors
    def spawn_npc(self, transform, speed: float | None = None):
        """Spawn one traffic-manager-driven NPC at `transform`; None when the spot is blocked."""
        if self.vehicle is None or self._tm is None:
            raise RuntimeError("CarlaSession.spawn_npc: session is closed or has no TM")
        bps = self.world.get_blueprint_library()
        candidates = bps.filter(NPC_BLUEPRINT)
        if not candidates:
            raise RuntimeError("CarlaSession.spawn_npc: no vehicle blueprint available")
        actor = self.world.try_spawn_actor(candidates[len(self.npcs) % len(candidates)],
                                           transform)
        if actor is None:
            return None
        self.npcs.append(actor)
        actor.set_autopilot(True, self._tm.get_port())
        if speed is not None:
            # measured on the 1.0 server: the TM's desired speed is km/h, not m/s as the
            # PythonAPI docstring suggests (8.0 gave a steady 2.19 m/s = 8 km/h)
            self._tm.set_desired_speed(actor, 3.6 * float(speed))
        return actor

    def brake_npc(self, actor, brake: float = 1.0) -> None:
        """Autopilot off + pedal brake: the lead-brake case that exercises AEB."""
        actor.set_autopilot(False, self._tm.get_port())
        actor.apply_control(self._carla.VehicleControl(brake=float(brake)))

    def teleport_lateral(self, e_y: float) -> None:
        """Move the ego e_y metres along the right normal at its current pose (height kept).

        Used for the e_y0 starts right after spawn. No tick is issued here, so the caller must
        tick (a settle hold) before reading truth - the body is then dropped onto its wheels.
        """
        if self.vehicle is None or self._carla is None:
            raise RuntimeError("CarlaSession.teleport_lateral: session is closed")
        tf = self.vehicle.get_transform()
        x, y, _ = offset_pose(float(tf.location.x), float(tf.location.y),
                              math.radians(float(tf.rotation.yaw)), float(e_y))
        self.vehicle.set_transform(self._carla.Transform(
            self._carla.Location(x, y, float(tf.location.z)), tf.rotation))

    def apply_control(self, cmd: VehicleControlCmd) -> None:
        """Send one pedal/steer command to the ego actor."""
        if self.vehicle is None or self._carla is None:
            raise RuntimeError("CarlaSession.apply_control: session is closed")
        # the steer -> delta inversion used only when the server has no wheel-angle call;
        # it ignores STEER_RATIO, so it reads high by 1 / ratio; CARLA 1.0 has the call
        self.last_cmd_delta = float(cmd.steer) * math.radians(self.max_steer_deg)
        self.vehicle.apply_control(carla_control(cmd, self._carla))

    def set_lights(self, indicator: str, hazard: bool, brake: bool) -> None:
        """Ego lamps from the arbiter command; sent only when they change."""
        if self.vehicle is None or self._carla is None:
            raise RuntimeError("CarlaSession.set_lights: session is closed")
        lamp, on = self._carla.VehicleLightState, []
        if hazard or indicator == "LEFT":
            on.append(lamp.LeftBlinker)
        if hazard or indicator == "RIGHT":
            on.append(lamp.RightBlinker)
        if brake:
            on.append(lamp.Brake)
        mask = sum(int(x) for x in on)
        if mask != self._lights:
            self.vehicle.set_light_state(lamp(mask))
            self._lights = mask

    def steer_angle_rad(self) -> float:
        """Road-wheel angle of the front axle [rad], > 0 = right.

        Measured from the vehicle's actual front wheels (mean of FL and FR, Ackermann) when
        the server exposes get_wheel_steer_angle; otherwise the last applied command. Which
        one was used is in `steer_source` (logged by the runner).
        """
        if self.vehicle is None:
            raise RuntimeError("CarlaSession.steer_angle_rad: session is closed")
        if self.steer_source != "wheel":
            return self.last_cmd_delta
        loc = self._carla.VehicleWheelLocation
        fl = float(self.vehicle.get_wheel_steer_angle(loc.FL_Wheel))
        fr = float(self.vehicle.get_wheel_steer_angle(loc.FR_Wheel))
        return math.radians(0.5 * (fl + fr))

    # ------------------------------------------------------------------ teardown
    def close(self) -> tuple[str, ...]:
        """Destroy this session's actors, restore the world and TM settings (idempotent)."""
        errors: list[str] = []
        world, settings, tm = self.world, self._settings, self._tm
        weather, self._weather, self._lights = self._weather, None, None
        actors = [self.collision_sensor, *self.npcs, self.vehicle]
        self.collision_sensor, self.npcs, self.vehicle = None, [], None
        self.world = self.map = self._settings = self._tm = None
        self.spawn_transform = None
        for actor in actors:
            if actor is None:
                continue
            try:
                actor.destroy()
            except Exception as exc:                 # one bad actor must not leak the rest
                errors.append(f"destroy {getattr(actor, 'id', '?')}: {exc!r}")
        if tm is not None:
            try:
                tm.set_synchronous_mode(False)
            except Exception as exc:
                errors.append(f"tm asynchronous: {exc!r}")
        if world is not None and weather is not None:
            try:
                world.set_weather(weather)
            except Exception as exc:
                errors.append(f"weather restore: {exc!r}")
        if world is not None and settings is not None:
            try:
                settings.synchronous_mode = False    # never leave the server frozen
                world.apply_settings(settings)
            except Exception as exc:
                errors.append(f"world asynchronous: {exc!r}")
        self.cleanup_errors = tuple(errors)
        return self.cleanup_errors
