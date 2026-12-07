"""CARLA 1.0 world adapter: CARLA truth -> WorldObs for the shared ADAS stack [SIM-CARLA].

The stack (adas/sim/pipeline.py) is unchanged: this module only builds the single input it
consumes per tick, the way adas/sim/runner.py does for the surrogate world.

What is CARLA TRUTH here (privileged, fed to the stack exactly like the surrogate's truth):
  * ego LateralInput from make_lateral_input() on the CARLA lane path (truth projection at the
    rear axle, with the same s_hint tracking the runner uses);
  * ego v, r (body decomposition of the CARLA world velocity / angular velocity), pose;
  * ego road-wheel angle: the ACTUAL front-wheel angle from
    carla.Vehicle.get_wheel_steer_angle (degrees, mean of FL/FR) - the applied command only if
    a build lacks that call (CarlaSession.steer_source says which);
  * actor truths: the N NPC vehicles spawned by the runner plus the optional vulnerable road
    user (VruRig below), converted to ActorTruth with the Frenet station and lateral offset on
    the ego path, speed and acceleration projected on the path tangent, lateral velocity on the
    path normal (feeding the AEB crossing prediction), and length/width from
    bounding_box.extent. A CARLA walker (carla.Walker, blueprint walker.pedestrian.*) is
    ObjectKind.PEDESTRIAN; a bicycle is a carla.Vehicle in CARLA 1.0 (vehicle.gazelle.omafiets)
    and the stack has no cyclist kind, so a cyclist is reported as ObjectKind.VEHICLE;
  * collision: a CARLA collision sensor on the ego latches the flag (physics contact, not a
    geometric gap test);
  * signs: NONE. There is no sign layer in this bridge, so TSR never triggers here;
  * landmarks (loc_mode="est"): SYNTHETIC poles every 25 m alternating +/-4 m off the lane,
    the loc_catalogue density, not a surveyed map.

What is still SURROGATE: perception. measure_lane / measure_objects / measure_landmarks add
their surrogate noise on top of the truth above - there is no camera, no detector and no
tracking-by-detection. A CARLA run therefore does NOT validate perception; it validates the
controllers and the stack logic against CARLA physics and CARLA actors.

NPCs are driven by the CARLA traffic manager in synchronous mode (its own port);
the AEB case takes the closest lead over (autopilot off, full brake). The VRU case
(--vru pedestrian|cyclist) spawns one walker or one bicycle at the side of the ego lane and
drives it across the lane every tick: the walker with carla.WalkerControl, the bicycle with
carla.Actor.set_target_velocity (a constant world-frame velocity vector), both in synchronous
mode. The crossing starts when the ego is (l0 / crossing speed) from the crossing station at
its measured speed, so the VRU reaches the lane centre as the ego arrives. The crossing speed
(5 and 15 km/h), the setback and the 4 s station are PROPOSED test values, not a regulatory test
matrix. [SIM-CARLA, not validated]

Two PROPOSED VRU geometries share this code (vru_plan's t_vis chooses between them):
  * sudden emergence (t_vis = 0, VRU_SETBACK): the VRU waits 1.5 m beyond the ego lane edge and
    starts moving only (l0 / u) before the ego arrives - ~0.8 s for the cyclist. The ego sees a
    stationary obstacle leave its lane-side hold at that instant;
  * visible crossing (t_vis > 0): the VRU starts u * t_vis from the lane centre, i.e. t_vis
    seconds of VRU travel before it reaches the centre, so it is moving (and off to the side)
    well before the ego arrives. Neither set is the Euro NCAP CBNA/CPNC protocol (not read for
    this work) and no conformity is claimed.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace

from adas.carla_bridge.bridge import CarlaSession, EgoTruth, truth_from_carla
from adas.carla_bridge.lights import light_states
from adas.control.common import LateralInput
from adas.core.types import DriverInput, ObjectKind, VehicleParams
from adas.road.path import Frenet, Path
from adas.sim.pipeline import WorldObs
from adas.sim.scenario import Sign
from adas.sim.sensors import ActorTruth, rear_lateral_speed

POLES_SPACING = 25.0        # [m] PROPOSED landmark density for loc_mode="est"
POLES_OFFSET = 4.0          # [m] alternating sides, like the loc_catalogue poles
log = logging.getLogger("adas.carla_bridge.world")

SPEED_LIMIT_LANDMARK = "274"  # OpenDRIVE signal type of a maximum-speed sign
NPC_FIRST_S = 30.0          # [m] first NPC station ahead of the ego
NPC_SPACING_S = 25.0        # [m] station spacing (per lane cycle)
NPC_SPEED = 8.0             # [m/s] desired speed of the autopilot NPCs
LANE_PLAN = (0, 1, -1)      # ego lane, left lane, right lane: cycled over the NPC fleet
DRIVER_SPEED_GAIN = 0.5     # [1/s] driver-model speed hold in STANDBY / MANUAL
STANDSTILL_BAND = 0.1       # [m/s] |v| below this is reported as 0 (see standstill_speed)
VRU_KINDS = ("none", "pedestrian", "cyclist")
VRU_SPEED = {"pedestrian": 5.0 / 3.6, "cyclist": 15.0 / 3.6}   # [m/s] PROPOSED test values
VRU_SETBACK = 1.5           # [m] beyond the ego lane edge, PROPOSED
VRU_START_MIN_V = 0.5       # [m/s] below this the ego's arrival time is not meaningful
# [m] spawn height above the lane surface, MEASURED on the 1.0 server: a walker is refused
# ("collision at spawn position", a 1.8 m capsule centred on the given point) below ~1.0 m and
# the bicycle stands on its wheels at ~0.02 m; both are dropped onto the ground by physics.
VRU_SPAWN_DZ = {"pedestrian": 1.0, "cyclist": 0.02}
PED_BLUEPRINT = "walker.pedestrian.*"        # 1.0 doc: walker.pedestrian.0001
CYC_BLUEPRINT = "vehicle.gazelle.omafiets"   # bicycle, the id used by the shipped 1.0 example
WALKER_CONTROLLER_BLUEPRINT = "controller.ai.walker"
WALKER_PREFIX = "walker."


@dataclass(frozen=True, slots=True)
class EgoTick:
    """One tick of ego truth plus the two measured quantities the stack logs."""
    truth: EgoTruth
    delta: float        # [rad] actual front road-wheel angle, > 0 = right
    a: float            # [m/s^2] measured longitudinal acceleration (body x)


def longitudinal_accel(vehicle, psi: float) -> float:
    """World-frame get_acceleration() projected on the heading: body longitudinal accel."""
    acc = vehicle.get_acceleration()
    return float(acc.x * math.cos(psi) + acc.y * math.sin(psi))


def standstill_speed(v: float, band: float = STANDSTILL_BAND) -> float:
    """Forward-gear body speed: |v| < band is reported as 0.

    CARLA's Chaos physics creeps BACKWARDS by a few cm/s at standstill on a slope (measured on
    Town10HD_Opt spawn 2: v = -0.05 m/s after the settle hold), and the stack's forward-gear
    assumption makes AEB raise on v < 0. The band only removes that standstill creep; a speed
    outside the band is reported as measured, so a real reverse motion stays visible in the log.
    """
    return 0.0 if abs(v) < band else float(v)


def read_ego(session: CarlaSession) -> EgoTick:
    """Current ego truth from CARLA (one transform read, no tick)."""
    tf = session.vehicle.get_transform()
    truth = truth_from_carla(tf.location, tf.rotation.yaw, session.vehicle.get_velocity(),
                             session.vehicle.get_angular_velocity())
    truth = replace(truth, v=standstill_speed(truth.v))
    return EgoTick(truth, session.steer_angle_rad(),
                   longitudinal_accel(session.vehicle, truth.psi))


def bumper_stations(s_rear_axle: float, p: VehicleParams) -> tuple[float, float]:
    """(front, rear) bumper stations of the ego, same overhang as adas/sim/runner.py."""
    overhang = 0.5 * (p.length - p.wheelbase)
    return s_rear_axle + p.wheelbase + overhang, s_rear_axle - overhang


def _tangent(f: Frenet) -> tuple[float, float]:
    return math.cos(f.psi_ref), math.sin(f.psi_ref)


def actor_truth(path: Path, actor, kind: ObjectKind | None = None,
                s_hint: float | None = None, s_ego: float | None = None) -> ActorTruth:
    """One CARLA actor -> ActorTruth on the ego path (station, offset, tangent kinematics).

    `kind` defaults to actor_kind(actor): walkers are PEDESTRIAN, every other actor (a bicycle
    is a carla.Vehicle) is VEHICLE. Use a walker's bounding box for its footprint. `s_hint` is
    passed to the projection; without it the first tick of a looping route can snap far away.
    Without `s_hint`, `s_ego` picks the lap: the pass of the path nearest the ego station.
    """
    tf = actor.get_transform()
    ax, ay = float(tf.location.x), float(tf.location.y)
    if s_hint is None and s_ego is not None:
        s_hint = min(path.stations(ax, ay), key=lambda s: abs(s - s_ego))
    f = path.project(ax, ay, math.radians(float(tf.rotation.yaw)), s_hint)
    tx, ty = _tangent(f)
    nx, ny = -ty, tx                    # right normal of the path (y right, CARLA frame)
    vel, acc = actor.get_velocity(), actor.get_acceleration()
    extent = actor.bounding_box.extent
    length, width = 2.0 * float(extent.x), 2.0 * float(extent.y)
    return ActorTruth(track_id=int(actor.id), s_rear=f.s - 0.5 * length, l=f.e_y,
                      v=float(vel.x * tx + vel.y * ty), a=float(acc.x * tx + acc.y * ty),
                      length=length, width=width,
                      kind=kind if kind is not None else actor_kind(actor),
                      v_l=float(vel.x * nx + vel.y * ny))


def actor_kind(actor) -> ObjectKind:
    """Walker blueprint -> PEDESTRIAN, anything else -> VEHICLE.

    A bicycle is a carla.Vehicle in CARLA 1.0 and ObjectKind has no cyclist member
    (adas/core/types.py ObjectKind: VEHICLE, PEDESTRIAN, SIGN), so a cyclist is a VEHICLE here.
    """
    return (ObjectKind.PEDESTRIAN if str(getattr(actor, "type_id", "")).startswith(WALKER_PREFIX)
            else ObjectKind.VEHICLE)



def truth_gap(actors: tuple[ActorTruth, ...], s_front: float, s_back: float, ego_l: float,
              p: VehicleParams) -> float:
    """True bumper gap to the closest actor in the ego's lateral corridor (inf: none)."""
    gap = math.inf
    for a in actors:
        if abs(a.l - ego_l) >= 0.5 * (a.width + p.width):
            continue
        if a.s_rear >= s_front - 1e-9:
            gap = min(gap, a.s_rear - s_front)
        elif a.s_rear + a.length > s_back:
            gap = min(gap, 0.0)
    return gap


def ego_lane_width(session: CarlaSession) -> float:
    """[m] width of the driving lane under the ego (the VRU setback is measured from its edge)."""
    wp = session.map.get_waypoint(session.vehicle.get_transform().location)
    return float(wp.lane_width)


def synthetic_poles(length: float, spacing: float = POLES_SPACING,
                    offset: float = POLES_OFFSET) -> tuple[tuple[float, float], ...]:
    """Landmarks for loc_mode="est": every `spacing` m, alternating sides +/- offset."""
    if not (length > 0.0 and spacing > 0.0):
        raise ValueError("synthetic_poles: length and spacing must be > 0")
    return tuple((j * spacing, offset if j % 2 else -offset)
                 for j in range(1, int(length // spacing)))


@dataclass(frozen=True, slots=True)
class VruPlan:
    """Where and how a VRU crosses the ego lane, in the ego path frame.

    s is the station where it reaches the lane centre, l0 its lateral start (> 0 = right of the
    centre, so it walks/rides to the left) and u its constant crossing speed.
    """
    s: float          # [m] station of the crossing point on the ego path
    l0: float         # [m] lateral start, > 0 = right of the lane centre
    u: float          # [m/s] constant crossing speed

    @property
    def t_cross(self) -> float:
        """[s] time from crossing start to the lane centre at the constant speed."""
        return self.l0 / self.u


def vru_plan(s_front: float, v_ego: float, ttc: float, l0: float, u: float,
             t_vis: float = 0.0) -> VruPlan:
    """PROPOSED VRU-crossing geometry: the crossing point the ego reaches ttc seconds at v_ego.

    s = s_front + v_ego * ttc, i.e. T seconds of ego travel at the cruise speed. The crossing
    itself is started by crossing_due(), not by a fixed time: every CARLA run begins with the
    ego at rest, so a crossing timed from t = 0 alone would be over before the ego arrives.

    t_vis > 0 replaces l0 with u * t_vis (the visible-crossing geometry): the VRU then starts
    moving t_vis seconds before it reaches the lane centre, so l0 / u == t_vis and it enters the
    lane exactly as the ego arrives. t_vis = 0 keeps the given l0 (sudden emergence).
    """
    if not (v_ego > 0.0 and ttc > 0.0 and l0 > 0.0 and u > 0.0):
        raise ValueError("vru_plan: v_ego, ttc, l0 and u must be > 0")
    if not t_vis >= 0.0 or not math.isfinite(t_vis):
        raise ValueError(f"vru_plan: t_vis must be finite and >= 0, got {t_vis!r}")
    return VruPlan(s_front + v_ego * ttc, u * t_vis if t_vis > 0.0 else l0, u)


def crossing_due(plan: VruPlan, s_front: float, v_ego: float,
                 min_v: float = VRU_START_MIN_V) -> bool:
    """True once the ego is only plan.t_cross seconds from the crossing point.

    Uses the MEASURED ego speed, so the VRU reaches the lane centre as the ego arrives even
    while the ego is still accelerating towards v_set (which the ttc placement assumes).
    """
    if not v_ego > min_v or plan.s <= s_front:
        return False
    return (plan.s - s_front) / v_ego <= plan.t_cross


def vru_lateral_start(lane_width: float, setback: float = VRU_SETBACK) -> float:
    """[m] lateral start of the VRU: the lane edge (half width) plus the setback, right side."""
    if not (lane_width > 0.0 and setback > 0.0):
        raise ValueError("vru_lateral_start: lane_width and setback must be > 0")
    return 0.5 * lane_width + setback


def vru_speed(kind: str) -> float:
    """[m/s] PROPOSED crossing speed of `kind` (pedestrian 5 km/h, cyclist 15 km/h)."""
    if kind not in VRU_SPEED:
        raise ValueError(f"vru_speed: kind must be one of {tuple(VRU_SPEED)}, got {kind!r}")
    return VRU_SPEED[kind]


def vru_spawn_pose(path: Path, plan: VruPlan) -> tuple[float, float, float, float, float]:
    """VRU start pose and crossing direction on `path`: (x, y, yaw_deg, dx, dy).

    The start is l0 metres along the RIGHT normal of the path and the crossing direction is its
    negative (toward the lane centre); yaw faces that same direction.
    """
    pp = path.point_at(plan.s)
    nx, ny = -math.sin(pp.psi), math.cos(pp.psi)
    return (pp.x + plan.l0 * nx, pp.y + plan.l0 * ny, math.degrees(pp.psi - 0.5 * math.pi),
            -nx, -ny)


@dataclass
class VruRig:
    """One vulnerable road user of a run: spawn at the lane side, drive it, destroy it.

    The pedestrian is driven with carla.WalkerControl every tick (speed 0 until the crossing is
    due); the bicycle with carla.Actor.set_target_velocity every tick (a zero vector holds it),
    both in synchronous mode so it advances with world.tick(). The crossing starts on the first
    tick the ego is plan.t_cross seconds from the crossing point and is then latched, so a
    braking ego cannot stop the VRU in the middle of the lane. close() destroys the AI
    controller and the actor it controls, reports failures instead of raising, and is safe to
    call twice.
    """
    session: CarlaSession
    path: Path
    kind: str                        # "pedestrian" | "cyclist"
    plan: VruPlan
    actor: object | None = None
    controller: object | None = None
    started_t: float = math.nan      # [s] tick the crossing started (nan: never)
    trace: list[tuple[float, float, float, float]] = field(default_factory=list)
    cleanup_errors: tuple[str, ...] = ()
    _dir: tuple[float, float] = (0.0, 0.0)

    @property
    def started(self) -> bool:
        """True once the crossing has begun (latched for the rest of the run)."""
        return math.isfinite(self.started_t)

    def spawn(self) -> bool:
        """Spawn the VRU (a walker also gets an unstarted AI controller); False if blocked."""
        carla = self.session.carla
        blueprint = self._blueprint()
        x, y, yaw, dx, dy = vru_spawn_pose(self.path, self.plan)
        self._dir = (dx, dy)
        loc = carla.Location(x, y, self._ground_z(x, y) + VRU_SPAWN_DZ[self.kind])
        self.actor = self.session.world.try_spawn_actor(
            blueprint, carla.Transform(loc, carla.Rotation(yaw=yaw)))
        if self.actor is None:
            return False
        if self.kind == "pedestrian":
            try:
                self.controller = self.session.world.spawn_actor(
                    self._walker_controller(), carla.Transform(), attach_to=self.actor)
            except BaseException:          # the actor is spawned: do not leak it
                self.close()
                raise
        return True

    def _blueprint(self):
        bps = self.session.world.get_blueprint_library()
        pattern = PED_BLUEPRINT if self.kind == "pedestrian" else CYC_BLUEPRINT
        candidates = bps.filter(pattern)
        if not candidates:
            raise RuntimeError(f"VruRig: no blueprint matching {pattern!r}")
        return candidates[0]

    def _walker_controller(self):
        controller = self.session.world.get_blueprint_library().filter(
            WALKER_CONTROLLER_BLUEPRINT)
        if not controller:
            raise RuntimeError(f"VruRig: no blueprint {WALKER_CONTROLLER_BLUEPRINT}")
        return controller[0]

    def _ground_z(self, x: float, y: float) -> float:
        """Lane surface height where the VRU spawns (its nearest driving lane's waypoint)."""
        carla = self.session.carla
        return float(self.session.map.get_waypoint(carla.Location(x, y, 0.0))
                     .transform.location.z)

    def step(self, t: float, s_front: float, v_ego: float) -> None:
        """Drive the VRU for one tick: hold it until the crossing is due, then cross."""
        if self.actor is None:
            return
        if not self.started and crossing_due(self.plan, s_front, v_ego):
            self.started_t = t
        carla = self.session.carla
        u = self.plan.u if self.started else 0.0
        dx, dy = self._dir
        if self.kind == "pedestrian":
            self.actor.apply_control(carla.WalkerControl(
                direction=carla.Vector3D(dx, dy, 0.0), speed=u))
        else:
            self.actor.set_target_velocity(carla.Vector3D(u * dx, u * dy, 0.0))

    def close(self) -> tuple[str, ...]:
        """Destroy the controller and the actor; returns the failures, never raises."""
        errors: list[str] = []
        actor, controller = self.actor, self.controller
        self.actor, self.controller = None, None
        for extra in (controller, actor):
            if extra is None:
                continue
            try:
                extra.destroy()
            except Exception as exc:                 # one bad actor must not leak the other
                errors.append(f"destroy VRU {getattr(extra, 'id', '?')}: {exc!r}")
        self.cleanup_errors = tuple(errors)
        return self.cleanup_errors


def _lane_at(waypoint, side: int, carla):
    """The adjacent DRIVING lane on `side` (-1 right, +1 left) in the same direction."""
    if side == 0:
        return waypoint
    lane = waypoint.get_left_lane() if side > 0 else waypoint.get_right_lane()
    if lane is None or lane.lane_type != carla.LaneType.Driving:
        return None
    return lane if lane.lane_id * waypoint.lane_id > 0 else None


def spawn_npcs(session: CarlaSession, count: int, speed: float = NPC_SPEED) -> tuple[int, ...]:
    """Spawn `count` autopilot NPCs ahead, cycling ego / left / right lane.

    A missing or opposite-direction lane and a blocked spot are skipped (the run continues with
    fewer NPCs; the caller logs the real count). Returns the spawned actor ids.
    """
    if count <= 0:
        return ()
    wp = session.map.get_waypoint(session.vehicle.get_transform().location)
    carla = session.carla
    ids: list[int] = []
    for i in range(int(count)):
        target = _lane_at(wp, LANE_PLAN[i % len(LANE_PLAN)], carla)
        nxt = target.next(NPC_FIRST_S + NPC_SPACING_S * (i // len(LANE_PLAN))) if target else []
        actor = session.spawn_npc(nxt[0].transform, speed) if nxt else None
        if actor is not None:
            ids.append(int(actor.id))
    return tuple(ids)


def route_signs(path: Path, waypoint, length: float) -> tuple[Sign, ...]:
    """OpenDRIVE speed-limit landmarks (type 274) ahead of `waypoint`, as route signs [m/s]."""
    out = set()
    for mark in waypoint.get_landmarks_of_type(length, SPEED_LIMIT_LANDMARK, False):
        unit = {"km/h": 1.0 / 3.6, "mph": 0.44704, "m/s": 1.0}.get(mark.unit)
        if unit is None or not mark.value > 0.0:
            log.warning("speed sign %s skipped: value=%r unit=%r", mark.id, mark.value, mark.unit)
            continue
        loc = mark.waypoint.transform.location        # where the sign applies, on the lane
        for s in path.stations(float(loc.x), float(loc.y)):    # one per lap
            pr = path.project(float(loc.x), float(loc.y), 0.0, s)
            if abs(pr.e_y) < 2.0:                      # other branches and lanes are not ours
                out.add(Sign(round(pr.s, 2), float(mark.value) * unit))
    return tuple(sorted(out, key=lambda sign: sign.s))


@dataclass
class CarlaWorld:
    """The CARLA side of one run: NPC fleet, VRU, collision latch and landmark truth."""
    session: CarlaSession
    path: Path
    p: VehicleParams
    v0: float = 0.0                     # [m/s] ego start speed (the STANDBY driver reference)
    npc: int = 0
    lead_brake_t: float | None = None
    poles: tuple[tuple[float, float], ...] = ()
    signs: tuple[Sign, ...] = ()         # speed limits of the route (route_signs), TSR input
    lights: tuple[tuple[str, float], ...] = ()   # (OpenDRIVE id, station) of the route (--lights)
    d_look: float = 80.0                         # [m] light look-ahead (stack.signal.d_look)
    npc_ids: tuple[int, ...] = ()
    lead_brake: bool = False
    vru: VruRig | None = None            # the VruRig of a --vru run (also in obs.actors)
    _lead: object | None = field(default=None, repr=False)

    def spawn(self) -> tuple[int, ...]:
        """Spawn the NPC fleet (no-op for npc = 0); returns the ids actually spawned."""
        self.npc_ids = spawn_npcs(self.session, self.npc)
        return self.npc_ids

    def brake_lead(self, t: float, s_front: float, ego_l: float) -> bool:
        """At lead_brake_t the closest NPC ahead in the ego lane brakes at full pedal.

        Returns True while the lead is braking. The lead is chosen once (closest at the first
        tick at/after the trigger) so the AEB target cannot switch during the event.
        """
        if self.lead_brake_t is None or t < self.lead_brake_t:
            return False
        if self._lead is None:
            self._lead = self._pick_lead(s_front, ego_l)
            if self._lead is None:
                return False
        self.session.brake_npc(self._lead)
        self.lead_brake = True
        return True

    def _pick_lead(self, s_front: float, ego_l: float) -> object | None:
        best, best_s = None, math.inf
        for actor in self.session.npcs:
            a = actor_truth(self.path, actor, s_ego=s_front)
            if a.s_rear < s_front or abs(a.l - ego_l) >= 0.5 * (a.width + self.p.width):
                continue
            if a.s_rear < best_s:
                best, best_s = actor, a.s_rear
        return best

    def _all_actors(self) -> tuple:
        """NPC vehicles plus the VRU (if spawned): every actor the stack may see."""
        rig = self.vru
        return (*self.session.npcs, *((rig.actor,) if rig is not None and rig.actor else ()))

    def _truth(self, actor, s_ego: float | None = None) -> ActorTruth:
        """ActorTruth of one actor; the VRU is projected near its planned station."""
        rig = self.vru
        hint = rig.plan.s if rig is not None and actor is rig.actor else None
        return actor_truth(self.path, actor, s_hint=hint, s_ego=s_ego)

    def step_vru(self, obs: WorldObs) -> None:
        """Drive the VRU for the tick of `obs` (no-op without --vru)."""
        if self.vru is not None:
            self.vru.step(obs.t, obs.s_front, obs.v)

    def log_vru(self, obs: WorldObs) -> None:
        """Append (t, s_rear, l, gap) of the VRU: gap is inf while it is outside the corridor."""
        if self.vru is None or self.vru.actor is None:
            return
        a = self._truth(self.vru.actor)
        self.vru.trace.append((obs.t, a.s_rear, a.l,
                               truth_gap((a,), obs.s_front, obs.s_back, obs.ego_l, self.p)))

    def obs(self, t: float, k: int, inp: LateralInput, ego: EgoTick) -> WorldObs:
        """One WorldObs from CARLA truth (keyword-only fields: pipeline.py evolves)."""
        actors = tuple(self._truth(actor, inp.rear.s) for actor in self._all_actors())
        s_front, s_back = bumper_stations(inp.rear.s, self.p)
        solid_left, solid_right = self._solid_lines()
        return WorldObs(
            t=t, k=k, truth=inp, v=ego.truth.v, r=ego.truth.r, delta=ego.delta,
            pose=(ego.truth.x, ego.truth.y, ego.truth.psi), actors=actors, signs=self.signs,
            poles=self.poles, s_front=s_front, s_back=s_back, ego_l=inp.rear.e_y,
            collided=self.session.collided, driver=DriverInput(engage_request=True),
            delta_driver=0.0, a_driver=DRIVER_SPEED_GAIN * (self.v0 - ego.truth.v),
            v_y_rear=rear_lateral_speed(ego.truth.v_y, ego.truth.r, self.p),
            solid_left=solid_left, solid_right=solid_right,
            signals=light_states(self.session.world, self.lights, s_front,
                                 self.d_look) if self.lights else ())

    def _solid_lines(self) -> tuple[bool, bool]:
        """(left, right) True where the CARLA lane marking does not permit a lane change."""
        wp = self.session.map.get_waypoint(self.session.vehicle.get_transform().location)
        ok = self.session.carla.LaneChange
        allowed = wp.lane_change
        return allowed not in (ok.Left, ok.Both), allowed not in (ok.Right, ok.Both)
