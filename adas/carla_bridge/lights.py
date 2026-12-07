"""Traffic lights of the route and their live state, from the OpenDRIVE map and the simulator.

[SIM-CARLA] simulator truth, not a detection. Light ids are the OpenDRIVE signal ids
(Landmark.id == TrafficLight.get_opendrive_id()); the same id recurs every lap.
"""
from __future__ import annotations

import itertools
import logging
import math

import numpy as np

from adas.carla_bridge.bridge import branch_choice
from adas.perception.light_cam import classify_light, head_box, pick_head
from adas.planning.signals import LightColor, SignalObs
from adas.road.path import Path
from adas.viz.camera_math import intrinsics

log_ = logging.getLogger("adas.carla_bridge.lights")
BOX_FAR_M = 15.0                     # [m] a light box further than this from its actor is not world

TRAFFIC_LIGHT_LANDMARK = "1000001"   # OpenDRIVE signal type of a traffic light
LANE_E_Y_MAX = 2.0                   # [m] a light further off the path is on another branch
LOOK_BEHIND_M = 5.0                  # [m] keep a light just crossed so ran_red sees its colour
DUPLICATE_M = 25.0                   # [m] one light seen twice (stations 727 and 731): keep the lowest
_COLORS = {"Red": LightColor.RED, "Yellow": LightColor.YELLOW, "Green": LightColor.GREEN}


def _merge(found: list[tuple[str, float]]) -> tuple[tuple[str, float], ...]:
    kept: list[tuple[str, float]] = []
    for lid, s in sorted(found, key=lambda f: (f[0], f[1])):
        if not (kept and kept[-1][0] == lid and s - kept[-1][1] < DUPLICATE_M):
            kept.append((lid, s))
    return tuple(sorted(kept, key=lambda f: f[1]))


def route_lights(path: Path, waypoint, step: float = 20.0,
                 look: float = 40.0, walk: float = 1.0) -> tuple[tuple[str, float], ...]:
    """(OpenDRIVE light id, stop station) along the path, one per light and lap.

    Walks the lane from `waypoint` like path_along_lane (not map.get_waypoint at a junction, so
    the lights belong to our branch) in `walk` steps, the path's own spacing so that a junction
    takes the same branch, and asks every `step` metres for the lights `look` ahead.
    shortcut: the station is the landmark's own s (about the junction entry), not the painted
    stop line; take the line from the signal's stop waypoints before any use outside simulation.
    """
    found: list[tuple[str, float]] = []
    wp, walked, queried = waypoint, 0.0, -step
    while walked <= path.length:
        loc = wp.transform.location
        q = path.project(float(loc.x), float(loc.y), 0.0, walked).s
        if walked - queried >= step:
            queried = walked
            for mark in wp.get_landmarks_of_type(look, TRAFFIC_LIGHT_LANDMARK, False):
                at = mark.waypoint.transform.location
                hit = path.project(float(at.x), float(at.y), 0.0, q + mark.distance)
                if abs(hit.e_y) < LANE_E_Y_MAX:
                    found.append((str(mark.id), q + float(mark.distance)))
        nxt = wp.next(walk)
        if not nxt:
            break
        wp, walked = branch_choice(nxt, wp), walked + walk
    return _merge(found)


def light_states(world, lights: tuple[tuple[str, float], ...], s_front: float,
                 d_look: float) -> tuple[SignalObs, ...]:
    """The lights ahead within d_look with their colour; an id the server lacks is UNKNOWN."""
    ahead = [(lid, s) for lid, s in lights if s_front - LOOK_BEHIND_M <= s <= s_front + d_look]
    if not ahead:
        return ()
    live = {str(a.get_opendrive_id()): a
            for a in world.get_actors().filter("traffic.traffic_light*")}
    out = []
    for lid, s in ahead:
        light = live.get(lid)
        name = getattr(light.get_state(), "name", "") if light is not None else ""
        out.append(SignalObs(lid, s, _COLORS.get(name, LightColor.UNKNOWN)))
    return tuple(out)


def boxes_to_corners(box) -> np.ndarray:
    """(8,3) world corners of a carla.BoundingBox given in world frame (centre, half extent, yaw).

    CARLA docs (python_api.md, carla.BoundingBox): location = centre, extent = half size per axis,
    rotation = orientation; they do not say which frame get_light_boxes() uses. LightEye treats
    the box as world frame and raises when its centre is far from the light actor.
    """
    r = box.rotation
    cp, sp = math.cos(math.radians(r.pitch)), math.sin(math.radians(r.pitch))
    cy, sy = math.cos(math.radians(r.yaw)), math.sin(math.radians(r.yaw))
    cr, sr = math.cos(math.radians(r.roll)), math.sin(math.radians(r.roll))
    rot = np.array([[cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
                    [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
                    [sp, -cp * sr, cp * cr]])
    e = np.array([box.extent.x, box.extent.y, box.extent.z])
    local = np.array([[sx, sy_, sz] for sx, sy_, sz in itertools.product((-1, 1), repeat=3)]) * e
    c = np.array([box.location.x, box.location.y, box.location.z])
    return local @ rot.T + c


class LightEye:
    """Map-assisted colour reading of the nearest light ahead from the ego camera image.

    [SIM-CARLA] not a detector: the simulator tells where the head is (get_light_boxes), the
    image only says which lamp is lit. The reading goes to the log, never to WorldObs.signals.
    The image is the one of exactly `frame` (SensorRig.take), projected with the camera pose
    captured with it; the light state used for comparison is the one of that same snapshot.
    """

    def __init__(self, rig, world, fov: float) -> None:
        self.rig, self._world, self._fov = rig, world, fov
        self.trace: list[tuple[str, float]] = []   # one (colour, conf) row per look() call
        self.errors, self.last_error = 0, ""

    def look(self, frame: int | None, signals: tuple[SignalObs, ...], s_front: float,
             d_look: float) -> None:
        ahead = [o for o in signals if s_front <= o.s_stop <= s_front + d_look]
        if not ahead:
            self.trace.append(("", math.nan))
            return
        target = min(ahead, key=lambda o: o.s_stop)
        try:
            col, conf = self._read(frame, target.light_id)
        except Exception as exc:                   # one bad frame must not stop the drive
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            log_.warning("light camera error %d: %s", self.errors, self.last_error)
            col, conf = LightColor.UNKNOWN, 0.0
        self.trace.append((col.value, float(conf)))

    def _read(self, frame: int | None, light_id: str) -> tuple[LightColor, float]:
        image = self.rig.take(frame) if frame is not None else None
        if image is None:
            return LightColor.UNKNOWN, 0.0
        actor = next((a for a in self._world.get_actors().filter("traffic.traffic_light*")
                      if str(a.get_opendrive_id()) == light_id), None)
        if actor is None:
            return LightColor.UNKNOWN, 0.0
        here = actor.get_location()
        heads = [boxes_to_corners(b) for b in actor.get_light_boxes()]
        for h in heads:
            c = h.mean(axis=0)
            if math.dist(c, (here.x, here.y, here.z)) > BOX_FAR_M:
                raise ValueError(f"light box {BOX_FAR_M:.0f} m+ far from its actor: not world frame?")
        height, width = image.rgb.shape[:2]
        k = intrinsics(width, height, self._fov)
        i = pick_head(heads, image.cam_to_world, k, width, height)
        if i is None:
            return LightColor.UNKNOWN, 0.0
        box = head_box(heads[i], image.cam_to_world, k, width, height)
        return (LightColor.UNKNOWN, 0.0) if box is None else classify_light(image.rgb, box)
