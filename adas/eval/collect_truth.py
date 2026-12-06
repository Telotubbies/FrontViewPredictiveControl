"""Record synchronous CARLA frames with truth for the perception exit numbers (run on PC B).

One session = one town + weather + ego spawn; ~84 frames at 5 Hz (every 4th tick of dt 0.05) of an
autopilot ego among NPC vehicles and walkers. Per frame <out>/<session>/NNNN.npz holds rgb, depth (m),
semantic tags and a JSON `meta` (ego pose, actor boxes, map lane boundaries, traffic lights).
The three cameras share one pose (CAM_X, CAM_Z on the ego). Hold-out spawns are refused.
Needs a running CARLA server; the caller owns the PC B lock (see pcb-rules.md).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random

import numpy as np

from adas.carla_bridge.sensors import FrameBuffer, _matrix

HOLDOUT = {"Town03": 10, "Town04": 60, "Town05": 20, "Town10HD": 20}   # spawn indices never used
DT, EVERY, WARMUP_TICKS, LANE_AHEAD_M = 0.05, 4, 80, 60
W, H, FOV, CAM_X, CAM_Z, RANGE_M = 1280, 720, 90.0, 1.5, 1.6, 80.0


def town_key(town: str) -> str:
    return town.split("_")[0]


def _depth_m(image) -> np.ndarray:
    b = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4).astype(np.float32)
    return ((b[:, :, 2] + b[:, :, 1] * 256.0 + b[:, :, 0] * 65536.0) / (2 ** 24 - 1) * 1000.0).astype(np.float16)


def _lane_side(carla, wp, ahead: int):
    """Left/right boundary points of the lane from 6 m behind wp to `ahead` m in front.

    Follows the successor closest to the starting heading; `branch` is True when the lane forks or
    turns by more than 20 deg within the stretch (the path is then ambiguous for a lane metric)."""
    back = wp.previous(6.0)
    wp = back[0] if back else wp
    ref = wp.transform.rotation.yaw
    left, right, branch = [], [], False
    for _ in range(ahead + 7):
        rv, loc, hw = wp.transform.get_right_vector(), wp.transform.location, wp.lane_width / 2.0
        left.append([loc.x - rv.x * hw, loc.y - rv.y * hw])
        right.append([loc.x + rv.x * hw, loc.y + rv.y * hw])
        nxt = wp.next(1.0)
        if not nxt:
            break
        branch |= len(nxt) > 1
        wp = min(nxt, key=lambda c: abs(((c.transform.rotation.yaw - ref) + 180) % 360 - 180))
        branch |= abs(((wp.transform.rotation.yaw - ref) + 180) % 360 - 180) > 20.0
    return {"left": left, "right": right, "branch": bool(branch)}


def lanes_near(carla, cmap, loc) -> dict:
    wp = cmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    out = {"ego": _lane_side(carla, wp, LANE_AHEAD_M)}
    for name, nb in (("adj_left", wp.get_left_lane()), ("adj_right", wp.get_right_lane())):
        ok = nb is not None and nb.lane_type == carla.LaneType.Driving
        out[name] = _lane_side(carla, nb, LANE_AHEAD_M) if ok else {"left": [], "right": [], "branch": True}
    return out


def map_centrelines(carla, cmap) -> list:
    """Driving-lane centrelines [[x, y], ...] oriented along travel, for prediction."""
    groups: dict = {}
    for w in cmap.generate_waypoints(2.0):
        if w.lane_type == carla.LaneType.Driving:
            groups.setdefault((w.road_id, w.section_id, w.lane_id), []).append(w)
    lines = []
    for (_, _, lane_id), ws in groups.items():
        ws.sort(key=lambda w: w.s)
        pts = [[w.transform.location.x, w.transform.location.y] for w in ws]
        if len(pts) >= 2:
            lines.append(pts if lane_id < 0 else pts[::-1])
    return lines


def actor_truth(a, ego_id: int) -> dict:
    tf, bb, v = a.get_transform(), a.bounding_box, a.get_velocity()
    c = tf.transform(bb.location)
    return {"id": a.id, "type": a.type_id, "cls": "walker" if a.type_id.startswith("walker") else "vehicle",
            "c": [c.x, c.y, c.z], "ext": [bb.extent.x, bb.extent.y, bb.extent.z],
            "yaw_deg": tf.rotation.yaw, "v": [v.x, v.y], "is_ego": a.id == ego_id}


def lights_near(world, ego_loc) -> list:
    out = []
    for tl in world.get_actors().filter("traffic.traffic_light*"):
        if tl.get_location().distance(ego_loc) > RANGE_M:
            continue
        try:
            stops = [[w.transform.location.x, w.transform.location.y, w.transform.location.z]
                     for w in tl.get_stop_waypoints()]
        except Exception:
            stops = []
        loc = tl.get_location()
        out.append({"id": tl.id, "state": str(tl.get_state()), "loc": [loc.x, loc.y, loc.z], "stops": stops})
    return out


def frame_meta(carla, world, cmap, ego, frame: int, t: float, cam_to_world, session: dict) -> dict:
    tf, v, loc = ego.get_transform(), ego.get_velocity(), ego.get_location()
    actors = [actor_truth(a, ego.id) for a in list(world.get_actors().filter("vehicle.*"))
              + list(world.get_actors().filter("walker.pedestrian.*"))
              if a.get_location().distance(loc) <= RANGE_M]
    return {"frame": frame, "t": t, **session, "cam_to_world": cam_to_world.tolist(),
            "ego": {"id": ego.id, "x": tf.location.x, "y": tf.location.y, "z": tf.location.z,
                    "yaw_deg": tf.rotation.yaw, "vx": v.x, "vy": v.y, "speed": math.hypot(v.x, v.y)},
            "actors": actors, "lanes": lanes_near(carla, cmap, loc), "lights": lights_near(world, loc)}


class Rig:
    """RGB + depth + semantic cameras at one pose on the ego; frames matched by CARLA frame id."""

    def __init__(self, carla, world, ego):
        self.bufs = {k: FrameBuffer() for k in ("rgb", "depth", "seg")}
        self.actors = []
        lib, tf = world.get_blueprint_library(), carla.Transform(carla.Location(x=CAM_X, z=CAM_Z))
        for kind, bp_id, fn in (("rgb", "sensor.camera.rgb", self._rgb), ("depth", "sensor.camera.depth", self._depth),
                                ("seg", "sensor.camera.semantic_segmentation", self._seg)):
            bp = lib.find(bp_id)
            for k, val in (("image_size_x", W), ("image_size_y", H), ("fov", FOV), ("sensor_tick", 0.0)):
                bp.set_attribute(k, str(val))
            a = world.spawn_actor(bp, tf, attach_to=ego)
            a.listen(fn)
            self.actors.append(a)

    def _rgb(self, im):
        b = np.frombuffer(im.raw_data, np.uint8).reshape(im.height, im.width, 4)
        self.bufs["rgb"].put(im.frame, (b[:, :, 2::-1].copy(), _matrix(im.transform)))

    def _depth(self, im):
        self.bufs["depth"].put(im.frame, _depth_m(im))

    def _seg(self, im):
        b = np.frombuffer(im.raw_data, np.uint8).reshape(im.height, im.width, 4)
        self.bufs["seg"].put(im.frame, b[:, :, 2].copy())

    def take(self, frame: int):
        got = {k: buf.take(frame, 10.0) for k, buf in self.bufs.items()}
        return None if any(v is None for v in got.values()) else got

    def close(self):
        for a in self.actors:
            for fn in (a.stop, a.destroy):
                try:
                    fn()
                except Exception:
                    pass


def spawn_traffic(carla, client, world, cmap, tm_port, rng, ego_idx, n_veh, n_walk):
    """NPC cars on autopilot and walkers; returns (actor ids to destroy, walker controllers)."""
    lib, pts = world.get_blueprint_library(), cmap.get_spawn_points()
    skip = {ego_idx, HOLDOUT.get(town_key(cmap.name.split("/")[-1]), -1)}
    idx = [i for i in range(len(pts)) if i not in skip]
    rng.shuffle(idx)
    cars = [b for b in lib.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]
    ids = []
    for i in idx[: n_veh * 2]:
        if len(ids) >= n_veh:
            break
        bp = rng.choice(cars)
        bp.set_attribute("role_name", "autopilot")
        a = world.try_spawn_actor(bp, pts[i])
        if a is not None:
            a.set_autopilot(True, tm_port)
            ids.append(a.id)
    walkers, ctrls = [], []
    for _ in range(n_walk):
        loc = world.get_random_location_from_navigation()
        if loc is None:
            continue
        w = world.try_spawn_actor(rng.choice(list(lib.filter("walker.pedestrian.*"))), carla.Transform(loc))
        if w is not None:
            walkers.append(w)
    ctl_bp = lib.find("controller.ai.walker")
    for w in walkers:
        ctrls.append(world.spawn_actor(ctl_bp, carla.Transform(), w))
    world.tick()
    for c in ctrls:
        c.start()
        c.go_to_location(world.get_random_location_from_navigation())
        c.set_max_speed(1.2 + rng.random() * 0.6)
    return ids + [w.id for w in walkers], ctrls


def record(a) -> str:
    import carla
    client = carla.Client(a.host, a.port)
    client.set_timeout(120.0)
    world = client.load_world(a.town)
    key = town_key(a.town)
    if HOLDOUT.get(key) == a.spawn:
        raise SystemExit(f"{key} spawn {a.spawn} is a hold-out spawn; refusing")
    sess = f"{key}_{a.weather}_s{a.spawn}"
    out = os.path.join(a.out, sess)
    os.makedirs(out, exist_ok=True)
    old = world.get_settings()
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, DT
    world.apply_settings(s)
    tm = client.get_trafficmanager(a.tm_port)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(a.seed)
    world.set_weather(getattr(carla.WeatherParameters, a.weather))
    cmap, rng = world.get_map(), random.Random(a.seed)
    ids, ctrls, rig, ego, models = [], [], None, None, None
    try:
        with open(os.path.join(out, "lanes_map.json"), "w") as f:
            json.dump(map_centrelines(carla, cmap), f)
        ego = world.spawn_actor(world.get_blueprint_library().find("vehicle.tesla.model3"),
                                cmap.get_spawn_points()[a.spawn])
        ego.set_autopilot(True, a.tm_port)
        tm.vehicle_percentage_speed_difference(ego, 10.0)
        ids, ctrls = spawn_traffic(carla, client, world, cmap, a.tm_port, rng, a.spawn, a.npc, a.walkers)
        rig = Rig(carla, world, ego)
        if a.yolo:
            from adas.eval.perception_acc import Models
            models = Models(a.yolo)
        for _ in range(WARMUP_TICKS):
            world.tick()
        lat, n = [], 0
        for tick in range(a.frames * EVERY):
            frame = world.tick()
            if tick % EVERY:
                continue
            got = rig.take(frame)
            if got is None:
                print(f"{sess}: missing sensor data for frame {frame}", flush=True)
                continue
            rgb, c2w = got["rgb"]
            meta = frame_meta(carla, world, cmap, ego, frame, tick * DT, c2w, {"session": sess, "town": key, "weather": a.weather})
            np.savez_compressed(os.path.join(out, f"{n:04d}.npz"), rgb=rgb, depth=got["depth"], seg=got["seg"], meta=json.dumps(meta))
            if models is not None:
                from adas.eval.perception_acc import time_models
                lat.append((n, *time_models(models, rgb)))
            n += 1
        if lat:
            with open(os.path.join(out, "latency.csv"), "w") as f:
                f.write("idx,yolo_ms,depth_ms\n" + "".join(f"{i},{y:.3f},{d:.3f}\n" for i, y, d in lat))
        print(f"{sess}: {n} frames", flush=True)
    finally:
        if rig:
            rig.close()
        for c in ctrls:
            try:
                c.stop()
            except Exception:
                pass
        client.apply_batch([carla.command.DestroyActor(i) for i in ids + [c.id for c in ctrls] + ([ego.id] if ego else [])])
        world.tick()
        world.apply_settings(old)
        tm.set_synchronous_mode(False)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m adas.eval.collect_truth")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--town", required=True)
    ap.add_argument("--weather", default="ClearNoon")
    ap.add_argument("--spawn", type=int, required=True)
    ap.add_argument("--frames", type=int, default=84)
    ap.add_argument("--npc", type=int, default=25)
    ap.add_argument("--walkers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--yolo", default="", help="yolo26n engine/pt: also time yolo + depth per recorded frame")
    record(ap.parse_args(argv))


if __name__ == "__main__":
    main()
