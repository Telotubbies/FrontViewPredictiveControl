"""Offline multi-task CARLA data collection for the REAL-config models (truth = LABELS only).

One drive (TM autopilot ego in traffic + pedestrians, weather preset, spawn index) yields
  lidar/NNNNN.npz   LiDAR points (sensor frame, float16) + 3D boxes (sensor frame) + ego world pose
  rgb/NNNNN.jpg     front camera image (+ cam_to_world in the lidar npz)
  seg/NNNNN.png     semantic tags of the same camera pose (tag 24 = road lines: lane-marking labels)
  tracks.npz        every vehicle / walker pose + velocity at 20 Hz (trajectory prediction)
  lanes/NNNNN.npz   HD-map lane centre lines ahead of the ego (lane labels for the lane detector)
  lights/NNNNN.npz  traffic-light head boxes (world) + state (traffic-light detector/classifier)
Spawns and weather differ from the eval routes (`adas/eval/routes_v1.json` spawns, incl. holdout, are
excluded); NEVER point this at a holdout route. Datasets live in ~/fvpc_data (outside git).

  python -m adas.train.collect --map Town03_Opt --seed 1 --seconds 120 --out ~/fvpc_data/det/Town03_s1
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np

from adas.carla_bridge.sensors import FrameBuffer, SensorConfig

log = logging.getLogger("adas.train.collect")
WEATHERS = ("CloudyNoon", "WetNoon", "SoftRainNoon", "ClearSunset", "WetCloudySunset", "CloudySunset",
            "MidRainyNoon", "ClearNight")
ROUTES = Path(__file__).resolve().parents[1] / "eval" / "routes_v1.json"
REC_EVERY = 4              # ticks between records (5 Hz)
RANGE_M = 70.0
CLASSES = {"vehicle": 0, "walker": 1}


def eval_spawns(town: str) -> set[int]:
    """Spawn indices used by any eval route (holdout included) of the town: never driven from."""
    rs = json.loads(ROUTES.read_text())
    return {int(r["spawn"]) for r in rs if r["town"].split("_")[0][:6] == town.split("_")[0][:6]} | \
           {int(r["end_spawn"]) for r in rs if r["town"].split("_")[0][:6] == town.split("_")[0][:6]
            and r.get("end_spawn") is not None}


def _spawn_walkers(world, carla, n: int, rng) -> list:
    bps = world.get_blueprint_library().filter("walker.pedestrian.*")
    ctrl_bp = world.get_blueprint_library().find("controller.ai.walker")
    actors = []
    for _ in range(n):
        loc = world.get_random_location_from_navigation()
        if loc is None:
            continue
        bp = bps[int(rng.integers(len(bps)))]
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        w = world.try_spawn_actor(bp, carla.Transform(loc))
        if w is None:
            continue
        c = world.spawn_actor(ctrl_bp, carla.Transform(), attach_to=w)
        actors.append((w, c))
    return actors


def _lane_lines(sess, ego_tf, carla) -> dict:
    """Centre lines (world xyz, 2 m spacing, 0..90 m ahead) of the ego lane and its driving neighbours."""
    m = sess.map
    wp = m.get_waypoint(ego_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    out = {}
    for name, w in (("left", wp.get_left_lane()), ("ego", wp), ("right", wp.get_right_lane())):
        if w is None or w.lane_type != carla.LaneType.Driving or (name != "ego" and w.lane_id * wp.lane_id < 0):
            continue
        pts, cur = [], w
        for _ in range(45):
            t = cur.transform
            pts.append([t.location.x, t.location.y, t.location.z, cur.lane_width])
            nxt = cur.next(2.0)
            if not nxt:
                break
            cur = min(nxt, key=lambda c: abs(((c.transform.rotation.yaw - t.rotation.yaw + 180) % 360) - 180))
        out[name] = np.array(pts, np.float32)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--npc", type=int, default=40)
    ap.add_argument("--walkers", type=int, default=25)
    ap.add_argument("--weather", default=None)
    ap.add_argument("--no-rgb", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import cv2
    from adas.carla_bridge.bridge import CarlaSession
    rng = np.random.default_rng(a.seed)
    out = Path(a.out).expanduser()
    for d in ("lidar", "rgb", "seg", "lanes", "lights"):
        (out / d).mkdir(parents=True, exist_ok=True)
    cfg = SensorConfig()
    weather = a.weather or WEATHERS[a.seed % len(WEATHERS)]
    bad = eval_spawns(a.map)
    with CarlaSession(a.host, a.port, a.map, dt=cfg.dt, spawn_index=0, npc_count=0, weather=weather,
                      seed=a.seed) as sess0:
        n_sp = len(sess0.map.get_spawn_points())
    cand = [i for i in range(n_sp) if i not in bad]
    spawn = int(rng.choice(cand))
    log.warning("%s weather=%s spawn=%d (excluded eval spawns: %d)", a.map, weather, spawn, len(bad))
    with CarlaSession(a.host, a.port, a.map, dt=cfg.dt, spawn_index=spawn, npc_count=0, weather=weather,
                      seed=a.seed) as sess:
        carla, world, client = sess.carla, sess.world, sess.client
        tm = client.get_trafficmanager(sess.port + 6100 + a.seed % 50)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(a.seed)
        npcs = []
        pts = [p for i, p in enumerate(sess.map.get_spawn_points()) if i != spawn]
        rng.shuffle(pts)
        bps = world.get_blueprint_library().filter("vehicle.*")
        bps = [b for b in bps if int(b.get_attribute("number_of_wheels")) == 4]
        for p in pts[: a.npc]:
            v = world.try_spawn_actor(bps[int(rng.integers(len(bps)))], p)
            if v is not None:
                v.set_autopilot(True, tm.get_port())
                tm.vehicle_percentage_speed_difference(v, float(rng.uniform(-20, 30)))
                npcs.append(v)
        sess.vehicle.set_autopilot(True, tm.get_port())
        tm.vehicle_percentage_speed_difference(sess.vehicle, float(rng.uniform(-10, 20)))
        walkers = _spawn_walkers(world, carla, a.walkers, rng)
        world.tick()
        for w, c in walkers:
            c.start()
            c.go_to_location(world.get_random_location_from_navigation())
            c.set_max_speed(float(rng.uniform(1.0, 2.0)))
        lbuf, cbuf = FrameBuffer(), FrameBuffer()
        lbp = world.get_blueprint_library().find("sensor.lidar.ray_cast")
        for k, v in dict(channels=cfg.channels, range=cfg.range_m, points_per_second=cfg.points_per_second,
                         rotation_frequency=1.0 / cfg.dt).items():
            lbp.set_attribute(k, str(v))
        lid = world.spawn_actor(lbp, carla.Transform(carla.Location(z=cfg.lidar_z)), attach_to=sess.vehicle)
        lid.listen(lambda s: lbuf.put(s.frame, (np.frombuffer(s.raw_data, np.float32).reshape(-1, 4).copy(),
                                                np.array(s.transform.get_matrix(), float))))
        cam = None
        if not a.no_rgb:
            cbp = world.get_blueprint_library().find("sensor.camera.rgb")
            for k, v in dict(image_size_x=cfg.width, image_size_y=cfg.height, fov=cfg.fov).items():
                cbp.set_attribute(k, str(v))
            cam = world.spawn_actor(cbp, carla.Transform(carla.Location(x=cfg.cam_x, z=cfg.cam_z)),
                                    attach_to=sess.vehicle)
            cam.listen(lambda im: cbuf.put(im.frame, (np.frombuffer(im.raw_data, np.uint8).reshape(
                im.height, im.width, 4)[:, :, :3].copy(), np.array(im.transform.get_matrix(), float))))
        sbuf, seg = FrameBuffer(), None
        if cam is not None:
            sbp = world.get_blueprint_library().find("sensor.camera.semantic_segmentation")
            for k, v in dict(image_size_x=cfg.width, image_size_y=cfg.height, fov=cfg.fov).items():
                sbp.set_attribute(k, str(v))
            seg = world.spawn_actor(sbp, carla.Transform(carla.Location(x=cfg.cam_x, z=cfg.cam_z)),
                                    attach_to=sess.vehicle)
            seg.listen(lambda im: sbuf.put(im.frame, np.frombuffer(im.raw_data, np.uint8).reshape(
                im.height, im.width, 4)[:, :, 2].copy()))              # CARLA tag is in R
        tracks, n_rec = [], 0
        lights = list(world.get_actors().filter("traffic.traffic_light"))
        n_ticks = int(a.seconds / cfg.dt)
        t0 = time.time()
        for k in range(n_ticks):
            world.tick()
            frame = world.get_snapshot().frame
            vs = [x for x in world.get_actors().filter("vehicle.*")] + [w for w, _ in walkers]
            ego_loc = sess.vehicle.get_transform().location
            for x in vs:
                tf, vel = x.get_transform(), x.get_velocity()
                if tf.location.distance(ego_loc) < 120.0:
                    tracks.append((frame, x.id, 1 if x.type_id.startswith("walker") else 0, tf.location.x,
                                   tf.location.y, math.radians(tf.rotation.yaw), vel.x, vel.y,
                                   1 if x.id == sess.vehicle.id else 0))
            if k < 40 or k % REC_EVERY:
                continue
            got = lbuf.take(frame)
            cm = cbuf.take(frame) if cam is not None else None
            sg = sbuf.take(frame) if seg is not None else None
            if got is None:
                continue
            pts4, M = got
            Minv = np.linalg.inv(M)
            boxes = []
            for x in vs:
                if x.id == sess.vehicle.id:
                    continue
                bb, tf = x.bounding_box, x.get_transform()
                c = tf.transform(bb.location)
                loc = (Minv @ np.array([c.x, c.y, c.z, 1.0]))[:3]
                if math.hypot(loc[0], loc[1]) > RANGE_M:
                    continue
                yaw = math.radians(tf.rotation.yaw - sess.vehicle.get_transform().rotation.yaw)
                vel = x.get_velocity()
                boxes.append([*loc, 2 * bb.extent.x, 2 * bb.extent.y, 2 * bb.extent.z, math.atan2(math.sin(yaw), math.cos(yaw)),
                              CLASSES["walker" if x.type_id.startswith("walker") else "vehicle"], vel.x, vel.y, x.id])
            ego_tf = sess.vehicle.get_transform()
            np.savez_compressed(out / "lidar" / f"{n_rec:05d}.npz", pts=pts4.astype(np.float16),
                                boxes=np.array(boxes, np.float32).reshape(-1, 11), lidar_to_world=M,
                                cam_to_world=cm[1] if cm else np.eye(4), frame=frame, ego=np.array(
                                    [ego_tf.location.x, ego_tf.location.y, math.radians(ego_tf.rotation.yaw)]))
            if cm is not None:
                cv2.imwrite(str(out / "rgb" / f"{n_rec:05d}.jpg"), cm[0], [cv2.IMWRITE_JPEG_QUALITY, 90])
                if sg is not None:
                    cv2.imwrite(str(out / "seg" / f"{n_rec:05d}.png"), sg)
            np.savez_compressed(out / "lanes" / f"{n_rec:05d}.npz", **_lane_lines(sess, ego_tf, carla))
            lrows = []
            for tl in lights:
                if tl.get_transform().location.distance(ego_loc) > 70.0:
                    continue
                for bx in tl.get_light_boxes():
                    lrows.append([bx.location.x, bx.location.y, bx.location.z, bx.extent.x, bx.extent.y, bx.extent.z,
                                  {"Red": 0, "Yellow": 1, "Green": 2}.get(str(tl.get_state()), 3), tl.id,
                                  math.radians(tl.get_transform().rotation.yaw)])
            np.savez_compressed(out / "lights" / f"{n_rec:05d}.npz", boxes=np.array(lrows, np.float32).reshape(-1, 9))
            n_rec += 1
            if n_rec % 100 == 0:
                log.warning("%d records, %.0fs", n_rec, time.time() - t0)
        np.savez_compressed(out / "tracks.npz", tracks=np.array(tracks, np.float64))
        (out / "meta.json").write_text(json.dumps(dict(map=a.map, seed=a.seed, weather=weather, spawn=spawn,
                                                        n_rec=n_rec, npc=len(npcs), walkers=len(walkers))))
        sess.vehicle.set_autopilot(False, tm.get_port())
        tm.set_synchronous_mode(False)
        lid.stop(); lid.destroy()
        if cam is not None:
            cam.stop(); cam.destroy()
        if seg is not None:
            seg.stop(); seg.destroy()
        for w, c in walkers:
            c.stop(); c.destroy(); w.destroy()
        for v in npcs:
            v.destroy()
    log.warning("wrote %d records to %s", n_rec, out)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    raise SystemExit(main())
