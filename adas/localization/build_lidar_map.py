"""Build the offline LiDAR point-cloud map of a CARLA town (truth pose is allowed HERE only).

  venv/bin/python -m adas.localization.build_lidar_map --map Town01_Opt --out ~/fvpc_data/lidar_maps/Town01_Opt.npz

The ego is teleported along `generate_waypoints(step)` of the driving lanes (no NPCs, physics off),
one LiDAR scan per pose is transformed with the sensor's world pose and merged by voxel downsampling.
Holdout routes are never driven; the sweep covers the whole town, like a mapping vehicle would.
"""
from __future__ import annotations

import argparse
import logging
import time

import numpy as np

from adas.carla_bridge.sensors import FrameBuffer, SensorConfig
from adas.localization.lidar_loc import LidarMap, voxel_downsample

log = logging.getLogger("adas.localization.build_lidar_map")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--step", type=float, default=5.0, help="[m] waypoint spacing")
    ap.add_argument("--voxel", type=float, default=0.25)
    ap.add_argument("--range", type=float, default=50.0, help="[m] keep scan points closer than this")
    a = ap.parse_args(argv)
    from adas.carla_bridge.bridge import CarlaSession
    cfg = SensorConfig()
    chunks: list[np.ndarray] = []
    with CarlaSession(a.host, a.port, a.map, dt=cfg.dt, spawn_index=0, npc_count=0) as sess:
        carla, world = sess.carla, sess.world
        buf = FrameBuffer()
        bp = world.get_blueprint_library().find("sensor.lidar.ray_cast")
        for k, v in dict(channels=cfg.channels, range=cfg.range_m, points_per_second=cfg.points_per_second,
                         rotation_frequency=1.0 / cfg.dt).items():
            bp.set_attribute(k, str(v))
        lidar = world.spawn_actor(bp, carla.Transform(carla.Location(z=cfg.lidar_z)), attach_to=sess.vehicle)

        def on_scan(s):
            buf.put(s.frame, (np.frombuffer(s.raw_data, np.float32).reshape(-1, 4).copy(),
                              np.array(s.transform.get_matrix(), float)))
        lidar.listen(on_scan)
        sess.vehicle.set_simulate_physics(False)
        wps = [w for w in sess.map.generate_waypoints(a.step) if w.lane_type == carla.LaneType.Driving]
        log.warning("%s: %d waypoints", a.map, len(wps))
        t0 = time.time()
        for i, w in enumerate(wps):
            tf = w.transform
            tf.location.z += 0.2
            sess.vehicle.set_transform(tf)
            world.tick()
            world.tick()
            got = buf.take(world.get_snapshot().frame)
            if got is None:
                continue
            pts, M = got
            r = np.hypot(pts[:, 0], pts[:, 1])
            pts = pts[(r > 2.5) & (r < a.range)]
            xyz1 = np.concatenate([pts[:, :3].astype(float), np.ones((len(pts), 1))], axis=1)
            chunks.append(voxel_downsample((xyz1 @ M.T)[:, :3], a.voxel).astype(np.float32))
            if i % 200 == 199:
                merged = voxel_downsample(np.concatenate(chunks), a.voxel)
                chunks = [merged]
                log.warning("%d/%d  %d pts  %.0fs", i + 1, len(wps), len(merged), time.time() - t0)
        lidar.stop()
        lidar.destroy()
    m = voxel_downsample(np.concatenate(chunks), a.voxel)
    LidarMap(m).save(a.out)
    log.warning("saved %s: %d points", a.out, len(m))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    raise SystemExit(main())
