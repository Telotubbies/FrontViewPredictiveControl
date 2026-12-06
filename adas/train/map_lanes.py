"""Dump the HD-map lane centre lines of a town (2 m spacing) for the trajectory predictor.

  python -m adas.train.map_lanes --map Town03_Opt --out ~/fvpc_data/map_lanes/Town03_Opt.npz
The file holds polylines (N, 2) as arrays 'l0', 'l1', ... in world coordinates (the stack frame)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    a = ap.parse_args(argv)
    import carla
    c = carla.Client(a.host, a.port)
    c.set_timeout(60)
    w = c.get_world()
    if a.map.lower() not in w.get_map().name.lower():
        w = c.load_world(a.map)
    groups = defaultdict(list)
    for wp in w.get_map().generate_waypoints(2.0):
        if wp.lane_type == carla.LaneType.Driving:
            groups[(wp.road_id, wp.section_id, wp.lane_id)].append((wp.s, wp.transform.location.x, wp.transform.location.y))
    lines = {}
    for i, (_k, v) in enumerate(sorted(groups.items())):
        v.sort()
        arr = np.array([[x, y] for _s, x, y in v])
        if len(arr) >= 2:
            lines[f"l{i}"] = arr.astype(np.float32)
    Path(a.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(a.out).expanduser(), **lines)
    print(f"{a.map}: {len(lines)} lanes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
