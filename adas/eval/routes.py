"""P4 route suite: >= 30 routes over six towns, 300-900 m, with turns or junctions.

A route is (town, start spawn, walked length): the lane walk of run_carla (branch_choice at every
fork), so the suite is exactly what `--spawn-index S --path-length L` drives. The end spawn and
the planner check come from route_adapter.plan_lane_route on the real map.
Pure helpers (walk_stats, pick) are tested without CARLA; `build` needs a server.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

TOWNS = ("Town01_Opt", "Town02_Opt", "Town03_Opt", "Town04_Opt", "Town05_Opt", "Town10HD_Opt")
HOLDOUT = {"Town03_Opt": 10, "Town04_Opt": 60, "Town05_Opt": 20, "Town10HD_Opt": 20}
PER_TOWN = 6                 # 36 suite routes + 4 hold-out routes
LEN_MIN_M, LEN_MAX_M = 300.0, 900.0
TURN_MIN_DEG = 45.0          # a route "has a turn" when the heading changes this much in total
STEP_M = 2.0


def walk_stats(samples) -> dict:
    """samples: (is_junction, yaw_deg) along the walk -> {junction, turn_deg (total |dyaw|)}."""
    turn, prev = 0.0, None
    for _, yaw in samples:
        if prev is not None:
            turn += abs((yaw - prev + 180.0) % 360.0 - 180.0)
        prev = yaw
    return {"junction": any(j for j, _ in samples), "turn_deg": turn}


def pick(town: str, cands: list[dict], n: int, holdout: set[int], seed: int) -> list[dict]:
    ok = [c for c in cands if c["spawn"] not in holdout and LEN_MIN_M <= c["length_m"] <= LEN_MAX_M
          and (c["junction"] or c["turn_deg"] >= TURN_MIN_DEG)]
    ok.sort(key=lambda c: c["spawn"])
    rng = random.Random(f"{town}:{seed}")
    return sorted(rng.sample(ok, min(n, len(ok))), key=lambda c: c["spawn"])


def candidate(carla_map, spawn: int, tf) -> dict:
    """Walk the lane from spawn `spawn` up to LEN_MAX_M; the walk is what run_carla follows."""
    from adas.carla_bridge.bridge import branch_choice
    wp = carla_map.get_waypoint(tf.location)
    samples, d, end = [(wp.is_junction, wp.transform.rotation.yaw)], 0.0, wp
    while d < LEN_MAX_M:
        nxt = end.next(STEP_M)
        if not nxt:
            break
        end = branch_choice(nxt, end)
        d += STEP_M
        samples.append((end.is_junction, end.transform.rotation.yaw))
    loc = end.transform.location
    return {"spawn": spawn, "length_m": d, "end_xy": (loc.x, loc.y), **walk_stats(samples)}


def _end_spawn(spawns, xy) -> int:
    return min(range(len(spawns)), key=lambda i: math.dist((spawns[i].location.x, spawns[i].location.y), xy))


def build(host: str, port: int, seed: int = 1) -> list[dict]:
    import carla
    from adas.carla_bridge.route_adapter import plan_lane_route
    client = carla.Client(host, port)
    client.set_timeout(120.0)
    routes = []
    for town in TOWNS:
        world = client.load_world(town)
        m = world.get_map()
        spawns = m.get_spawn_points()
        hold = HOLDOUT.get(town)
        cands = [candidate(m, i, tf) for i, tf in enumerate(spawns)]
        chosen = [(c, False) for c in pick(town, cands, PER_TOWN, {hold}, seed)]
        chosen += [(c, True) for c in cands if c["spawn"] == hold]     # reported, never tuned on
        for c, is_hold in chosen:
            s = spawns[c["spawn"]].location
            end_xy = c.pop("end_xy")
            route = plan_lane_route(m, (s.x, s.y), end_xy)
            c.update(id=f"{town[:6]}_s{c['spawn']}", town=town, holdout=is_hold,
                     end_spawn=_end_spawn(spawns, end_xy), planner_ok=route is not None,
                     planner_lanes=len(route.lanes) if route is not None else 0,
                     length_m=round(min(c["length_m"], LEN_MAX_M), 1))
            routes.append(c)
        print(f"{town}: {len(spawns)} spawns, {len(cands)} candidates, "
              f"{sum(r['town'] == town for r in routes)} routes", flush=True)
    return routes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--out", default=str(Path(__file__).with_name("routes_v1.json")))
    a = ap.parse_args(argv)
    routes = build(a.host, a.port)
    Path(a.out).write_text(json.dumps(routes, indent=1), encoding="utf-8")
    print(f"wrote {len(routes)} routes to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
