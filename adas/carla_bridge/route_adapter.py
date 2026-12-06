"""CARLA map -> lane graph for planning.route. carla is imported lazily; the graph step is pure.

Segment tuple: (lane_key, length_m, successor_keys, left_key|None, right_key|None, (x, y)).
"""
from __future__ import annotations

import math

from adas.planning.route import a_star, build_graph


def lane_graph_from_topology(segments):
    edges, changes, xy = [], [], {}
    for key, length, succ, left, right, pos in segments:
        xy[key] = (float(pos[0]), float(pos[1]))
        edges += [(key, s, length) for s in succ]
        if left is not None:
            changes.append((key, left, "left"))
        if right is not None:
            changes.append((key, right, "right"))
    nodes, xy = build_graph(edges, changes, xy)
    for key, length, *_ in segments:   # sinks get their own length, not 0
        if not nodes[key].successors:
            nodes[key] = type(nodes[key])(key, float(length), (), nodes[key].left, nodes[key].right)
    return nodes, xy


def _key(wp):
    return (wp.road_id, wp.section_id, wp.lane_id)


def carla_segments(carla_map, sampling_m: float = 2.0):
    """shortcut: length is the start-end chord (underestimates curves, keeps A* admissible)."""
    import carla  # lazy: never at module import

    topo = carla_map.get_topology()
    ends = {_key(a): b for a, b in topo}
    starts = {_key(a): a for a, _ in topo}
    out = []
    for key, a in starts.items():
        b = ends[key]
        la, lb = a.transform.location, b.transform.location
        succ = tuple(k for k in (_key(n) for n in b.next(max(sampling_m * 0.5, 0.5))) if k in starts)

        def side(wp, flag):
            if wp is None or not (a.lane_change & flag):
                return None
            k = _key(wp)
            return k if k in starts and (wp.lane_id > 0) == (a.lane_id > 0) else None

        out.append((key, float(la.distance(lb)), succ,
                    side(a.get_left_lane(), carla.LaneChange.Left),
                    side(a.get_right_lane(), carla.LaneChange.Right), (la.x, la.y)))
    return out


def plan_lane_route(carla_map, start_xy, goal_xy, lane_change_cost: float = 5.0):
    segs = carla_segments(carla_map)
    if not segs:
        return None

    def nearest(p):
        return min(segs, key=lambda s: math.dist(s[5], p))[0]

    return a_star(lane_graph_from_topology(segs), nearest(start_xy), nearest(goal_xy), lane_change_cost)
