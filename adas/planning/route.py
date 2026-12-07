"""P4 route planner: A* over a lane graph built from plain data (no carla import).

Edges follow CARLA `map.get_topology()` (wp_from, wp_to, length); lane changes follow
`waypoint.get_left_lane()/get_right_lane()` as (wp_a, wp_b, side) with side "left" or "right".
A CARLA adapter only has to produce these tuples. Cost = lane length + lane_change_cost per change.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LaneNode:
    id: object
    length: float
    successors: tuple = ()
    left: object | None = None
    right: object | None = None
    edge_lengths: tuple = ()


@dataclass(frozen=True, slots=True)
class Route:
    lanes: tuple      # lane ids, start..goal
    changes: tuple    # i where lanes[i] -> lanes[i+1] is a lane change
    lengths: tuple


def build_graph(edges, lane_changes=(), xy=None):
    """edges: (from, to, length); lane_changes: (a, b, 'left'|'right'). Returns (nodes, xy).

    A node's length is the length of its outgoing edges (first one wins); a sink gets 0.
    """
    succ, succ_lens, length, left, right = {}, {}, {}, {}, {}
    for a, b, ln in edges:
        if not math.isfinite(ln) or ln < 0:
            raise ValueError(f"invalid length {a}->{b}: {ln!r}")
        succ.setdefault(a, []).append(b)
        succ_lens.setdefault(a, []).append(float(ln))
        succ.setdefault(b, [])
        length.setdefault(a, float(ln))
    for a, b, side in lane_changes:
        if side not in ("left", "right"):
            raise ValueError(f"bad side {side!r}")
        (left if side == "left" else right)[a] = b
        succ.setdefault(a, [])
        succ.setdefault(b, [])
    nodes = {i: LaneNode(i, length.get(i, 0.0), tuple(s), left.get(i), right.get(i),
                         tuple(succ_lens.get(i, ())))
             for i, s in succ.items()}
    return nodes, dict(xy or {})


def a_star(graph, start, goal, lane_change_cost=5.0):
    """graph = build_graph(...). Returns Route or None. Heuristic: Euclidean if xy known, else 0."""
    nodes, xy = graph
    if start not in nodes or goal not in nodes:
        return None

    def h(n):
        if n in xy and goal in xy:
            return math.dist(xy[n], xy[goal])
        return 0.0

    best = {start: 0.0}
    prev = {}
    heap = [(h(start), 0, start)]
    tie = 0
    done = set()
    while heap:
        _, _, n = heapq.heappop(heap)
        if n in done:
            continue
        done.add(n)
        if n == goal:
            break
        node = nodes[n]
        edge_lens = (node.edge_lengths if len(node.edge_lengths) == len(node.successors)
                     else (node.length,) * len(node.successors))
        moves = [(s, el, False) for s, el in zip(node.successors, edge_lens)]
        moves += [(x, lane_change_cost, True) for x in (node.left, node.right) if x is not None]
        for m, c, lc in moves:
            g = best[n] + c
            if g < best.get(m, math.inf):
                best[m] = g
                prev[m] = (n, lc)
                tie += 1
                heapq.heappush(heap, (g + h(m), tie, m))
    if goal not in done:
        return None
    lanes, changes = [goal], []
    while lanes[-1] != start:
        p, lc = prev[lanes[-1]]
        lanes.append(p)
        if lc:
            changes.append(len(lanes) - 2)
    lanes.reverse()
    n = len(lanes)
    changes = tuple(sorted(n - 2 - i for i in changes))
    changes_set = set(changes)
    route_lengths = []
    for i, lid in enumerate(lanes):
        nd = nodes[lid]
        if i < n - 1 and i not in changes_set:
            try:
                idx = nd.successors.index(lanes[i + 1])
                el = nd.edge_lengths[idx] if idx < len(nd.edge_lengths) else nd.length
            except ValueError:
                el = nd.length
            route_lengths.append(el)
        else:
            route_lengths.append(nd.length)
    return Route(tuple(lanes), changes, tuple(route_lengths))


def route_progress(route, s):
    """Distance s along the route (sum of lane lengths) -> (lane index, offset in lane, done)."""
    acc = 0.0
    for i, ln in enumerate(route.lengths):
        if s < acc + ln or i == len(route.lengths) - 1:
            off = max(0.0, s - acc)
            return i, min(off, ln), s >= acc + ln
        acc += ln
    return 0, 0.0, True
