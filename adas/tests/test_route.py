import pytest

from adas.planning.route import a_star, build_graph, route_progress


def grid(n=4):
    """n x n town, nodes (r,c), unit-length edges right/down, xy = (c, r) * 10 (length 10)."""
    edges = []
    for r in range(n):
        for c in range(n):
            if c + 1 < n:
                edges.append(((r, c), (r, c + 1), 10.0))
            if r + 1 < n:
                edges.append(((r, c), (r + 1, c), 10.0))
    xy = {(r, c): (c * 10.0, r * 10.0) for r in range(n) for c in range(n)}
    return edges, xy


def test_shortest_path_on_grid():
    edges, xy = grid()
    route = a_star(build_graph(edges, xy=xy), (0, 0), (3, 3), 5.0)
    assert len(route.lanes) == 7 and route.changes == ()
    assert sum(route.lengths[:-1]) == 60.0


def test_forced_lane_change_after_split():
    # road splits into A (lane 1, to the exit) and B (lane 2); goal X is only reachable from A2
    edges = [("S", "A1", 10), ("S", "B1", 10), ("A1", "A2", 10), ("B1", "B2", 10),
             ("A2", "X", 10)]
    lcs = [("B1", "A1", "left")]
    route = a_star(build_graph(edges, lcs), "B1", "X", 5.0)
    assert route.lanes == ("B1", "A1", "A2", "X")
    assert route.changes == (0,)


def test_unreachable_returns_none():
    edges = [("a", "b", 1), ("c", "d", 1)]
    g = build_graph(edges)
    assert a_star(g, "a", "d") is None
    assert a_star(g, "a", "zzz") is None


def test_astar_matches_dijkstra():
    edges, xy = grid(5)
    lcs = [((r, c), (r, c + 1), "right") for r in range(5) for c in range(4)]
    for goal in [(4, 4), (2, 3), (0, 4)]:
        a = a_star(build_graph(edges, lcs, xy), (0, 0), goal, 2.0)
        d = a_star(build_graph(edges, lcs), (0, 0), goal, 2.0)
        assert sum(a.lengths[:-1]) == sum(d.lengths[:-1]) and len(a.lanes) == len(d.lanes)


def test_route_progress():
    route = a_star(build_graph([("a", "b", 10), ("b", "c", 20), ("c", "d", 5)]), "a", "d")
    assert route_progress(route, 4.0) == (0, 4.0, False)
    assert route_progress(route, 15.0) == (1, 5.0, False)
    assert route_progress(route, 1e6)[2] is True
    with pytest.raises(ValueError):
        build_graph([("a", "b", -1)])
