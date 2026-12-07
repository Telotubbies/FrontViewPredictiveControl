import numpy as np

from adas.planning.lattice import LatticeConfig, ObsMode, Obstacle, State0, plan

CFG = LatticeConfig()
S0 = State0(s=0.0, v=10.0, a=0.0, d=0.0, dd=0.0, ddd=0.0)


def static(s, l):
    t = np.array([0.0, 6.0])
    return Obstacle((ObsMode(t, np.array([s, s]), np.array([l, l]), 2.35, 0.925),))


def moving(s, l, v):
    t = np.array([0.0, 6.0])
    return Obstacle((ObsMode(t, np.array([s, s + 6 * v]), np.array([l, l]), 2.35, 0.925),))


def check_limits(tr):
    assert np.all(np.abs(tr.a) <= CFG.a_max + 1e-6) and np.all(tr.v >= -1e-9)
    assert np.all(np.abs(tr.jerk) <= CFG.jerk_max + 1e-6)
    assert np.all(np.abs(tr.kappa) <= CFG.kappa_max + 1e-6)


def test_straight_empty_keeps_lane_zero_jerk():
    r = plan(S0, 10.0, 0.0, [], CFG)
    assert r.best is not None and r.n_feasible > 0
    assert abs(r.best.d_end) < 1e-9 and np.abs(r.best.jerk).max() < 1e-6
    check_limits(r.best)


def test_static_obstacle_ego_lane_changes_lane():
    r = plan(S0, 10.0, 0.0, [static(30.0, 0.0)], CFG)
    assert r.best is not None and not r.best.stop and abs(r.best.d_end) >= 2.5
    check_limits(r.best)


def test_all_lanes_blocked_stops_short():
    obs = [static(30.0, l) for l in (-3.5, 0.0, 3.5)]
    r = plan(State0(0.0, 8.0, 0.0, 0.0, 0.0, 0.0), 8.0, 0.0, obs, CFG)
    tr = r.best
    assert tr is not None and abs(tr.d_end) < 0.5          # did not swerve through the wall
    assert tr.v[-1] <= 0.25 * 8.0 + 1e-6                   # stop family or the slowest creep
    assert tr.s[-1] + tr.v[-1] * (5.0 - tr.T) < 30.0 - 2.35 - 2.35   # held-state stays behind it
    check_limits(r.best)


def test_leader_keeps_gap():
    lead = moving(20.0, 0.0, 10.0)
    r = plan(S0, 15.0, 0.0, [lead], CFG)
    assert r.best is not None
    tr = r.best
    so = np.interp(tr.t, [0, 6], [20.0, 80.0])
    gap = so - 2.35 - (tr.s + CFG.ego_half_length)
    same_lane = np.abs(tr.l) < 1.0
    assert (gap[same_lane] > CFG.margin).all()
    check_limits(tr)


def test_nothing_feasible_reports_reason():
    r = plan(S0, 10.0, 0.0, [], CFG, occupied=lambda s, l, t: True)
    assert r.best is None and r.reason and r.n_feasible == 0 and r.n_candidates > 0


def test_occupied_callable_avoided():
    r = plan(S0, 10.0, 0.0, [], CFG, occupied=lambda s, l, t: bool(abs(l) < 1.0 and 25 < s < 40))
    assert r.best is not None and abs(r.best.d_end) >= 1.5
