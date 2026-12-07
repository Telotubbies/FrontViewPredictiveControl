import numpy as np

from adas.planning.pjso import smooth_path, smooth_speed

S = np.arange(0.0, 40.0, 1.0)


def test_smooth_path_within_bounds_and_smoother_than_raw():
    rng = np.random.default_rng(0)
    raw = 1.5 * (S > 15) + 0.15 * rng.standard_normal(len(S))   # stepped, noisy reference
    lo, hi = np.full_like(S, -2.0), np.full_like(S, 2.0)
    r = smooth_path(S, raw, lo, hi, (0.0, 0.0, 0.0), {})
    assert r is not None and r.reason == ""
    assert np.all(r.x >= lo - 1e-4) and np.all(r.x <= hi + 1e-4)
    assert r.x[0] == np.float64(0.0) or abs(r.x[0]) < 1e-6
    jerk = lambda l: np.abs(np.diff(l, 3)).max()
    assert jerk(r.x) < jerk(raw)


def test_smooth_path_respects_tight_corridor():
    lo, hi = np.full_like(S, -0.2), np.full_like(S, 0.2)
    r = smooth_path(S, np.full_like(S, 1.0), lo, hi, (0.0, 0.0, 0.0), {})
    assert r is not None and r.x.max() <= 0.2 + 1e-4


def test_smooth_path_infeasible_returns_none_not_raise():
    r = smooth_path(S, np.zeros_like(S), np.full_like(S, 1.0), np.full_like(S, -1.0),
                    (0.0, 0.0, 0.0), {})
    assert r.x is None and r.reason


T = np.arange(0.0, 8.01, 0.2)


def test_smooth_speed_stops_before_line_and_monotone():
    s_up = np.full_like(T, 30.0)
    r = smooth_speed(T, s_up, np.zeros_like(T), 10.0, 15.0, (-4.0, 2.0), (-3.0, 3.0), (0.0, 10.0, 0.0))
    assert r is not None and r.x is not None
    assert np.all(r.x <= 30.0 + 1e-4)
    assert np.all(np.diff(r.x) >= -1e-6) and np.all(r.dx >= -1e-6)
    assert np.all(r.ddx >= -4.0 - 1e-4) and np.all(r.ddx <= 2.0 + 1e-4)


def test_smooth_speed_infeasible_returns_none():
    # 10 m/s cannot stop within 2 m at a >= -4
    s_up = np.full_like(T, 2.0)
    r = smooth_speed(T, s_up, np.zeros_like(T), 10.0, 15.0, (-4.0, 2.0), (-3.0, 3.0), (0.0, 10.0, 0.0))
    assert r.x is None and r.reason
