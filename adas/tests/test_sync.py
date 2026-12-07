import numpy as np

from adas.perception.sync import PoseHistory, deskew, sweep_fraction


def _ring(n=2000, r=20.0):
    a = np.linspace(0.1, 0.1 + 2 * np.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(a), r * np.sin(a), np.zeros(n), np.ones(n)]).astype(np.float32)


def test_sweep_fraction_monotone():
    f = sweep_fraction(_ring())
    assert f[0] == 0.0 and abs(f[-1] - 1.0) < 1e-2 and np.all(np.diff(f) >= -1e-9)


def test_deskew_noop_when_standing_and_shifts_early_points_when_moving():
    s = _ring()
    assert deskew(s, 0.0, 0.0, 0.05) is s
    d = deskew(s, 14.0, 0.0, 0.05)
    assert abs(d[0, 0] - (s[0, 0] - 14.0 * 0.05)) < 1e-4       # first point is a full period old
    assert abs(d[-1, 0] - s[-1, 0]) < 0.05                    # last point is current


def test_pose_history():
    h = PoseHistory(4)
    for k in range(6):
        h.push(k, k, 0.0, 0.0)
    assert h.at(5) == (5, 0.0, 0.0) and h.at(0) is None
