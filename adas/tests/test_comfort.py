import numpy as np

from adas.sim.comfort import check_comfort
from adas.sim.runner import RunLog


def _log(a, a_y, r):
    log = RunLog(scenario="t", seed=0, dt=0.05)
    for x, y, z in zip(a, a_y, r):
        log.add(a=float(x), a_y=float(y), r=float(z))
    return log


def test_constant_speed_passes_all_six():
    z = np.zeros(100)
    checks = check_comfort(_log(z, z, z))
    assert len(checks) == 6 and all(c.ok for c in checks)


def test_hard_brake_fails_only_longitudinal_accel():
    z = np.zeros(100)
    checks = check_comfort(_log(np.full(100, -5.0), z, z))
    assert [c.ok for c in checks] == [False, True, True, True, True, True]


def test_jerk_matches_a_ramp():
    t = np.arange(9) * 0.05
    z = np.zeros(9)
    checks = check_comfort(_log(5.0 * t, z, z))
    lon_jerk = checks[3]
    assert not lon_jerk.ok and "5.00" in lon_jerk.detail


def test_short_run_is_inconclusive():
    z = np.zeros(5)
    checks = check_comfort(_log(z, z, z))
    assert all(c.inconclusive and not c.ok for c in checks)


def test_nan_never_passes():
    z = np.zeros(100)
    a = z.copy()
    a[50] = np.nan
    checks = check_comfort(_log(a, z, z))
    assert not any(c.ok for c in (checks[0], checks[2], checks[3]))
