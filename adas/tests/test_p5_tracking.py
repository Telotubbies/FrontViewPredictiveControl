import numpy as np
import pytest

from adas.sim.tracking_eval import (LAT_P95_MAX, SPD_P95_MAX, evaluate_tracking,
                                    tracking_metrics)

DT = 0.05


def test_metric_on_synthetic_trace():
    n = 200
    e_y = np.full(n, 0.1)
    e_y[20] = 0.5                                  # one outlier: max sees it, p95 does not
    v_t = np.full(n, 10.0)
    v_t[100:] = 20.0                               # 200 m/s^2 step -> excluded
    v = v_t - 0.3
    v[100:105] = 10.0                              # large error only inside the exclusion window
    st = np.array(["ENGAGED"] * n)
    st[:10] = "STANDBY"
    r = tracking_metrics("syn", e_y, np.zeros(n), v, v_t, st, DT)
    assert r.lat_max == pytest.approx(0.5) and r.lat_p95 == pytest.approx(0.1)
    assert r.speed_err_vs_step_p95 == pytest.approx(0.3) and r.n_excluded == 5 and r.n_ticks == 190
    assert r.passed


def test_metric_flags_a_miss_and_uses_planned_path():
    n = 100
    st = np.array(["ENGAGED"] * n)
    r = tracking_metrics("miss", np.full(n, 0.5), np.full(n, 0.4), np.full(n, 9.0),
                         np.full(n, 10.0), st, DT)
    assert r.lat_p95 == pytest.approx(0.1) and r.speed_err_vs_step_p95 == pytest.approx(1.0)
    assert not r.passed


def test_cmd_metric_judges_against_the_rate_limited_reference():
    n = 100
    st = np.array(["ENGAGED"] * n)
    v_t = np.full(n, 20.0)                         # raw step far above the speed ...
    v = np.full(n, 10.0)
    r = tracking_metrics("ramp", np.zeros(n), np.zeros(n), v, v_t, st, DT, v_ref=v + 0.2)
    assert r.speed_err_vs_cmd_p95 == pytest.approx(0.2) and r.passed
    assert r.speed_err_vs_step_p95 == pytest.approx(10.0)   # ... and still reported


def test_suite_exit_numbers():
    """Runs the P4-flag suite; a miss fails with its numbers (controller gains are not tuned)."""
    res = evaluate_tracking()
    bad = [f"{r.name}: lat_p95={r.lat_p95:.3f} (<= {LAT_P95_MAX}) "
           f"spd_cmd_p95={r.speed_err_vs_cmd_p95:.3f} (<= {SPD_P95_MAX})" for r in res if not r.passed]
    assert not bad, "; ".join(bad)
