"""Tests for adas.compliance: every check on synthetic logs (pass / fail / not applicable).

The logs are hand-built column mappings, so the tests exercise the checker, not the stack. No
check is relaxed to make a log pass: a violating log must FAIL. [SIM-SURROGATE]
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from adas.compliance import (CheckResult, CheckStatus, check_aeb_decel, check_aeb_fcw_lead,
                             check_indicator_off, check_lat_accel, check_lat_jerk,
                             check_lc_ay_curvature, check_lc_duration, check_speed_cap,
                             evaluate_all, log_columns)
from adas.sim.runner import RunConfig, RunLog, run_scenario
from adas.sim.scenario import catalogue

DT = 0.05


def _log(n: int = 200, **cols) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {"t": np.arange(n) * DT}
    out.update({k: np.asarray(v) for k, v in cols.items()})
    return out


def _lc_log(n: int = 200, start: int = 60, end: int = 140, **cols) -> dict[str, np.ndarray]:
    beh = np.array(["KEEP"] * n, dtype=object)
    beh[start:end] = "LANE_CHANGE"
    out = _log(n, beh=beh, beh_dir=np.ones(n, dtype=int), **cols)
    return out


def _by_name(results: tuple[CheckResult, ...]) -> dict[str, CheckResult]:
    return {r.name: r for r in results}


# ---------------------------------------------------------------- shape and contract
def test_evaluate_all_on_an_empty_log_is_all_not_applicable():
    results = evaluate_all({})
    assert isinstance(results, tuple) and len(results) == 10
    assert len({r.name for r in results}) == 10
    for r in results:
        assert r.status is CheckStatus.NOT_APPLICABLE
        assert r.value is None and r.detail


def test_check_result_is_frozen():
    r = evaluate_all({})[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.status = CheckStatus.PASS  # type: ignore[misc]


def test_log_columns_round_trips_a_run_log():
    run = RunLog("synthetic", 0, DT)
    for t, a in ((0.0, 0.0), (0.05, 1.0)):
        run.add(t=t, a_y=a, v=10.0)
    cols = log_columns(run)
    assert set(cols) == {"t", "a_y", "v"}
    assert np.allclose(cols["a_y"], [0.0, 1.0])
    res = check_lat_accel(cols)
    assert res.status is CheckStatus.PASS and res.value == pytest.approx(1.0)


# ---------------------------------------------------------------- lat accel / jerk
def test_lat_accel_limits_and_tolerance():
    ok = check_lat_accel(_log(a_y=np.full(200, 2.9)))
    edge = check_lat_accel(_log(a_y=np.full(200, -3.3)))
    bad = check_lat_accel(_log(a_y=np.r_[np.zeros(199), 3.31]))
    assert ok.status is CheckStatus.PASS
    assert edge.status is CheckStatus.PASS and edge.limit == pytest.approx(3.3)
    assert bad.status is CheckStatus.FAIL and bad.value == pytest.approx(3.31)
    assert check_lat_accel(_log(a_y=np.full(200, np.nan))).status is CheckStatus.NOT_APPLICABLE


def test_lat_jerk_mean_over_half_a_second():
    t = np.arange(200) * DT
    assert check_lat_jerk(_log(t=t, a_y=4.0 * t)).status is CheckStatus.PASS       # 4 m/s^3
    assert check_lat_jerk(_log(t=t, a_y=6.0 * t)).status is CheckStatus.FAIL       # 6 m/s^3
    assert check_lat_jerk(_log(t=t[:5], a_y=np.zeros(5))).status is CheckStatus.NOT_APPLICABLE
    assert check_lat_jerk(_log(a_y=np.zeros(200))).status is CheckStatus.PASS


# ---------------------------------------------------------------- lane-change window checks
def test_lc_a_y_above_curvature():
    n = 200
    base = dict(v=np.full(n, 20.0), kappa=np.zeros(n))
    ok = check_lc_ay_curvature(_lc_log(n, a_y=np.full(n, 0.5), **base))
    bad = check_lc_ay_curvature(_lc_log(n, a_y=np.full(n, 4.0), **base))
    no_beh = check_lc_ay_curvature(_log(a_y=np.zeros(n), **base))
    no_lc = check_lc_ay_curvature(_log(a_y=np.zeros(n), beh=np.array(["KEEP"] * n, dtype=object),
                                        **base))
    assert ok.status is CheckStatus.PASS and ok.value == pytest.approx(0.5)
    assert bad.status is CheckStatus.FAIL and bad.value == pytest.approx(4.0)
    assert no_beh.status is CheckStatus.NOT_APPLICABLE
    assert no_lc.status is CheckStatus.NOT_APPLICABLE


def test_indicator_before_lateral_three_second_and_one_second_targets():
    """LC starts at t=6.0 s; the lamp is switched on at several earlier times."""
    n, lc_start = 200, 120

    def res(lamp_on: int) -> dict[str, CheckResult]:
        lamp = np.array(["NONE"] * n, dtype=object)
        lamp[lamp_on:] = "RIGHT"
        return _by_name(evaluate_all(_lc_log(n, start=lc_start, end=lc_start + 60,
                                              indicator_cmd=lamp)))

    three = res(lc_start - int(round(3.0 / DT)))            # exactly 3.0 s lead
    two = res(lc_start - int(round(2.0 / DT)))
    half = res(lc_start - int(round(0.5 / DT)))
    assert three["indicator_before_lateral_r171"].status is CheckStatus.PASS
    assert two["indicator_before_lateral_r171"].status is CheckStatus.FAIL
    assert two["indicator_before_lateral_r79"].status is CheckStatus.PASS
    assert half["indicator_before_lateral_r79"].status is CheckStatus.FAIL


def test_lc_duration():
    n = 200
    long_lc = check_lc_duration(_lc_log(n, start=40, end=40 + int(6.0 / DT)))
    short_lc = check_lc_duration(_lc_log(n, start=40, end=40 + int(3.0 / DT)))
    assert long_lc.status is CheckStatus.FAIL and long_lc.value == pytest.approx(6.0)
    assert short_lc.status is CheckStatus.PASS and short_lc.value == pytest.approx(3.0)


def test_indicator_off_after_lc():
    n, end = 200, 100
    base = np.array(["NONE"] * n, dtype=object)

    def res(off_after: int) -> CheckResult:
        lamp = base.copy()
        lamp[40:end + off_after] = "RIGHT"
        return check_indicator_off(_lc_log(n, start=40, end=end, indicator_cmd=lamp))

    assert res(10).status is CheckStatus.PASS                   # 0.5 s
    assert res(11).status is CheckStatus.FAIL                   # 0.55 s
    on_forever = np.array(["RIGHT"] * n, dtype=object)
    never = check_indicator_off(_lc_log(n, start=40, end=end, indicator_cmd=on_forever))
    assert never.status is CheckStatus.FAIL and never.value == np.inf


# ---------------------------------------------------------------- AEB checks
def _aeb_log(levels: list[str]) -> dict[str, np.ndarray]:
    n = len(levels)
    aeb = np.array(levels, dtype=object)
    fcw = np.array([lv in ("FCW", "PARTIAL", "FULL") for lv in levels], dtype=bool)
    a = np.full(n, -8.0)
    return _log(n, aeb=aeb, fcw=fcw, a=a)


def test_aeb_fcw_lead_at_and_below_the_target():
    n_fcw = int(round(0.8 / DT))
    ok = check_aeb_fcw_lead(_aeb_log(["OFF"] * 20 + ["FCW"] * n_fcw + ["PARTIAL"] * 20))
    short = check_aeb_fcw_lead(_aeb_log(["OFF"] * 20 + ["FCW"] * 10 + ["PARTIAL"] * 20))
    none = check_aeb_fcw_lead(_aeb_log(["OFF"] * 50))
    assert ok.status is CheckStatus.PASS and ok.value == pytest.approx(0.8)
    assert short.status is CheckStatus.FAIL and short.value == pytest.approx(0.5)
    assert none.status is CheckStatus.NOT_APPLICABLE


def test_aeb_fcw_lead_unavoidable_flag_is_honoured():
    levels = ["OFF"] * 20 + ["FULL"] * 10                    # brake with no FCW: scripted gap
    cols = _aeb_log(levels)
    assert check_aeb_fcw_lead(cols).status is CheckStatus.FAIL
    cols["fcw_lead_unavoidable"] = np.array([False] * 20 + [True] * 10)
    excused = check_aeb_fcw_lead(cols)
    assert excused.status is CheckStatus.PASS and excused.value is None
    assert "unavoidable" in excused.detail


def test_aeb_decel():
    ok = check_aeb_decel(_aeb_log(["OFF"] * 10 + ["FULL"] * 10))
    weak = _aeb_log(["OFF"] * 10 + ["FULL"] * 10)
    weak["a"] = np.full(20, -4.0)
    assert ok.status is CheckStatus.PASS and ok.value == pytest.approx(8.0)
    assert check_aeb_decel(weak).status is CheckStatus.FAIL
    assert check_aeb_decel(_aeb_log(["OFF"] * 10)).status is CheckStatus.NOT_APPLICABLE


# ---------------------------------------------------------------- speed cap
def test_speed_cap_requires_a_supplied_cap():
    cols = _log(v=np.full(100, 20.0))
    assert check_speed_cap(cols).status is CheckStatus.NOT_APPLICABLE
    assert check_speed_cap(cols, 20.0).status is CheckStatus.PASS
    assert check_speed_cap(cols, 19.9).status is CheckStatus.FAIL
    with pytest.raises(ValueError):
        check_speed_cap(cols, -1.0)


# ---------------------------------------------------------------- integration
def test_evaluate_all_mixed_log():
    n = 200
    lamp = np.array(["NONE"] * 40 + ["RIGHT"] * 60 + ["NONE"] * 100, dtype=object)
    cols = _lc_log(n, start=80, end=140, a_y=np.full(n, 1.0), v=np.full(n, 20.0),
                   kappa=np.zeros(n), indicator_cmd=lamp,
                   **{"aeb": np.array(["OFF"] * n, dtype=object),
                      "fcw": np.zeros(n, dtype=bool), "a": np.zeros(n)})
    results = _by_name(evaluate_all(cols, v_legal_max=20.0))
    assert len(results) == 10
    assert results["lat_accel"].status is CheckStatus.PASS
    assert results["lc_duration"].status is CheckStatus.PASS
    assert results["indicator_before_lateral_r171"].status is CheckStatus.FAIL   # 1.0 s lead
    assert results["aeb_fcw_lead"].status is CheckStatus.NOT_APPLICABLE
    assert results["aeb_decel"].status is CheckStatus.NOT_APPLICABLE
    assert results["speed_cap"].status is CheckStatus.PASS


def test_indicator_lead_boundaries_2p9_vs_3p1_and_0p9_vs_1p1():
    n, lc_start = 240, 100

    def lead(seconds: float) -> dict[str, CheckResult]:
        lamp = np.array(["NONE"] * n, dtype=object)
        lamp[lc_start - int(round(seconds / DT)):] = "RIGHT"
        return _by_name(evaluate_all(_lc_log(n, start=lc_start, end=lc_start + 40,
                                              indicator_cmd=lamp)))

    assert lead(2.9)["indicator_before_lateral_r171"].status is CheckStatus.FAIL
    assert lead(3.1)["indicator_before_lateral_r171"].status is CheckStatus.PASS
    assert lead(0.9)["indicator_before_lateral_r79"].status is CheckStatus.FAIL
    assert lead(1.1)["indicator_before_lateral_r79"].status is CheckStatus.PASS


def test_lc_duration_boundary_4p9_vs_5p1():
    n = 200
    ok = check_lc_duration(_lc_log(n, start=40, end=40 + 98))       # 4.9 s
    bad = check_lc_duration(_lc_log(n, start=40, end=40 + 102))     # 5.1 s
    assert ok.status is CheckStatus.PASS and ok.value == pytest.approx(4.9)
    assert bad.status is CheckStatus.FAIL and bad.value == pytest.approx(5.1)


def test_real_lane_change_run_columns_are_read():
    """One catalogue lane-change run through the surrogate runner: the columns are real."""
    scenario = next(s for s in catalogue() if s.name == "LC-overtake-straight-90")
    log = run_scenario(scenario, 0, RunConfig(behavior_enabled=True))
    cols = log_columns(log)
    assert isinstance(cols["beh"], np.ndarray)
    assert "LANE_CHANGE" in set(cols["beh"].astype(str))
    assert cols["indicator_cmd"].size == cols["t"].size
    results = _by_name(evaluate_all(cols, v_legal_max=45.0))
    for name in ("lc_duration", "indicator_before_lateral_r171",
                 "indicator_before_lateral_r79", "indicator_off_after_lc",
                 "lc_a_y_above_curvature"):
        assert results[name].status is not CheckStatus.NOT_APPLICABLE, name
        assert results[name].value is not None, name
    assert results["aeb_fcw_lead"].status is CheckStatus.NOT_APPLICABLE
    assert results["aeb_decel"].status is CheckStatus.NOT_APPLICABLE
    assert results["speed_cap"].status is CheckStatus.PASS
    assert results["speed_cap"].value == pytest.approx(float(np.max(cols["v"])))
