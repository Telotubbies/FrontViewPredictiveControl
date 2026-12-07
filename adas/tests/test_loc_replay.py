"""Offline localization fixtures, replay and scoring (MAP_LOCALIZATION_SLAM_DESIGN §9).

[SIM-SURROGATE] The end-to-end numbers this module prints are surrogate measurements;
the thresholds are the PROPOSED ones from the design doc.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from adas.localization.frenet_ekf import Landmark
from adas.localization.replay import (ReplayResult, SensorStream, load_stream, nees_band,
                                      replay, save_stream, score, stream_from_log)


def _synthetic() -> SensorStream:
    """Four ticks carrying 0, 1, 3 and 0 landmark detections."""
    return SensorStream(
        t=np.arange(4, dtype=float) * 0.05,
        v_m=np.full(4, 10.0),
        r_m=np.zeros(4),
        lane_ey=np.array([0.1, 0.2, math.nan, 0.4]),
        lane_epsi=np.array([0.01, 0.02, math.nan, 0.04]),
        lm_obs=((), ((12.0, 0.01),),
                ((30.0, -0.02), (48.0, 0.03), (66.0, 0.0)), ()),
        s_true=np.array([5.0, 6.0, 7.0, 8.0]),
        e_y_true=np.zeros(4),
        e_psi_true=np.zeros(4),
        meta={"scenario": "synthetic", "seed": 0, "dt": 0.05},
    )


def _log(rows: dict):
    from adas.sim.runner import RunLog
    return RunLog("synthetic", 0, 0.05, rows=rows)


def _full_rows(n: int = 2) -> dict:
    return {"t": [0.05 * k for k in range(n)], "v_m": [10.0] * n, "r_m": [0.0] * n,
            "lane_ey_m": [0.1, math.nan][:n], "lane_epsi_m": [0.01, math.nan][:n],
            "lm_obs": [(), ((12.0, 0.01),)][:n], "s": [5.0, 6.0][:n],
            "e_y": [0.0] * n, "e_psi": [0.0] * n}


def test_npz_round_trip_is_exact(tmp_path):
    s = _synthetic()
    path = tmp_path / "stream.npz"
    save_stream(s, path)
    b = load_stream(path)
    assert [len(o) for o in b.lm_obs] == [0, 1, 3, 0]
    for name in ("t", "v_m", "r_m", "lane_ey", "lane_epsi", "s_true", "e_y_true",
                 "e_psi_true"):
        assert np.array_equal(getattr(s, name), getattr(b, name), equal_nan=True), name
    assert b.lm_obs == s.lm_obs
    assert b.meta == s.meta


def test_stream_from_log_maps_columns():
    s = stream_from_log(_log(_full_rows()))
    assert s.lm_obs == ((), ((12.0, 0.01),))
    assert np.isnan(s.lane_ey[1]) and np.isnan(s.lane_epsi[1])
    assert s.meta == {"scenario": "synthetic", "seed": 0, "dt": 0.05}


def test_stream_from_log_rejects_empty_log():
    with pytest.raises(ValueError, match="missing column 't'"):
        stream_from_log(_log({}))


def test_stream_from_log_rejects_missing_lm_obs():
    rows = _full_rows()
    del rows["lm_obs"]
    with pytest.raises(ValueError, match="lm_obs"):
        stream_from_log(_log(rows))


def test_stream_from_log_rejects_log_with_columns_but_no_rows():
    with pytest.raises(ValueError, match="empty"):
        stream_from_log(_log({k: [] for k in _full_rows()}))


def test_replay_is_bitwise_deterministic():
    """Design §9 phase 0: a fixture replay is bitwise identical across runs."""
    from adas.road.tracks import straight
    s = _synthetic()
    runs = [replay(s, straight(600.0), (Landmark(0, 20.0, 5.0),)) for _ in range(3)]
    for r in runs[1:]:
        assert np.array_equal(r.est_s, runs[0].est_s)
        assert np.array_equal(r.var_s, runs[0].var_s)
        assert (r.n_accepted, r.n_rejected) == (runs[0].n_accepted, runs[0].n_rejected)


def test_nees_band_is_the_chi2_mean_band():
    lo, hi = nees_band(1)                       # chi2(1) itself
    assert lo == pytest.approx(0.000982, abs=1e-6)
    assert hi == pytest.approx(5.023886, abs=1e-5)
    lo, hi = nees_band(10000)                   # mean of 10 000 samples: tight
    assert 0.96 < lo < 1.0 < hi < 1.04


def test_score_computes_ate_and_nees():
    s = _synthetic()
    r = ReplayResult(est_s=s.s_true + 0.1, est_ey=s.e_y_true + 0.05,
                     var_s=np.full(4, 0.01), nis_lm=(1.5, 2.5), n_rejected=1,
                     n_accepted=2)
    sc = score(s, r)
    assert sc.ate_s_rms == pytest.approx(0.1)
    assert sc.ate_s_max == pytest.approx(0.1)
    assert sc.ate_ey_rms == pytest.approx(0.05)
    assert sc.nees_s_mean == pytest.approx(1.0)      # 0.01 / 0.01
    assert sc.nis_lm_mean == pytest.approx(2.0)
    assert sc.n == 4 and sc.consistency_ok


def _loc_scenario(name: str):
    from adas.sim.scenario import loc_catalogue
    for sc in loc_catalogue():
        if sc.name == name:
            return sc
    raise AssertionError(f"{name} is not in loc_catalogue()")


def test_offline_replay_matches_online_run():
    """Run LOC-arc-R100-60 online, then replay the logged sensors without truth."""
    from adas.sim.runner import RunConfig, run_scenario
    if "loc_mode" not in {f.name for f in dataclasses.fields(RunConfig)}:
        pytest.skip("runner has no RunConfig.loc_mode yet")
    sc = _loc_scenario("LOC-arc-R100-60")
    log = run_scenario(sc, seed=0, cfg=RunConfig(loc_mode="est"))
    absent = [c for c in ("s_est", "loc_var_s", "lane_ey_m", "lane_epsi_m", "lm_obs")
              if c not in log.rows]
    if absent:
        pytest.skip(f"runner does not log {absent} yet")

    stream = stream_from_log(log)
    lms = tuple(Landmark(i, s + sc.faults.map_ds, l) for i, (s, l) in enumerate(sc.poles))
    res = replay(stream, sc.road(), lms, s0=float(log.rows["s_est"][0]))
    sc_ = score(stream, res)

    online = np.asarray(log.rows["s_est"], dtype=float)
    assert len(online) == len(res.est_s) == sc_.n
    # The log carries the tick-0 POSTERIOR, not the runner's pre-update init (which is
    # seeded with a N(0, p0_std[0]) draw), so the replay starts from a slightly different
    # station: the two paths are not bit-identical but must agree on the error statistics.
    if np.max(np.abs(online - res.est_s)) > 1e-6:
        online_rms = float(np.sqrt(np.mean((online - stream.s_true) ** 2)))
        assert abs(online_rms - sc_.ate_s_rms) <= 0.05
    assert sc_.ate_s_max <= 0.50     # PROPOSED phase-1 station max (design §9)
    assert sc_.n > 100
