"""CARLA campaign pieces that need no server: matrix construction, metrics, summary files.

The server-gated closed loop itself is exercised by adas/tests/test_carla_bridge.py (skipped
unless CARLA_HOST is set). [SIM-CARLA, not validated]
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from adas.carla_bridge.campaign import (
    A_REF_CMD,
    CASES,
    FULL_MAPS,
    LEAD_BRAKE_T,
    MAX_A_Y_COMFORT,
    MAX_E_Y_NOMINAL,
    RunMetrics,
    RunSpec,
    VRU_CASES,
    VRU_MAP,
    VRU_SPEEDS_KMH,
    VRU_TTC,
    VRU_VIS_CASES,
    VRU_VIS_T,
    build_full_matrix,
    build_matrix,
    checks_of_run,
    metrics_from_columns,
    only_matching,
    spec_config,
    write_summary,
)
from adas.carla_bridge.run_carla import LoopConfig, carla_scenario, evaluate


def _cols(t: np.ndarray, e_y: np.ndarray, *, v: float = 5.0, r: float = 0.1,
          kappa: float = 0.02, s: np.ndarray | None = None) -> dict[str, np.ndarray]:
    n = t.size
    return {"t": t, "s": np.linspace(0.0, 100.0, n) if s is None else s,
            "e_y": e_y, "e_psi": np.zeros(n), "kappa": np.full(n, kappa),
            "r": np.full(n, r), "a_y": np.full(n, v * r), "v": np.full(n, v),
            "delta": np.full(n, 0.04), "a_cmd": np.zeros(n), "x": np.zeros(n),
            "y": np.zeros(n), "psi": np.zeros(n), "state": np.full(n, "ENGAGED"),
            "lat_src": np.full(n, "MPC"), "lon_src": np.full(n, "SPEED")}


def _full_cols(t: np.ndarray, e_y: np.ndarray) -> dict[str, np.ndarray]:
    """Every per-tick column the metrics checks read (nothing invented beyond the log)."""
    cols = _cols(t, e_y)
    n = t.size
    cols.update({
        "state_pre": np.full(n, "ENGAGED"), "a": np.zeros(n), "gap": np.full(n, math.inf),
        "delta_cmd": cols["delta"], "aeb": np.full(n, "NONE"),
        "aeb_a": np.full(n, math.nan), "ldw": np.full(n, "OFF"), "reasons": np.full(n, ""),
        "writes": np.ones(n), "v_target": cols["v"], "collided": np.zeros(n, bool),
    })
    return cols


def test_matrix_is_the_documented_24_sequential_cells() -> None:
    specs = build_matrix()
    assert len(specs) == 2 * 3 * 2 * 2                       # maps x spawns x e_y0 x v_set
    assert len({s.name for s in specs}) == len(specs)       # unique labels -> unique dirs
    assert {s.map_name for s in specs} == {"Town04_Opt", "Town10HD_Opt"}
    assert all(s.seconds == 40.0 for s in specs)
    assert [s.e_y0 for s in specs[:4]] == [0.0, 0.0, 0.5, 0.5]
    assert [s.v_set for s in specs[:4]] == [8.3, 13.9, 8.3, 13.9]
    assert specs[0].name == "Town04_Opt_s00_ey000_v083"
    # a custom spawn set is honoured and keeps the order it is given
    specs = build_matrix({"Town04_Opt": (7,)}, (0.0,), (13.9,), 10.0)
    assert [s.name for s in specs] == ["Town04_Opt_s07_ey000_v139"]


def test_metrics_of_a_nominal_run_use_the_whole_log() -> None:
    t = np.arange(0.0, 10.0, 0.05)
    e_y = 0.1 * np.sin(0.5 * t)
    m = metrics_from_columns(_cols(t, e_y), RunSpec("Town04_Opt", 0, 0.0, 8.3))
    assert m.n_ticks == t.size and m.t_end == pytest.approx(9.95)
    assert m.max_abs_e_y == pytest.approx(np.abs(e_y).max())
    assert m.max_abs_e_y_ss == pytest.approx(np.abs(e_y).max())   # no settle window
    assert m.rms_e_y == pytest.approx(np.sqrt(np.mean(e_y ** 2)))
    assert m.rms_window_s == 0.0
    assert m.s_driven == pytest.approx(100.0)
    assert math.isnan(m.t_settle90_s)                             # e_y0 runs only
    assert m.max_abs_a_y == pytest.approx(5.0 * 0.1)
    assert m.max_abs_delta == pytest.approx(0.04)
    assert m.kappa_max_abs == pytest.approx(0.02)
    assert m.pass_e_y and m.pass_a_y and not m.stalled


def test_metrics_of_an_offset_run_skip_the_first_five_seconds() -> None:
    t = np.arange(0.0, 20.0, 0.05)
    e_y = 0.5 * np.exp(-t / 2.0)                     # decays into the 10 % band at t = 4.6 s
    m = metrics_from_columns(_cols(t, e_y), RunSpec("Town10HD_Opt", 2, 0.5, 8.3))
    ss = t >= 5.0
    assert m.max_abs_e_y == pytest.approx(0.5)                    # transient included
    assert m.max_abs_e_y_ss == pytest.approx(np.abs(e_y[ss]).max())
    assert m.rms_e_y == pytest.approx(np.sqrt(np.mean(e_y[ss] ** 2)))
    assert m.rms_window_s == 5.0
    # |e_y| <= 0.05 first holds from t = 2 ln(10) = 4.61 s, i.e. the sample just after it
    assert m.t_settle90_s == pytest.approx(4.65, abs=0.06)
    assert m.pass_e_y


def test_settle90_uses_the_last_exit_from_the_band_and_nan_when_never_inside() -> None:
    t = np.arange(0.0, 10.0, 0.05)
    e_y = np.zeros(t.size)
    e_y[(t > 6.0) & (t < 6.2)] = 0.3                  # re-excursion late in the run
    m = metrics_from_columns(_cols(t, e_y), RunSpec("Town10HD_Opt", 2, 0.5, 8.3))
    assert m.t_settle90_s == pytest.approx(6.2, abs=0.03)   # sample after the last exit
    m = metrics_from_columns(_cols(t, np.full(t.size, 0.4)),
                             RunSpec("Town10HD_Opt", 2, 0.5, 8.3))
    assert math.isnan(m.t_settle90_s)                 # never inside 10 % of |e_y0|
    # ... and the failing direction on the PROPOSED e_y threshold, from a nominal run
    m = metrics_from_columns(_cols(t, np.full(t.size, MAX_E_Y_NOMINAL + 0.01)),
                             RunSpec("Town10HD_Opt", 2, 0.0, 8.3))
    assert not m.pass_e_y


def test_metrics_flags_lateral_acceleration_and_stall() -> None:
    t = np.arange(0.0, 10.0, 0.05)
    m = metrics_from_columns(_cols(t, np.zeros(t.size), v=10.0, r=0.31),
                             RunSpec("Town04_Opt", 4, 0.0, 13.9))
    assert m.max_abs_a_y == pytest.approx(3.1)
    assert not m.pass_a_y and m.pass_e_y
    assert MAX_A_Y_COMFORT == 3.0
    cols = _cols(t, np.zeros(t.size), v=0.0)
    cols["v"] = np.zeros(t.size)
    m = metrics_from_columns(cols, RunSpec("Town04_Opt", 4, 0.0, 13.9))
    assert m.stalled and m.v_end == 0.0


def test_metrics_of_an_empty_log_do_not_raise() -> None:
    m = metrics_from_columns({}, RunSpec("Town04_Opt", 0, 0.0, 8.3))
    assert m.n_ticks == 0 and m.error == "no ticks logged" and not m.pass_e_y


def test_write_summary_writes_the_csv_and_the_md_table(tmp_path) -> None:
    t = np.arange(0.0, 10.0, 0.05)
    specs = build_matrix({"Town04_Opt": (0,)}, (0.0, 0.5), (8.3,), 10.0)
    rows = [(s, metrics_from_columns(_cols(t, np.zeros(t.size)), s)) for s in specs]
    rows.append((RunSpec("Town04_Opt", 0, 0.0, 8.3), RunMetrics(error="RuntimeError('x')")))
    csv_path, md_path = write_summary(tmp_path / "c", rows)
    header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert header[:5] == ["map", "spawn_index", "e_y0", "v_set", "seconds"]
    assert "pass_e_y" in header and "kappa_max_abs" in header
    assert "checks_fail" in header and "end_reason" in header
    body = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(body) == 1 + len(rows)
    md = md_path.read_text(encoding="utf-8")
    assert "[SIM-CARLA, not validated]" in md
    assert "PROPOSED pass criteria" in md and "CTL-09" in md
    assert "| Town04_Opt | 0 | 0.5 | 8.3 |" in md
    assert "Failed runs:" in md and "RuntimeError('x')" in md
    assert "No real-world performance is claimed." in md


def test_full_matrix_is_the_five_cases_on_both_maps_plus_the_vru_grid() -> None:
    """Nominal gt/est, e_y0, NPC traffic and lead-brake AEB on both maps; 12 VRUs on Town10HD."""
    specs = build_full_matrix(seconds=25.0)
    base = len(CASES) * len(FULL_MAPS)
    assert len(specs) == base + len(VRU_CASES) + len(VRU_VIS_CASES) == 22
    assert len({s.name for s in specs}) == len(specs)          # unique labels -> unique dirs
    tags = [s.tag for s in specs]
    assert tags[:len(CASES)] == [name for name, _ in CASES]
    assert [s.map_name for s in specs[:len(CASES)]] == [FULL_MAPS[0]] * len(CASES)
    assert {s.loc for s in specs[:base]} == {"gt", "est"}
    assert all(s.vru == "none" for s in specs[:base])
    npc_case = specs[tags.index("npc5")]
    assert npc_case.npc == 5 and npc_case.loc == "gt" and npc_case.e_y0 == 0.0
    aeb_case = specs[tags.index("lead_brake")]
    assert aeb_case.lead_brake_t == LEAD_BRAKE_T and aeb_case.npc >= 1
    assert all(s.seconds == 25.0 for s in specs)
    assert specs[0].name == f"{FULL_MAPS[0]}_s00_ey000_v139_nominal_gt"
    # the VRU grid: Town10HD_Opt only, one crossing VRU, a PROPOSED 20/40/60 km/h ego grid,
    # six sudden-emergence cells and six visible-crossing cells
    vru = specs[base:]
    assert [s.tag for s in vru] == [name for name, _, _ in VRU_CASES + VRU_VIS_CASES]
    assert {s.map_name for s in vru} == {VRU_MAP} == {"Town10HD_Opt"}
    assert [int(round(3.6 * s.v_set)) for s in vru] == [20, 40, 60] * 4
    assert [s.vru for s in vru] == (["pedestrian"] * 3 + ["cyclist"] * 3) * 2
    assert [s.vru_t_vis for s in vru] == [0.0] * 6 + [VRU_VIS_T] * 6
    assert all(s.vru_ttc == VRU_TTC and s.npc == 0 and s.e_y0 == 0.0 for s in vru)
    assert VRU_TTC == 4.0 and VRU_SPEEDS_KMH == (20, 40, 60)    # PROPOSED, not UN R152
    assert VRU_VIS_T == 4.0                                     # PROPOSED visible-crossing lead
    assert build_full_matrix(("Town04_Opt",), 25.0) == tuple(
        s for s in specs if s.map_name == "Town04_Opt")         # no VRU without its map


def test_only_filter_selects_a_subset_of_the_cells() -> None:
    specs = build_full_matrix(seconds=10.0)
    assert only_matching(specs, None) == specs
    assert only_matching(specs, "") == specs
    vru = only_matching(specs, "vru")
    assert [s.tag for s in vru] == [name for name, _, _ in VRU_CASES + VRU_VIS_CASES]
    assert [s.tag for s in only_matching(specs, "vru_cyc")] == \
        [f"vru_cyc_{kmh}" for kmh in VRU_SPEEDS_KMH] + [f"vru_cyc_vis_{kmh}"
                                                        for kmh in VRU_SPEEDS_KMH]
    assert [s.tag for s in only_matching(specs, "vru_ped_vis")] == \
        [f"vru_ped_vis_{kmh}" for kmh in VRU_SPEEDS_KMH]
    assert [s.tag for s in only_matching(specs, "_vis_")] == \
        [name for name, _, _ in VRU_VIS_CASES]
    assert len(only_matching(specs, "lead_brake")) == len(FULL_MAPS)
    assert only_matching(specs, "no_such_case") == ()


def test_spec_config_turns_a_cell_into_a_loop_config() -> None:
    spec = RunSpec("Town04_Opt", 4, 0.5, 13.9, 20.0, tag="ey0_0p5", loc="est", npc=3,
                   lead_brake_t=8.0)
    cfg = spec_config(spec)
    assert (cfg.e_y0, cfg.npc, cfg.loc, cfg.lead_brake_t) == (0.5, 3, "est", 8.0)
    assert cfg.seconds == 20.0 and cfg.spawn_index == 4
    assert (cfg.vru, cfg.vru_ttc, cfg.vru_t_vis) == ("none", VRU_TTC, 0.0)   # no VRU by default
    vru = spec_config(RunSpec("Town10HD_Opt", 2, 0.0, 40 / 3.6, 20.0, tag="vru_cyc_40",
                              vru="cyclist", vru_ttc=3.5))
    assert (vru.vru, vru.vru_ttc, vru.vru_t_vis) == ("cyclist", 3.5, 0.0)
    vis = spec_config(RunSpec("Town10HD_Opt", 2, 0.0, 40 / 3.6, 20.0, tag="vru_cyc_vis_40",
                              vru="cyclist", vru_ttc=3.5, vru_t_vis=VRU_VIS_T))
    assert (vis.vru, vis.vru_ttc, vis.vru_t_vis) == ("cyclist", 3.5, VRU_VIS_T)
    with pytest.raises(ValueError, match="vru"):
        replace(LoopConfig(), vru="moose")
    with pytest.raises(ValueError, match="vru_t_vis"):
        replace(LoopConfig(), vru="cyclist", vru_t_vis=-1.0)


def test_checks_of_run_reports_pass_fail_and_not_applicable() -> None:
    """adas.sim.metrics runs on the CARLA log; a check with no antecedent is not a pass."""
    t = np.arange(0.0, 10.0, 0.05)
    spec = RunSpec("Town04_Opt", 0, 0.0, 13.9, 10.0, tag="nominal_gt")
    ok = checks_of_run(_full_cols(t, 0.05 * np.sin(t)), spec)
    assert ok.checks_fail == 0 and ok.checks_pass >= 4
    assert ok.checks_na >= 1                     # e.g. no AEB tick, no MRM run
    assert ok.failed_checks == ""
    assert ok.end_reason == ""                   # no end_reason column: nothing claimed
    bad = checks_of_run(_full_cols(t, np.full(t.size, MAX_E_Y_NOMINAL + 0.2)), spec)
    assert bad.checks_fail >= 1
    assert "e_y" in bad.failed_checks            # the CTL-09 criterion is not relaxed


def test_evaluate_marks_a_missing_column_not_applicable_instead_of_faking_it() -> None:
    sc = carla_scenario("carla_test", None, LoopConfig(seconds=1.0))
    checks = evaluate({"t": np.arange(3.0), "state": np.full(3, "ENGAGED")}, sc)
    assert len(checks) == 1 and checks[0].not_applicable
    assert "missing columns" in checks[0].detail
    assert checks[0].ok                              # not a verdict on the run


def test_loc_stats_are_reported_only_when_the_ekf_ran() -> None:
    """NEES/trust of loc_mode=est runs; '-' (nan) for the gt cases - never invented."""
    t = np.arange(0.0, 5.0, 0.05)
    spec = RunSpec("Town04_Opt", 0, 0.0, 13.9, 5.0, tag="nominal_est", loc="est")
    cols = _full_cols(t, np.zeros(t.size))
    m = metrics_from_columns(cols, spec)
    assert math.isnan(m.loc_nees) and math.isnan(m.loc_trust)
    cols["s_est"] = cols["s"] + 0.1
    cols["loc_var_s"] = np.full(t.size, 0.01)
    cols["loc_trust"] = np.ones(t.size)
    m = metrics_from_columns(cols, spec)
    assert m.loc_nees == pytest.approx(1.0)                 # (0.1)^2 / 0.01
    assert m.loc_trust == pytest.approx(1.0)
    assert m.loc_s_err_rms == pytest.approx(0.1)


def test_summary_md_lists_check_failures_and_early_ends(tmp_path) -> None:
    t = np.arange(0.0, 5.0, 0.05)
    spec = RunSpec("Town10HD_Opt", 2, 0.0, 13.9, 5.0, tag="lead_brake")
    cols = _full_cols(t, np.zeros(t.size))
    cols["end_reason"] = np.array(["collision"], dtype=object)
    cols["expected_ticks"] = np.array([100.0])
    metrics = checks_of_run(cols, spec)
    assert metrics.end_reason == "collision"
    csv_path, md_path = write_summary(tmp_path / "c", [(spec, metrics)])
    md = md_path.read_text(encoding="utf-8")
    assert "Runs that ended early (not on the time limit):" in md
    assert "lead_brake" in md and "| collision |" in md
    assert "checks_fail" in csv_path.read_text(encoding="utf-8").splitlines()[0]


def _vru_cols(t: np.ndarray) -> dict[str, np.ndarray]:
    """A VRU log: AEB stages FCW -> PARTIAL -> FULL, a closing gap and one collision tick."""
    cols = _full_cols(t, np.zeros(t.size))
    aeb = np.full(t.size, "OFF", dtype=object)
    aeb[20:] = "FCW"
    aeb[30:40] = "PARTIAL"
    aeb[40:] = "FULL"
    collided = np.zeros(t.size, bool)
    collided[50] = True
    cols.update({"t": t, "aeb": aeb, "collided": collided,
                 "gap": np.linspace(30.0, 0.0, t.size)})
    return cols


def test_vru_run_reports_aeb_stages_gap_and_impact() -> None:
    """The report table reads the AEB stage column and the truth gap, nothing invented."""
    t = np.arange(0.0, 3.0, 0.05)
    spec = RunSpec("Town10HD_Opt", 2, 0.0, 20 / 3.6, 3.0, tag="vru_ped_20",
                   vru="pedestrian", vru_ttc=4.0)
    m = checks_of_run(_vru_cols(t), spec)
    assert m.vru == "pedestrian" and m.vru_ttc == pytest.approx(4.0)
    assert m.t_aeb_first == pytest.approx(t[20])              # first non-OFF AEB stage
    assert m.t_fcw == pytest.approx(t[20])
    assert m.t_partial == pytest.approx(t[30]) and m.t_full == pytest.approx(t[40])
    assert m.min_gap == pytest.approx(0.0)
    assert m.collided and m.v_impact == pytest.approx(5.0)
    assert m.v_aeb_first == pytest.approx(5.0)                # ego speed at that tick
    # a run without a collision or an AEB event claims nothing
    quiet_cols = _full_cols(t, np.zeros(t.size))
    quiet_cols["aeb"] = np.full(t.size, "OFF", dtype=object)
    quiet = checks_of_run(quiet_cols, spec)
    assert not quiet.collided and math.isnan(quiet.v_impact)
    assert math.isnan(quiet.t_aeb_first) and math.isnan(quiet.t_partial)
    assert math.isnan(metrics_from_columns(quiet_cols, spec).vru_ttc)   # spec-level field


def test_avoidability_is_the_brake_only_bound_at_the_crossing_start() -> None:
    """d_avail from the bumper stations, d_stop = v0^2 / (2 a_ref) with a_ref = this run's peak
    deceleration; the 8.0 m/s^2 column is reported separately and can disagree."""
    t = np.arange(0.0, 10.0, 0.05)
    spec = RunSpec("Town10HD_Opt", 2, 0.0, 10.0, 10.0, tag="vru_ped_vis_40",
                   vru="pedestrian", vru_ttc=4.0, vru_t_vis=VRU_VIS_T)
    cols = _full_cols(t, np.zeros(t.size))
    cols["s"] = 2.0 * t                       # 8 m at the crossing start, front bumper +3.75
    cols["v"] = np.full(t.size, 10.0)
    cols["a"] = np.zeros(t.size)
    cols["a"][10] = -5.0                      # the run's peak deceleration
    cols["vru_start_t"] = np.array([4.0])
    cols["vru_cross_s"] = np.array([11.75 + 8.0])
    m = metrics_from_columns(cols, spec)
    assert m.d_avail == pytest.approx(8.0)            # 19.75 - (2 * 4.0 + 3.75)
    assert m.a_ref == pytest.approx(5.0)
    assert m.d_stop_meas == pytest.approx(100.0 / (2.0 * 5.0))
    assert m.d_stop_cmd == pytest.approx(100.0 / (2.0 * A_REF_CMD))
    assert not m.avoidable                            # 8 m < 10 m needed at the measured decel
    assert m.avoidable_cmd                            # ... but 8 m > 6.25 m at 8.0 m/s^2
    cols["vru_cross_s"] = np.array([11.75 + 12.0])
    m = metrics_from_columns(cols, spec)
    assert m.d_avail == pytest.approx(12.0) and m.avoidable and m.avoidable_cmd
    # a run that never braked has no measured capability: nothing is assumed
    cols["a"] = np.zeros(t.size)
    m = metrics_from_columns(cols, spec)
    assert math.isnan(m.a_ref) and math.isnan(m.d_stop_meas) and not m.avoidable
    # without the crossing station the bound cannot be computed
    quiet = _full_cols(t, np.zeros(t.size))
    quiet["vru_start_t"] = np.array([4.0])
    m = metrics_from_columns(quiet, spec)
    assert math.isnan(m.d_avail) and math.isnan(m.d_stop_cmd) and not m.avoidable_cmd
    # a run with no VRU has no vru_start_t: every avoidability field stays nan / False
    m = metrics_from_columns(_full_cols(t, np.zeros(t.size)),
                             RunSpec("Town04_Opt", 0, 0.0, 13.9, 10.0))
    assert math.isnan(m.d_avail) and not m.avoidable


def test_summary_md_has_the_vru_table_marked_proposed(tmp_path) -> None:
    t = np.arange(0.0, 3.0, 0.05)
    spec = RunSpec("Town10HD_Opt", 2, 0.0, 20 / 3.6, 3.0, tag="vru_ped_20",
                   vru="pedestrian", vru_ttc=4.0)
    metrics = checks_of_run(_vru_cols(t), spec)
    csv_path, md_path = write_summary(tmp_path / "v", [(spec, metrics)])
    header = csv_path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"vru", "vru_ttc", "t_aeb_first", "t_fcw", "t_partial", "t_full", "min_gap",
            "collided", "v_impact", "vru_t_vis", "d_avail", "a_ref", "d_stop_meas",
            "d_stop_cmd", "avoidable", "avoidable_cmd"} <= set(header)
    md = md_path.read_text(encoding="utf-8")
    assert "Vulnerable-road-user cases [SIM-CARLA, not validated]" in md
    assert "NOT the UN R152 matrix" in md and "no conformity is claimed" in md
    assert "Euro NCAP CBNA/CPNC" in md                   # explicitly NOT claimed
    assert "KINEMATIC BOUND, BRAKE-ONLY, ZERO LATENCY" in md
    assert "| d_avail [m] | d_stop meas [m] | d_stop 8.0 [m] | avoidable |" in md
    assert "| vru_ped_20 | 5.56 | pedestrian | 4.00 |" in md
    assert "| yes |" in md and "5.00" in md                    # collided, impact speed


def test_validation_matrix_meets_the_val_01_minimums_for_every_case() -> None:
    from adas.carla_bridge.campaign import build_validation_matrix
    specs = build_validation_matrix()
    assert len({s.name for s in specs}) == len(specs)
    for tag in {s.tag for s in specs}:
        mine = [s for s in specs if s.tag == tag]
        assert len({s.map_name for s in mine}) == 3
        for m in {s.map_name for s in mine}:
            assert len({s.seed for s in mine if s.map_name == m}) == 5
            assert len({s.weather for s in mine if s.map_name == m}) == 3
    sign = next(s for s in specs if s.tag == "signs")
    assert spec_config(sign).signs and spec_config(sign).weather == sign.weather
