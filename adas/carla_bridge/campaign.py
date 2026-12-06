"""Closed-loop full-stack CARLA campaign: case x map matrix [SIM-CARLA, not validated].

    python -m adas.carla_bridge.campaign [--out DIR] [--host H] [--port P] [--seconds S]
                                        [--only SUBSTRING] [--matrix full|validation|camera]

Runs the FULL adas stack (perception chain, localization, AEB/ACC/LDW/TSR, monitors,
supervisor, arbiter - adas/sim/pipeline.py) against CARLA 1.0, one client at a time (CARLA
serves one client; a campaign must never fan out). Cases, each on Town04_Opt and Town10HD_Opt
at one spawn point per map (MAP_SPAWNS, first entry), except the VRU cases which run on
Town10HD_Opt only:

  nominal_gt    loc_mode="gt": truth station, surrogate lane sensor on CARLA truth
  nominal_est   loc_mode="est": Frenet EKF + M9 map trust on synthetic landmarks (25 m)
  ey0_0p5       start 0.5 m right of the lane centre (recovery)
  npc5          5 traffic-manager NPCs ahead in the ego and adjacent lanes (ACC/AEB targets)
  lead_brake    closest lead NPC brakes at full pedal from t = 8 s (AEB)
  vru_ped_{20,40,60}  a pedestrian (5 km/h) crosses the ego lane, ego cruise 20/40/60 km/h
  vru_cyc_{20,40,60}  a cyclist (15 km/h, a carla.Vehicle) crosses the lane, same speed grid
  vru_{ped,cyc}_vis_{20,40,60}  the same, but the VRU starts u * 4 s from the lane centre, so it
                      is moving and visible 4 s before the ego arrives (PROPOSED t_vis)

The VRU grid is PROPOSED (each run has one crossing VRU at a 4 s encounter time); it is NOT the
UN R152 test matrix nor the Euro NCAP CBNA/CPNC protocol (neither was read for this work), and
no conformity is claimed. The first six cases keep the ORIGINAL geometry (VRU held 1.5 m beyond
the lane edge until l0 / u before the ego arrives: a sudden-emergence case, < 1 s of lead for
the cyclist); the _vis_ six move the start out to l0 = u * t_vis. --only SUBSTRING runs a subset
of the cells (e.g. --only vru).

Every VRU row also carries an AVOIDABILITY column: at the tick the crossing started, d_avail is
the ego front bumper to the crossing point, v0 the ego speed, and d_stop = v0^2 / (2 a_ref) with
a_ref the peak deceleration measured in that same run's a column (and, separately, the
8.0 m/s^2 the stack may command). avoidable = d_avail > d_stop. This is a KINEMATIC BOUND,
BRAKE-ONLY, ZERO LATENCY: it ignores the VRU's further motion, the fall time of the deceleration
and every stack delay, so it is a lower bound on what the ego needed, not a verdict on the AEB.

Per run it writes run.csv/run.npz (+run.meta.json) and one row of summary.csv plus a
summary.md table. One Rerun .rrd is written per case tag, under <out>/rerun/.

Pass criteria are the surrogate campaign's PROPOSED numbers from
docs/project_design/REQUIREMENTS_SPECIFICATION.md CTL-09 (RMS(e_y) <= 0.20 m, max|e_y| <=
0.50 m, a_y <= 3 m/s^2), applied to the steady window for the e_y0 runs, plus the checks of
adas.sim.metrics (safety/liveness properties and the scenario criteria) on the same log. A
check whose antecedent never occurs is reported not_applicable, never as a pass.

What is CARLA truth and what is surrogate is stated in adas/carla_bridge/world.py: CARLA
supplies the ego motion, the NPCs, the collision contact and the lane geometry; perception is
still the surrogate sensor model (no camera) and the accel -> pedal map is PROPOSED, so
longitudinal results are not evidence. [SIM-CARLA, not validated]
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path as FsPath

import numpy as np

from adas.carla_bridge.run_carla import (
    DEFAULT_OUT_ROOT,
    VRU_TTC_DEFAULT,
    LoopConfig,
    add_stack_flags,
    carla_scenario,
    evaluate,
    run,
    with_stack_flags,
    write_run,
)
from adas.carla_bridge.world import bumper_stations, vru_speed
from adas.compliance.checks import CheckStatus, evaluate_all
from adas.core.types import VehicleParams
from adas.features.aeb import AebConfig

log = logging.getLogger("adas.carla_bridge.campaign")

# Spawn points chosen from a map probe of the first ~700 m of each route: one mostly gentle
# (|kappa| <= 0.006), one medium (0.014-0.030) and, where the map has one, a tight urban corner
# (|kappa| >= 0.1). Points whose route contains a |kappa| > 0.2 spike are excluded: that is a
# lane jump at a junction (path_along_lane follows next()[0]), not road geometry.
MAP_SPAWNS: dict[str, tuple[int, int, int]] = {
    "Town04_Opt": (0, 4, 23),
    "Town10HD_Opt": (2, 5, 7),
}
MAP_SPAWNS_VAL: dict[str, int] = {"Town04_Opt": 0, "Town10HD_Opt": 2, "Town05_Opt": 1}
# Town10HD_Opt and Town06_Opt have no speed-limit landmark at all; these routes pass a 30 mph sign.
SIGN_SPAWNS: dict[str, int] = {"Town04_Opt": 4, "Town05_Opt": 32, "Town03_Opt": 46}
# The detector was tuned on Town04_Opt 0 and 40, Town05_Opt 0 and Town10HD_Opt 0.
CAMERA_SPAWNS: tuple[tuple[str, int, float], ...] = (
    ("Town04_Opt", 4, 13.9), ("Town04_Opt", 23, 13.9), ("Town05_Opt", 1, 11.1),
    ("Town05_Opt", 32, 11.1), ("Town03_Opt", 46, 11.1), ("Town10HD_Opt", 5, 8.3))
WEATHERS: tuple[str, ...] = ("ClearNoon", "HardRainNoon", "ClearNight")
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
E_Y0_SET: tuple[float, ...] = (0.0, 0.5)          # [m] initial lateral offset, > 0 = right
V_SET: tuple[float, ...] = (8.3, 13.9)           # [m/s] 30 and 50 km/h
SECONDS = 40.0
SETTLE_WINDOW_S = 5.0                            # [s] excluded from the steady-window metrics
MAX_E_Y_NOMINAL = 0.5                            # [m] PROPOSED, CTL-09
MAX_A_Y_COMFORT = 3.0                            # [m/s^2] PROPOSED, CTL-09 comfort bound
SETTLED_FRACTION = 0.1                           # 90 % settling band = 10 % of |e_y0|
STALL_V = 0.5                                    # [m/s] v_end below this = a stalled run
V_SET_NOMINAL = 13.9                             # [m/s] the full-stack cases run at 50 km/h
LEAD_BRAKE_T = 8.0                               # [s] full-pedal brake of the lead NPC
FULL_MAPS: tuple[str, ...] = ("Town04_Opt", "Town10HD_Opt")
CASES: tuple[tuple[str, dict], ...] = (
    ("nominal_gt", {}),
    ("nominal_est", {"loc": "est"}),
    ("ey0_0p5", {"e_y0": 0.5}),
    ("npc5", {"npc": 5}),
    ("lead_brake", {"npc": 2, "lead_brake_t": LEAD_BRAKE_T}),
)
# Vulnerable-road-user cases: Town10HD_Opt only, one crossing VRU per run. The speed grid is
# PROPOSED (20/40/60 km/h of ego cruise speed); it is NOT the UN R152 test matrix and nothing
# here is claimed to conform to a regulation (that matrix was not read for this work).
VRU_MAP = "Town10HD_Opt"
VRU_TTC = VRU_TTC_DEFAULT                        # [s] VRU / lane-centre encounter time
VRU_SPEEDS_KMH: tuple[int, ...] = (20, 40, 60)
VRU_CASES: tuple[tuple[str, str, int], ...] = tuple(
    (f"vru_{abbr}_{kmh}", kind, kmh)
    for abbr, kind in (("ped", "pedestrian"), ("cyc", "cyclist"))
    for kmh in VRU_SPEEDS_KMH)
# Visible-crossing set: the VRU starts u * VRU_VIS_T from the lane centre, i.e. moving and
# visible VRU_VIS_T seconds before the ego reaches the crossing point. PROPOSED value.
VRU_VIS_T = 4.0                                  # [s] visible-crossing lead time
VRU_VIS_CASES: tuple[tuple[str, str, int], ...] = tuple(
    (f"vru_{abbr}_vis_{kmh}", kind, kmh)
    for abbr, kind in (("ped", "pedestrian"), ("cyc", "cyclist"))
    for kmh in VRU_SPEEDS_KMH)
A_REF_CMD = 8.0                                  # [m/s^2] PROPOSED brake-only reference decel


@dataclass(frozen=True, slots=True)
class RunSpec:
    """One campaign cell: a map, an exact spawn point, an initial offset and a cruise speed."""
    map_name: str
    spawn_index: int
    e_y0: float
    v_set: float
    seconds: float = SECONDS
    tag: str = ""                            # case name; "" keeps the plain matrix label
    loc: str = "gt"
    npc: int = 0
    lead_brake_t: float | None = None
    vru: str = "none"                        # "none" | "pedestrian" | "cyclist"
    vru_ttc: float = VRU_TTC                 # [s] VRU encounter time (unused for "none")
    vru_t_vis: float = 0.0                   # [s] visible-crossing lead (0 = sudden emergence)
    seed: int = 0
    weather: str | None = None               # carla.WeatherParameters preset
    signs: bool = False                      # feed the map's speed-limit signs to TSR
    camera: str = "off"                      # "off" | "shadow" | "control"

    @property
    def name(self) -> str:
        base = (f"{self.map_name}_s{self.spawn_index:02d}"
                f"_ey{int(round(100 * self.e_y0)):03d}"
                f"_v{int(round(10 * self.v_set)):03d}")
        base = f"{base}_{self.tag}" if self.tag else base
        return f"{base}_{self.weather}_seed{self.seed}" if self.weather else base


@dataclass(frozen=True, slots=True)
class RunMetrics:
    """One run's closed-loop metrics; nan means 'not measurable from this log'."""
    n_ticks: int = 0
    t_end: float = math.nan
    s_driven: float = math.nan
    v_end: float = math.nan
    final_state: str = ""
    max_abs_e_y: float = math.nan            # whole run
    max_abs_e_y_ss: float = math.nan         # steady window (t >= settle_s for e_y0 runs)
    rms_e_y: float = math.nan                # steady window
    rms_window_s: float = 0.0                # start of that window
    t_settle90_s: float = math.nan           # e_y0 runs only
    max_abs_a_y: float = math.nan            # whole run
    max_abs_delta: float = math.nan          # whole run
    kappa_min: float = math.nan              # signed path curvature actually driven
    kappa_max: float = math.nan
    stalled: bool = False
    pass_e_y: bool = False
    pass_a_y: bool = False
    end_reason: str = ""
    loc_nees: float = math.nan               # station NEES of loc_mode="est" runs
    loc_trust: float = math.nan              # fraction of ticks the map was trusted
    loc_s_err_rms: float = math.nan          # |s_est - s| RMS
    checks_pass: int = 0                     # adas.sim.metrics checks
    checks_fail: int = 0
    checks_na: int = 0                       # antecedent never occurred
    failed_checks: str = ""
    reg_pass: int = 0                        # adas.compliance checks (draft numbers)
    reg_fail: int = 0
    failed_reg: str = ""
    vru: str = ""                            # VRU kind of the case ("" = no VRU)
    vru_ttc: float = math.nan                # [s] requested encounter time
    vru_start_t: float = math.nan            # [s] tick the crossing started
    t_aeb_first: float = math.nan            # [s] first tick the AEB level was not OFF
    v_aeb_first: float = math.nan            # [m/s] ego speed on that tick
    t_fcw: float = math.nan                  # [s] first tick at the FCW stage
    t_partial: float = math.nan              # [s] first tick at PARTIAL
    t_full: float = math.nan                 # [s] first tick at FULL
    min_gap: float = math.nan                # [m] closest truth bumper gap of the run
    collided: bool = False                   # CARLA collision sensor latched
    v_impact: float = math.nan               # [m/s] ego speed on the collided tick
    vru_t_vis: float = math.nan              # [s] requested visible-crossing lead (0 = none)
    d_avail: float = math.nan                # [m] ego front -> crossing point at vru_start_t
    a_ref: float = math.nan                  # [m/s^2] peak decel measured in this run
    d_stop_meas: float = math.nan            # [m] v0^2 / (2 a_ref)
    d_stop_cmd: float = math.nan             # [m] v0^2 / (2 A_REF_CMD)
    avoidable: bool = False                  # d_avail > d_stop_meas (brake-only, zero latency)
    avoidable_cmd: bool = False              # d_avail > d_stop_cmd
    avoidable_lat: bool = False              # d_avail > v0 * AebConfig.t_sys + d_stop_cmd
    error: str = ""

    @property
    def kappa_max_abs(self) -> float:
        """Tightest corner driven; 1 / kappa_max_abs is its radius."""
        return max(abs(self.kappa_min), abs(self.kappa_max))


def build_matrix(spawns: dict[str, tuple[int, ...]] = MAP_SPAWNS,
                 e_y0: tuple[float, ...] = E_Y0_SET, v_sets: tuple[float, ...] = V_SET,
                 seconds: float = SECONDS) -> tuple[RunSpec, ...]:
    """Deterministic matrix: map (dict order) -> spawn -> offset -> speed. No duplicates."""
    return tuple(RunSpec(m, int(i), float(o), float(v), float(seconds))
                 for m, idxs in spawns.items() for i in idxs for o in e_y0 for v in v_sets)


def build_full_matrix(maps: tuple[str, ...] = FULL_MAPS,
                      seconds: float = SECONDS) -> tuple[RunSpec, ...]:
    """The full-stack matrix: map (outer, so the map loads once) -> case. Deterministic.

    The 12 VRU cases (6 sudden-emergence + 6 visible-crossing) are appended once, on VRU_MAP
    only (and only when that map is requested).
    """
    base = tuple(
        RunSpec(m, int(MAP_SPAWNS[m][0]), float(kw.get("e_y0", 0.0)), V_SET_NOMINAL,
                float(seconds), tag=name, loc=str(kw.get("loc", "gt")),
                npc=int(kw.get("npc", 0)), lead_brake_t=kw.get("lead_brake_t"))
        for m in maps for name, kw in CASES)
    if VRU_MAP not in maps:
        return base
    vru = tuple(
        RunSpec(VRU_MAP, int(MAP_SPAWNS[VRU_MAP][0]), 0.0, kmh / 3.6, float(seconds),
                tag=name, vru=kind, vru_ttc=VRU_TTC, vru_t_vis=t_vis)
        for cases, t_vis in ((VRU_CASES, 0.0), (VRU_VIS_CASES, VRU_VIS_T))
        for name, kind, kmh in cases)
    return base + vru


def build_validation_matrix(seconds: float = SECONDS) -> tuple[RunSpec, ...]:
    """VAL-01: 3 maps x 5 seeds per case; the 3 weathers rotate over the seeds on every map.

    Not the 3 x 3 x 5 product: weather changes only rendering, which no stack input reads (camera off), so a
    (seed, weather) pair per run covers every minimum of VAL-01 without 3x identical runs.
    """
    cells = [(name, kw, MAP_SPAWNS_VAL) for name, kw in CASES]
    cells.append(("signs", {"signs": True}, SIGN_SPAWNS))
    specs = tuple(
        RunSpec(m, spawn, float(kw.get("e_y0", 0.0)), V_SET_NOMINAL, float(seconds), tag=name,
                loc=str(kw.get("loc", "gt")), npc=int(kw.get("npc", 0)),
                lead_brake_t=kw.get("lead_brake_t"), seed=seed,
                weather=WEATHERS[(seed + i) % len(WEATHERS)], signs=bool(kw.get("signs")))
        for name, kw, spawns in cells
        for i, (m, spawn) in enumerate(spawns.items()) for seed in SEEDS)
    return tuple(sorted(specs, key=lambda s: s.map_name))       # each map loads once


def build_camera_matrix(seconds: float = SECONDS) -> tuple[RunSpec, ...]:
    """Lane camera on spawns that were NOT used to tune it: shadow (logged only), and control
    with the estimated station (M9 must be active when the camera steers)."""
    return tuple(
        RunSpec(m, spawn, 0.0, v, float(seconds), tag=f"cam_{camera}_{loc}", loc=loc,
                camera=camera)
        for m, spawn, v in CAMERA_SPAWNS
        for camera, loc in (("shadow", "gt"), ("control", "est")))


def only_matching(specs: tuple[RunSpec, ...], only: str | None) -> tuple[RunSpec, ...]:
    """The cells whose name contains `only` (the CLI --only filter); None keeps every cell."""
    return specs if not only else tuple(s for s in specs if only in s.name)


MATRICES = {"full": build_full_matrix, "validation": build_validation_matrix,
            "camera": build_camera_matrix}


def spec_config(spec: RunSpec) -> LoopConfig:
    """The run configuration of one cell (the only place a spec becomes a LoopConfig)."""
    return replace(LoopConfig(), v_set=spec.v_set, seconds=spec.seconds,
                   spawn_index=spec.spawn_index, e_y0=spec.e_y0, npc=spec.npc, loc=spec.loc,
                   lead_brake_t=spec.lead_brake_t, vru=spec.vru, vru_ttc=spec.vru_ttc,
                   vru_t_vis=spec.vru_t_vis, seed=spec.seed, weather=spec.weather,
                   signs=spec.signs, camera=spec.camera)


def _settle90(t: np.ndarray, e_y: np.ndarray, e_y0: float) -> float:
    """First time |e_y| stays within 10 % of |e_y0| to the end of the run; nan if never."""
    outside = np.nonzero(np.abs(e_y) > SETTLED_FRACTION * abs(e_y0))[0]
    if outside.size == 0:
        return float(t[0])
    after = int(outside[-1]) + 1
    return float(t[after]) if after < t.size else math.nan


def outcome_of(cols: dict[str, np.ndarray]) -> dict[str, object]:
    """Collision, impact speed, minimum truth gap and the AEB stage times of a logged run.

    "first AEB stage t" is the first tick the AEB reported a level other than OFF, i.e. the
    first warning/brake stage of adas/features/aeb.py - not a perception detection time (the
    in-path target that caused it is not logged). A missing column leaves the quantity nan.
    """
    out: dict[str, object] = {}
    gap = np.asarray(cols.get("gap", []), dtype=float)
    gap = gap[np.isfinite(gap)]
    out["min_gap"] = float(gap.min()) if gap.size else math.nan
    hit = bool(np.any(np.asarray(cols.get("collided", []), dtype=bool)))
    out["collided"] = hit
    v = np.asarray(cols.get("v", []), dtype=float)
    n_hit = int(np.argmax(np.asarray(cols.get("collided", []), dtype=bool))) if hit else -1
    out["v_impact"] = float(v[n_hit]) if 0 <= n_hit < v.size else math.nan
    aeb = np.asarray(cols.get("aeb", []), dtype=str)
    out["t_aeb_first"] = _first_t(cols, aeb != "OFF")
    out["t_fcw"] = _first_t(cols, aeb == "FCW")
    out["t_partial"] = _first_t(cols, aeb == "PARTIAL")
    out["t_full"] = _first_t(cols, aeb == "FULL")
    out["v_aeb_first"] = _at_t(cols, "v", out["t_aeb_first"])
    start = np.asarray(cols.get("vru_start_t", []), dtype=float)
    out["vru_start_t"] = float(start[0]) if start.size else math.nan
    return out


def _at_t(cols: dict[str, np.ndarray], name: str, t_query: object) -> float:
    """Value of column `name` at time `t_query` (nan when that time or column is missing)."""
    t = np.asarray(cols.get("t", []), dtype=float)
    col = np.asarray(cols.get(name, []), dtype=float)
    if not (isinstance(t_query, float) and math.isfinite(t_query)) or t.size != col.size:
        return math.nan
    return float(col[int(np.argmin(np.abs(t - t_query)))])


def _first_t(cols: dict[str, np.ndarray], mask: np.ndarray) -> float:
    """Time of the first True of `mask` (nan when never true or no time column)."""
    t = np.asarray(cols.get("t", []), dtype=float)
    hit = np.nonzero(np.asarray(mask, dtype=bool))[0] if mask.size else np.array([], int)
    return float(t[int(hit[0])]) if hit.size and int(hit[0]) < t.size else math.nan


def avoidability_of(cols: dict[str, np.ndarray], p: VehicleParams) -> dict[str, object]:
    """Brake-only kinematic bound at the tick the VRU crossing started (zero latency).

    d_avail is the crossing station minus the ego FRONT bumper station, v0 the ego speed, both
    at the logged tick nearest vru_start_t. d_stop = v0^2 / (2 a_ref) with a_ref the PEAK
    deceleration of this same run (max of -a over its finite a column) and, separately, with
    A_REF_CMD as the commanded capability. avoidable = d_avail > d_stop. It ignores the VRU's
    further motion and the deceleration build-up, so it is a lower bound, not an AEB verdict.
    A missing vru_start_t / vru_cross_s / a column leaves the quantities nan.
    """
    out: dict[str, object] = {"d_avail": math.nan, "a_ref": math.nan, "d_stop_meas": math.nan,
                              "d_stop_cmd": math.nan, "avoidable": False,
                              "avoidable_cmd": False, "avoidable_lat": False}
    start = np.asarray(cols.get("vru_start_t", []), dtype=float)
    cross = np.asarray(cols.get("vru_cross_s", []), dtype=float)
    t = np.asarray(cols.get("t", []), dtype=float)
    if not (start.size and cross.size and t.size
            and math.isfinite(float(start[0])) and math.isfinite(float(cross[0]))):
        return out
    i = int(np.argmin(np.abs(t - float(start[0]))))
    s = np.asarray(cols.get("s", []), dtype=float)
    v = np.asarray(cols.get("v", []), dtype=float)
    a = np.asarray(cols.get("a", []), dtype=float)
    if not (i < s.size and i < v.size):
        return out
    d_avail = float(cross[0]) - bumper_stations(float(s[i]), p)[0]
    v0 = float(v[i])
    d_cmd = v0 ** 2 / (2.0 * A_REF_CMD) if v0 > 0.0 else 0.0
    out.update(d_avail=d_avail, d_stop_cmd=d_cmd, avoidable_cmd=d_avail > d_cmd,
               avoidable_lat=d_avail > v0 * AebConfig().t_sys + d_cmd)
    a_finite = a[np.isfinite(a)]
    a_ref = float(-a_finite.min()) if a_finite.size else math.nan
    if a_ref > 0.0:                                   # no braking: no measured capability
        d_meas = v0 ** 2 / (2.0 * a_ref)
        out.update(a_ref=a_ref, d_stop_meas=d_meas, avoidable=d_avail > d_meas)
    return out


def metrics_from_columns(cols: dict[str, np.ndarray], spec: RunSpec,
                         settle_s: float = SETTLE_WINDOW_S) -> RunMetrics:
    """Closed-loop metrics of one run. Never raises on a short/empty log (nan metrics)."""
    t = np.asarray(cols.get("t", []), dtype=float)
    if t.size == 0:
        return RunMetrics(error="no ticks logged")
    e_y = np.asarray(cols["e_y"], dtype=float)
    v = np.asarray(cols["v"], dtype=float)
    a_y = np.asarray(cols["a_y"], dtype=float)
    steady = t >= settle_s if spec.e_y0 != 0.0 else np.ones(t.size, dtype=bool)
    if not steady.any():                              # log shorter than the settle window
        steady = np.ones(t.size, dtype=bool)
    a_y_abs = np.abs(a_y[np.isfinite(a_y)])
    kappa = np.asarray(cols["kappa"], dtype=float)
    nees, trust, s_err = _loc_stats(cols)
    return RunMetrics(
        n_ticks=int(t.size), t_end=float(t[-1]),
        s_driven=float(cols["s"][-1] - cols["s"][0]), v_end=float(v[-1]),
        final_state=str(np.asarray(cols["state"])[-1]),
        max_abs_e_y=float(np.max(np.abs(e_y))),
        max_abs_e_y_ss=float(np.max(np.abs(e_y[steady]))),
        rms_e_y=float(np.sqrt(np.mean(e_y[steady] ** 2))),
        rms_window_s=float(settle_s) if spec.e_y0 != 0.0 else 0.0,
        t_settle90_s=_settle90(t, e_y, spec.e_y0) if spec.e_y0 != 0.0 else math.nan,
        max_abs_a_y=float(a_y_abs.max()) if a_y_abs.size else math.nan,
        max_abs_delta=float(np.max(np.abs(np.asarray(cols["delta"], dtype=float)))),
        kappa_min=float(kappa.min()), kappa_max=float(kappa.max()),
        stalled=bool(v[-1] < STALL_V), end_reason=_end_reason(cols),
        loc_nees=nees, loc_trust=trust, loc_s_err_rms=s_err,
        pass_e_y=bool(np.max(np.abs(e_y[steady])) < MAX_E_Y_NOMINAL),
        pass_a_y=bool(a_y_abs.size and a_y_abs.max() < MAX_A_Y_COMFORT),
        **outcome_of(cols), **avoidability_of(cols, spec_config(spec).stack.p))


def _end_reason(cols: dict[str, np.ndarray]) -> str:
    values = np.asarray(cols.get("end_reason", []))
    return str(values[0]) if values.size else ""


def _loc_stats(cols: dict[str, np.ndarray]) -> tuple[float, float, float]:
    """(station NEES, map-trust fraction, |s_est - s| RMS); nan for loc_mode="gt" runs."""
    var = np.asarray(cols.get("loc_var_s", []), dtype=float)
    s_true = np.asarray(cols.get("s", []), dtype=float)
    if s_true.size == 0 or not np.any(var > 0.0):
        return math.nan, math.nan, math.nan
    m = var > 0.0
    ds = np.asarray(cols["s_est"], dtype=float)[m] - s_true[m]
    trust = np.asarray(cols.get("loc_trust", []), dtype=float)
    return (float(np.mean(ds ** 2 / var[m])), float(np.mean(trust.astype(bool))),
            float(np.sqrt(np.mean(ds ** 2))))


def checks_of_run(cols: dict[str, np.ndarray], spec: RunSpec) -> RunMetrics:
    """adas.sim.metrics checks of one run, folded into the metrics row (never relaxed)."""
    cfg = spec_config(spec)
    checks = evaluate(cols, carla_scenario(spec.name, None, cfg), cfg.stack)
    failed = [c for c in checks if not c.ok and not c.not_applicable]
    legal = evaluate_all(cols)
    return replace(
        metrics_from_columns(cols, spec),
        checks_pass=sum(1 for c in checks if c.ok and not c.not_applicable),
        checks_fail=len(failed),
        checks_na=sum(1 for c in checks if c.not_applicable),
        failed_checks="; ".join(f"{c.name}: {c.detail}" for c in failed),
        reg_pass=sum(c.status is CheckStatus.PASS for c in legal),
        reg_fail=sum(c.status is CheckStatus.FAIL for c in legal),
        failed_reg="; ".join(f"{c.name}: {c.detail}" for c in legal
                             if c.status is CheckStatus.FAIL),
        vru=spec.vru, vru_ttc=spec.vru_ttc if spec.vru != "none" else math.nan,
        vru_t_vis=spec.vru_t_vis if spec.vru != "none" else math.nan)


def _fmt(x: float, width: int = 6, prec: int = 2) -> str:
    return f"{'-':>{width}}" if not math.isfinite(x) else f"{x:>{width}.{prec}f}"


def write_summary(out_dir: str | FsPath,
                  rows: list[tuple[RunSpec, RunMetrics]]) -> tuple[FsPath, FsPath]:
    """Write summary.csv and summary.md under out_dir; returns both paths."""
    out = FsPath(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = out / "summary.csv", out / "summary.md"
    fields = ("map", "spawn_index", "e_y0", "v_set", "seconds", "case", "loc", "npc",
              "lead_brake_t", "seed", "weather", "n_ticks", "t_end", "s_driven", "v_end", "final_state",
              "end_reason", "max_abs_e_y", "max_abs_e_y_ss", "rms_e_y", "rms_window_s",
              "t_settle90_s", "max_abs_a_y", "max_abs_delta", "kappa_min", "kappa_max",
              "kappa_max_abs", "stalled", "pass_e_y", "pass_a_y", "loc_nees", "loc_trust",
              "loc_s_err_rms", "checks_pass", "checks_fail", "checks_na", "failed_checks",
              "reg_pass", "reg_fail", "failed_reg",
              "vru", "vru_ttc", "t_aeb_first", "t_fcw", "t_partial", "t_full", "min_gap",
              "collided", "v_impact", "vru_start_t", "v_aeb_first", "vru_t_vis", "d_avail",
              "a_ref", "d_stop_meas", "d_stop_cmd", "avoidable", "avoidable_cmd", "avoidable_lat", "error")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(fields)
        for spec, m in rows:
            writer.writerow([spec.map_name, spec.spawn_index, spec.e_y0, spec.v_set,
                             spec.seconds, spec.tag or "matrix", spec.loc, spec.npc,
                             "" if spec.lead_brake_t is None else spec.lead_brake_t,
                             spec.seed, spec.weather or "server"]
                            + [getattr(m, f) for f in fields[11:]])
    md_path.write_text(_summary_md(rows), encoding="utf-8")
    return csv_path, md_path


def _md_row(spec: RunSpec, m: RunMetrics) -> str:
    """One markdown table row (dashes where a metric does not apply)."""
    checks = "-" if m.error else f"{m.checks_pass}/{m.checks_pass + m.checks_fail}"
    return (f"| {spec.map_name} | {spec.spawn_index} | {spec.e_y0:.1f} | {spec.v_set:.1f} "
            f"| {_fmt(m.max_abs_e_y, 5, 3)} | {_fmt(m.max_abs_e_y_ss, 5, 3)} "
            f"| {_fmt(m.rms_e_y, 5, 3)} | {_fmt(m.t_settle90_s, 4, 1)} "
            f"| {_fmt(m.max_abs_a_y)} | {_fmt(m.max_abs_delta, 6, 3)} "
            f"| {_fmt(m.kappa_max_abs, 6, 4)} | {_fmt(m.s_driven, 6, 1)} "
            f"| {_fmt(m.v_end, 4, 1)} | {m.final_state or '-'} "
            f"| {'PASS' if m.pass_e_y else 'FAIL'} | {'PASS' if m.pass_a_y else 'FAIL'} "
            f"| {spec.tag or 'matrix'} | {spec.loc} | {spec.npc} | {checks} "
            f"| {m.end_reason or '-'} | {_fmt(m.loc_nees, 6, 2)} "
            f"| {_fmt(m.loc_trust, 5, 2)} | {_fmt(m.loc_s_err_rms, 5, 2)} |")


MD_INTRO = (
    "# CARLA full-stack campaign [SIM-CARLA, not validated]", "",
    "The full ADAS stack (perception chain, localization, AEB/ACC/LDW/TSR, monitors, "
    "supervisor, arbiter) runs against CARLA 1.0; the CARLA bridge supplies the ego motion, the "
    "NPC actors, the collision contact and the lane geometry. Perception is still the "
    "SURROGATE sensor model fed by CARLA truth (no camera), and the accel -> pedal map is "
    "PROPOSED.", "",
    "PROPOSED pass criteria (docs/project_design/REQUIREMENTS_SPECIFICATION.md CTL-09):",
    f"max|e_y| < {MAX_E_Y_NOMINAL:.1f} m and max|a_y| < {MAX_A_Y_COMFORT:.1f} m/s^2, "
    f"applied to the steady window t >= {SETTLE_WINDOW_S:.0f} s for the e_y0 = 0.5 m runs. "
    "CTL-09 defines no step-recovery criterion: the e_y0 rows are reported, not certified.", "",
    "`checks` counts the adas.sim.metrics checks (P1-P8, L1-L4 and the scenario criteria) "
    "that pass over all checks that were applicable; not_applicable checks (antecedent never "
    "occurred) are excluded from the ratio and listed per case below when they failed.", "",
    f"t90 is the first time after which |e_y| stays inside {SETTLED_FRACTION:.0%} of |e_y0| "
    "to the end of the run, so a late curve-entry excursion postpones it; '-' means the "
    "criterion does not apply (e_y0 = 0).", "",
    "`nees s`, `trust` and `s_err rms` are the localization statistics of the loc_mode=est "
    "case (station NEES = mean (s_est - s)^2 / var_s, chi2(1); map-trust fraction; station "
    "error RMS). They are '-' for the gt cases, where there is no EKF.", "",
)
MD_OUTRO = (
    "", "Not covered: perception (no camera, no detector; measure_lane/measure_objects add "
    "surrogate noise to CARLA truth), the landmark map (synthetic poles every 25 m, not a "
    "survey), tyre and pedal identification (accel -> pedal map is PROPOSED). Longitudinal "
    "results are therefore not evidence.", "",
    "No real-world performance is claimed. [SIM-CARLA, not validated]",
)
MD_TABLE_HEAD = (
    "| map | spawn | e_y0 [m] | v_set [m/s] | max\\|e_y\\| | max\\|e_y\\| steady | rms e_y "
    "| t90 [s] | max\\|a_y\\| | max\\|delta\\| | \\|kappa\\|max | s [m] | v_end | state "
    "| pass e_y | pass a_y | case | loc | npc | checks | end | nees s | trust | s_err rms |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
)


VRU_TABLE_HEAD = (
    "| case | ego v_set [m/s] | VRU | vru ttc [s] | crossing starts [s] | first AEB stage "
    "t [s] | v at first AEB stage [m/s] | FCW t [s] | PARTIAL t [s] | FULL t [s] "
    "| min gap [m] | collided | v_impact [m/s] | d_avail [m] | d_stop meas [m] "
    "| d_stop 8.0 [m] | avoidable | avoidable, t_sys | checks |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
)


def _vru_row(spec: RunSpec, m: RunMetrics) -> str:
    """One VRU table row; a dash means the event never happened (or the run did not run)."""
    checks = "-" if m.error else f"{m.checks_pass}/{m.checks_pass + m.checks_fail}"
    hit = "-" if m.error else ("yes" if m.collided else "no")
    avble = "-" if m.error else ("yes" if m.avoidable else "no")
    return (f"| {spec.tag} | {spec.v_set:.2f} | {m.vru or spec.vru} "
            f"| {_fmt(m.vru_ttc, 4, 2)} | {_fmt(m.vru_start_t, 6, 2)} "
            f"| {_fmt(m.t_aeb_first, 6, 2)} | {_fmt(m.v_aeb_first, 6, 2)} "
            f"| {_fmt(m.t_fcw, 6, 2)} | {_fmt(m.t_partial, 6, 2)} | {_fmt(m.t_full, 6, 2)} "
            f"| {_fmt(m.min_gap, 6, 2)} | {hit} "
            f"| {_fmt(m.v_impact, 6, 2)} | {_fmt(m.d_avail, 6, 2)} "
            f"| {_fmt(m.d_stop_meas, 6, 2)} | {_fmt(m.d_stop_cmd, 6, 2)} "
            f"| {avble} | {'-' if m.error else 'yes' if m.avoidable_lat else 'no'} | {checks} |")


def _vru_md(rows: list[tuple[RunSpec, RunMetrics]]) -> list[str]:
    """The VRU section of summary.md (empty list when the campaign has no VRU cell)."""
    vru_rows = [(spec, m) for spec, m in rows if spec.vru != "none"]
    if not vru_rows:
        return []
    kinds = ", ".join(sorted({s.vru for s, _ in vru_rows}))
    return ["", "## Vulnerable-road-user cases [SIM-CARLA, not validated]", "",
            f"Each run spawns one VRU ({kinds}) that crosses the ego lane at a constant "
            f"PROPOSED speed (pedestrian 5 km/h, cyclist 15 km/h). The crossing station is "
            f"placed v_set * {VRU_TTC:.1f} s ahead of the station the ego would reach "
            f"{VRU_TTC:.1f} s after the start at its cruise speed; the crossing then BEGINS on "
            f"the first tick the ego is only l0 / VRU speed from that station at its measured "
            f"speed, so the VRU reaches the lane centre as the ego arrives. The ego starts every "
            f"run from rest, so 'crossing starts' is what the log shows, not {VRU_TTC:.1f} s.", "",
            f"TWO PROPOSED geometry sets share that code. The plain names keep the original "
            f"sudden-emergence geometry: the VRU waits 1.5 m beyond the right lane edge and "
            f"starts moving l0 / u before the ego arrives (~2.3 s for the pedestrian, ~0.8 s "
            f"for the cyclist). The `_vis_` names place the start at l0 = u * {VRU_VIS_T:.1f} s "
            f"from the lane centre, so the VRU is moving and visible {VRU_VIS_T:.1f} s before "
            f"the ego arrives (PROPOSED; e.g. {vru_speed('pedestrian') * VRU_VIS_T:.1f} m for "
            f"the pedestrian, {vru_speed('cyclist') * VRU_VIS_T:.1f} m for the cyclist - a spot "
            f"that may be blocked; it then moves towards the lane in 0.25 s steps and vru_t_cross "
            f"in run.meta.json holds the lead time achieved).", "",
            "`d_avail` / `d_stop` / `avoidable` are a KINEMATIC BOUND, BRAKE-ONLY, ZERO "
            "LATENCY, taken at the tick the crossing started: d_avail is the ego front bumper "
            "to the crossing point, d_stop meas = v0^2 / (2 a_ref) with a_ref the peak "
            f"deceleration measured in that same run, and d_stop 8.0 uses {A_REF_CMD:.1f} m/s^2 "
            "as the commanded capability. avoidable = d_avail > d_stop meas. The bound ignores "
            "the VRU's further motion and the brake build-up, so 'no' is not proof that no "
            "brake-only AEB could have avoided the event. `avoidable, t_sys` adds the stack's own "
            f"latency allowance: d_avail > v0 * {AebConfig().t_sys:.1f} s + d_stop 8.0. 'yes' there "
            "with a collision points at the AEB; 'yes' / 'no' at the geometry.", "",
            "The 20/40/60 km/h grid is PROPOSED and is NOT the UN R152 matrix nor the Euro NCAP "
            "CBNA/CPNC protocol (neither was read for this work); no conformity is claimed. The "
            "cyclist is a carla.Vehicle (vehicle.gazelle.omafiets) and is reported as "
            "ObjectKind.VEHICLE: the stack has no cyclist kind. 'first AEB stage t' is the "
            "first tick the AEB reported a level other than OFF (its warning/brake stage), "
            "not a perception detection time. A '-' means the event never happened.", "",
            *VRU_TABLE_HEAD, *[_vru_row(spec, m) for spec, m in vru_rows]]


def _summary_md(rows: list[tuple[RunSpec, RunMetrics]]) -> str:
    ok = [m for _, m in rows if not m.error]
    kmax = [m.kappa_max_abs for m in ok if math.isfinite(m.kappa_max_abs)]
    ksigned = [m.kappa_max for m in ok if math.isfinite(m.kappa_max)]
    kmin = [m.kappa_min for m in ok if math.isfinite(m.kappa_min)]
    lines = list(MD_INTRO)
    lines.append(f"Runs: {len(rows)} ({len(ok)} completed, {len(rows) - len(ok)} failed). "
                 f"pass e_y {sum(m.pass_e_y for m in ok)}/{len(ok)}, "
                 f"pass a_y {sum(m.pass_a_y for m in ok)}/{len(ok)}, "
                 f"metrics checks {sum(m.checks_pass for m in ok)} passed / "
                 f"{sum(m.checks_fail for m in ok)} failed / "
                 f"{sum(m.checks_na for m in ok)} not applicable.")
    lines.append("")
    if kmax:
        tightest = max(kmax)
        radius = f" (R = {1.0 / tightest:.1f} m)" if tightest > 0.0 else ""
        lines += [f"Route curvature actually driven: signed kappa in "
                  f"[{min(kmin):+.4f}, {max(ksigned):+.4f}] 1/m; tightest corner "
                  f"|kappa| = {tightest:.4f} 1/m{radius}.", ""]
    lines += list(MD_TABLE_HEAD)
    lines += [_md_row(spec, m) for spec, m in rows]
    lines += _vru_md(rows)
    early = [f"{spec.name}: {m.end_reason}" for spec, m in rows
             if m.end_reason and m.end_reason != "time"]
    if early:
        lines += ["", "Runs that ended early (not on the time limit):"] + \
                 [f"- {e}" for e in early]
    check_fails = [f"{spec.name}: {m.failed_checks}" for spec, m in rows if m.failed_checks]
    if check_fails:
        lines += ["", "Metrics check failures (never relaxed):"] + \
                 [f"- {f}" for f in check_fails]
    reg_fails = [f"{spec.name}: {m.failed_reg}" for spec, m in rows if m.failed_reg]
    lines += ["", f"adas.compliance checks (draft numbers, no conformity claimed): "
                  f"{sum(m.reg_pass for m in ok)} passed / {sum(m.reg_fail for m in ok)} failed."]
    lines += [f"- {f}" for f in reg_fails]
    stalled = [spec.name for spec, m in rows if m.stalled]
    if stalled:
        lines += ["", f"Stalled runs (v_end < {STALL_V:.1f} m/s): {', '.join(stalled)}."]
    failed = [f"{spec.name}: {m.error}" for spec, m in rows if m.error]
    if failed:
        lines += ["", "Failed runs:"] + [f"- {f}" for f in failed]
    lines += list(MD_OUTRO)
    return "\n".join(lines) + "\n"


def _default_out() -> FsPath:
    return FsPath(DEFAULT_OUT_ROOT) / f"campaign_full_{time.strftime('%Y%m%d-%H%M%S')}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m adas.carla_bridge.campaign",
                                 description="CARLA full-stack closed-loop campaign matrix.")
    ap.add_argument("--out", default=None,
                    help="output dir (default carla_runs/campaign_full_<ts>)")
    ap.add_argument("--host", default=os.environ.get("CARLA_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--no-rerun", action="store_true", help="skip the per-case .rrd files")
    ap.add_argument("--matrix", choices=tuple(MATRICES), default="full",
                    help="full = cases and VRU grid; validation = VAL-01 maps x seeds x weathers")
    ap.add_argument("--only", default=None, metavar="SUBSTRING",
                    help="run only the cells whose name contains SUBSTRING (e.g. vru)")
    add_stack_flags(ap)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = FsPath(args.out) if args.out else _default_out()
    rows: list[tuple[RunSpec, RunMetrics]] = []
    specs = only_matching(MATRICES[args.matrix](seconds=args.seconds), args.only)
    if not specs:
        log.error("--only %r matches no cell of the matrix", args.only)
        return 1
    written: set[str] = set()                       # one .rrd per case tag, not per map
    for spec in specs:
        cfg = spec_config(spec)
        cfg = replace(cfg, stack=with_stack_flags(cfg.stack, args.j_kappa_cap, args.vru_caution,
                                                        args.lattice, args.perception_health,
                                                        args.caution_after_cap, args.safe_stop_recover,
                                                        args.acc_auto_resume))
        rrd = None
        if not args.no_rerun and spec.tag not in written:
            written.add(spec.tag)
            rrd = out / "rerun" / f"{spec.tag}.rrd"
        try:
            cols = run(host=args.host, port=args.port, map_name=spec.map_name, cfg=cfg,
                       rerun=rrd)
            write_run(cols, out / "runs" / spec.name)
            metrics = checks_of_run(cols, spec)
        except Exception as exc:                        # one bad cell must not kill the matrix
            log.error("FAILED %s: %r", spec.name, exc)
            metrics = RunMetrics(error=repr(exc))
        rows.append((spec, metrics))
        log.info("%-46s max|e_y|=%s a_y=%s v_end=%s checks=%s/%s", spec.name,
                 _fmt(metrics.max_abs_e_y), _fmt(metrics.max_abs_a_y),
                 _fmt(metrics.v_end, 4, 1), metrics.checks_pass,
                 metrics.checks_pass + metrics.checks_fail)
    csv_path, md_path = write_summary(out, rows)
    log.info("wrote %s and %s", csv_path, md_path)
    return 1 if any(m.error for _, m in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
