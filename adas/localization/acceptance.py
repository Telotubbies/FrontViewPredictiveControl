"""Localization acceptance, phases 1, 3 and 4 of MAP_LOCALIZATION_SLAM_DESIGN section 9 [SIM-SURROGATE].

    python -m adas.localization.acceptance [--seeds 30] [--out FILE.md]

Phase 1: estimator error and consistency, closed loop.  Phase 3: M9 against three small map
faults, onset = the vehicle reaches the faulty station.  Phase 4: the recorded sensor streams are
replayed with sensor faults, with and without landmarks ("lane only").  Truth is used for scoring
only.  The targets are the PROPOSED numbers of the design document and are never relaxed here.
"""
from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path as FsPath

import numpy as np

from adas.localization.frenet_ekf import Landmark
from adas.localization.replay import SensorStream, replay, stream_from_log
from adas.sim.runner import RunConfig, run_scenario
from adas.sim.scenario import Criteria, Faults, Scenario, _arc_clothoid, _loc, loc_catalogue

S_FAULT = 200.0         # [m] the map is wrong from here on (constant-radius part of the road)
T_SETTLE = 2.0          # [s] start-up transient of the 1 m station prior, not scored
NOMINAL = ("LOC-arc-R100-60", "LOC-scurve-50")
MAP_FAULTS = {
    "nominal": Faults(),
    "station +0.5 m": Faults(map_ds=0.5, map_s_from=S_FAULT),
    "curvature x1.2": Faults(map_kappa_scale=1.2, map_s_from=S_FAULT),
    "lateral +0.3 m": Faults(map_dl=0.3, map_s_from=S_FAULT),
}


def _road():
    return _arc_clothoid(100.0, 300.0)


def _scenario(name: str) -> Scenario:
    if name in MAP_FAULTS:
        return _loc(name, _road, 600.0, 50, 25.0, Criteria(), MAP_FAULTS[name])
    return next(s for s in loc_catalogue() if s.name == name)


def alarm_delay(alarm: np.ndarray, after: np.ndarray, t: np.ndarray) -> float:
    """[s] from the onset (first `after` tick) to the first tick with the alarm active. An alarm
    raised before the onset and still active there counts as 0 (landmarks are seen 80 m ahead);
    one that had cleared does not count. A car the alarm stopped before the onset counts as 0."""
    if not after.any():
        return 0.0 if alarm[-1] else math.inf
    hit = alarm & after
    return float(t[np.argmax(hit)] - t[np.argmax(after)]) if hit.any() else math.inf


def closed_loop(job: tuple[str, int]) -> dict:
    """One closed-loop run: phase 1 errors, phase 3 timing, and the sensor stream for phase 4."""
    name, seed = job
    log = run_scenario(_scenario(name), seed=seed, cfg=RunConfig(loc_mode="est"))
    c = {k: np.asarray(log.rows[k]) for k in ("t", "s", "s_est", "loc_var_s", "loc_nis",
                                              "loc_deg", "e_y", "state")}
    ok = c["t"] >= T_SETTLE
    err = c["s_est"] - c["s"]
    after = c["s"] >= S_FAULT
    mrm = np.array([str(s).endswith(("MRM", "SAFE_STOP")) for s in c["state"]])
    return dict(name=name, seed=seed, stream=stream_from_log(log), s0=float(c["s_est"][0]),
                s_rms=float(np.sqrt(np.mean(err[ok] ** 2))), s_max=float(np.abs(err[ok]).max()),
                nees=float(np.mean(err ** 2 / c["loc_var_s"])), nis=float(np.nanmean(c["loc_nis"])),
                t_deg=alarm_delay(c["loc_deg"].astype(bool), after, c["t"]),
                t_mrm=alarm_delay(mrm, after, c["t"]), mrm=bool(mrm.any()))


# --- phase 4: sensor faults on a recorded stream ----------------------------------------------

def _lm(st: SensorStream, fn) -> SensorStream:
    return replace(st, lm_obs=tuple(tuple(fn(i, obs)) for i, obs in enumerate(st.lm_obs)))


def _sensor_faults(st: SensorStream, rng: np.random.Generator) -> dict[str, SensorStream]:
    t = st.t
    gone = (t >= 8.0) & (t < 12.0)
    clutter = lambda i, o: (*o, *(((float(rng.uniform(5, 80)), float(rng.uniform(-0.6, 0.6))),)
                                  if rng.random() < 0.3 else ()))
    return {
        "nominal": st,
        "wheel scale +2 %": replace(st, v_m=st.v_m * 1.02),
        "gyro bias 0.01 rad/s": replace(st, r_m=st.r_m + 0.01),
        "lane camera lost 4 s": replace(st, lane_ey=np.where(gone, np.nan, st.lane_ey),
                                        lane_epsi=np.where(gone, np.nan, st.lane_epsi)),
        "landmark blackout 4 s": _lm(st, lambda i, o: () if gone[i] else o),
        "half of the landmarks missed": _lm(st, lambda i, o: [x for x in o if rng.random() < 0.5]),
        "clutter, 30 % of ticks": _lm(st, clutter),
        "range bias +0.5 m": _lm(st, lambda i, o: [(r + 0.5, b) for r, b in o]),
    }


def fault_matrix(run: dict) -> list[tuple[str, float, float, float, float, float]]:
    """(fault, s_rms fused, s_rms lane only, e_y rms fused, e_y rms lane only, heading rms)."""
    sc, st0 = _scenario(run["name"]), run["stream"]
    path = sc.road()
    marks = tuple(Landmark(i, s, l) for i, (s, l) in enumerate(sc.poles))
    ok = st0.t >= T_SETTLE
    rms = lambda e: float(np.sqrt(np.mean(e[ok] ** 2)))
    rows = []
    for name, st in _sensor_faults(st0, np.random.default_rng(run["seed"])).items():
        a, b = (replay(st, path, m, s0=run["s0"]) for m in (marks, ()))
        rows.append((name, rms(a.est_s - st.s_true), rms(b.est_s - st.s_true),
                     rms(a.est_ey - st.e_y_true), rms(b.est_ey - st.e_y_true),
                     rms(a.est_epsi - st.e_psi_true)))
    return rows


# --- report ------------------------------------------------------------------------------------

def _verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def phase1(runs: list[dict], matrix: list[list[tuple]]) -> list[str]:
    out = ["## Phase 1: estimator, closed loop", "",
           "| road | station RMS worst seed (<= 0.20 m) | station max (<= 0.50 m) | e_y RMS (<= 0.10 m)"
           " | heading RMS (<= 0.5 deg) | landmark NIS / dof (0.8 to 1.2) | station NEES, 95 % CI |"
           " verdict |", "|---|---|---|---|---|---|---|---|"]
    for name in NOMINAL:
        idx = [i for i, r in enumerate(runs) if r["name"] == name]
        rr = [runs[i] for i in idx]
        s_rms, s_max = max(r["s_rms"] for r in rr), max(r["s_max"] for r in rr)
        ey = max(matrix[i][0][3] for i in idx)
        psi = math.degrees(max(matrix[i][0][5] for i in idx))
        nis = float(np.mean([r["nis"] for r in rr])) / 2.0
        nees = np.array([r["nees"] for r in rr])
        half = 2.0 * nees.std(ddof=1) / math.sqrt(len(nees)) if len(nees) > 1 else math.nan
        ok = s_rms <= 0.20 and s_max <= 0.50 and ey <= 0.10 and psi <= 0.5 and 0.8 <= nis <= 1.2
        out.append(f"| {name} | {s_rms:.3f} | {s_max:.3f} | {ey:.3f} | {psi:.3f} | {nis:.3f} | "
                   f"{nees.mean():.2f} +- {half:.2f} | {_verdict(ok)} |")
    return out


def phase3(runs: list[dict]) -> list[str]:
    out = ["", "## Phase 3: M9 against map faults", "",
           "| map fault | degraded within 0.3 s | MRM within 1.0 s | worst degraded [s] | worst MRM [s]"
           " | verdict |", "|---|---|---|---|---|---|"]
    for name in list(MAP_FAULTS)[1:]:
        rr = [r for r in runs if r["name"] == name]
        n, eps = len(rr), 1e-6
        d = sum(r["t_deg"] <= 0.3 + eps for r in rr)
        m = sum(r["t_mrm"] <= 1.0 + eps for r in rr)
        out.append(f"| {name} | {d}/{n} | {m}/{n} | {max(r['t_deg'] for r in rr):.2f} | "
                   f"{max(r['t_mrm'] for r in rr):.2f} | {_verdict(d == m == n)} |")
    nom = [r for r in runs if r["name"] in ("nominal", *NOMINAL)]
    bad = sum(r["mrm"] for r in nom)
    return out + ["", f"False MRM in nominal runs: {bad} of {len(nom)} ({_verdict(bad == 0)})."]


def phase4(runs: list[dict], matrix: list[list[tuple]]) -> list[str]:
    rows = [m for r, m in zip(runs, matrix) if r["name"] in NOMINAL]
    out = ["", "## Phase 4: gain over lane only, with sensor faults (mean RMS over runs)", "",
           "| sensor fault | station, lane + landmarks [m] | station, lane only [m] | gain |"
           " e_y, lane + landmarks [m] | e_y, lane only [m] |", "|---|---|---|---|---|---|"]
    for k, (name, *_rest) in enumerate(rows[0]):
        a = np.mean([m[k][1:5] for m in rows], axis=0)
        out.append(f"| {name} | {a[0]:.3f} | {a[1]:.3f} | {a[1] / a[0]:.1f}x | {a[2]:.4f} | {a[3]:.4f} |")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--out", type=FsPath)
    a = ap.parse_args(argv)
    jobs = [(n, s) for n in (*NOMINAL, *MAP_FAULTS) for s in range(a.seeds)]
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(closed_loop, jobs))
        scored = [r for r in runs if r["name"] in NOMINAL]
        matrix = list(pool.map(fault_matrix, scored))
    text = "\n".join([f"# Localization acceptance, {a.seeds} seeds [SIM-SURROGATE]", "",
                      *phase1(scored, matrix), *phase3(runs), *phase4(scored, matrix), ""])
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
