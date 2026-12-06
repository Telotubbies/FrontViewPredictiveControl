"""P5 control tracking evaluation on the sim scenarios (lattice + perception health ON).

Per run, over ENGAGED ticks only (STANDBY/DEGRADED/MRM are not tracking the plan):
  lateral  = |e_y - e_y_ref|  (truth offset from the planned path; e_y_ref = lattice/behaviour
             offset, 0 on the lane centre), reported as p95 and max;
  speed_err_vs_cmd_p95  = |v - v_ref| p95, v_ref = the rate-limited reference the controller is
             actually commanded to track (roadmap P5 "track the QP trajectory"); NO exclusion;
             this is the PASS/FAIL number;
  speed_err_vs_step_p95 = |v - v_target| p95, v_target = the raw step reference, with the
             exclusion below; reported only.
Exclusion rule (speed only): a tick is dropped when the commanded reference changes faster than
the vehicle can follow, |d v_target / dt| > VehicleParams.a_max (3.0 m/s^2, a drive limit), and
for EXCL_AFTER ticks after it (the first-order accel lag, ~4 tau_accel at dt = 0.05).
Exit (never relaxed): lateral p95 <= 0.2 m and speed p95 <= 0.5 m/s, per run.
No controller gain is tuned here; this only measures.
"""
from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass

import numpy as np

from adas.core.types import VehicleParams
from adas.sim.runner import RunConfig, RunLog, run_scenario
from adas.sim.scenario import catalogue

LAT_P95_MAX = 0.2      # [m] roadmap P5 exit
SPD_P95_MAX = 0.5      # [m/s] roadmap P5 exit
EXCL_AFTER = 4         # [ticks] 4 tau_accel / dt after a rate-limited reference change
PREFIXES = ("LK-", "STR-", "TSR-")


@dataclass(frozen=True, slots=True)
class TrackingResult:
    name: str
    n_ticks: int
    n_excluded: int
    lat_p95: float
    lat_max: float
    speed_err_vs_cmd_p95: float
    speed_err_vs_step_p95: float

    @property
    def passed(self) -> bool:
        return self.lat_p95 <= LAT_P95_MAX and self.speed_err_vs_cmd_p95 <= SPD_P95_MAX


def tracking_metrics(name: str, e_y, e_y_ref, v, v_target, state, dt: float,
                     a_lim: float = VehicleParams().a_max, v_ref=None) -> TrackingResult:
    e_y, e_y_ref, v, v_t = (np.asarray(x, float) for x in (e_y, e_y_ref, v, v_target))
    v_r = v_t if v_ref is None else np.asarray(v_ref, float)
    eng = np.asarray(state) == "ENGAGED"
    rate = np.abs(np.diff(v_t, prepend=v_t[:1])) / dt
    fast = rate > a_lim
    excl = np.zeros_like(fast)
    for i in np.flatnonzero(fast):
        excl[i:i + EXCL_AFTER + 1] = True
    lat = np.abs(e_y - e_y_ref)[eng]
    keep = eng & ~excl
    spd = np.abs(v - v_t)[keep]
    cmd = np.abs(v - v_r)[eng]
    p95 = lambda x: float(np.percentile(x, 95)) if x.size else float("nan")  # noqa: E731
    return TrackingResult(name, int(eng.sum()), int((eng & excl).sum()), p95(lat),
                          float(lat.max()) if lat.size else float("nan"), p95(cmd), p95(spd))


def result_of_log(log: RunLog) -> TrackingResult:
    return tracking_metrics(log.scenario, log.col("e_y"), log.col("e_y_ref"), log.col("v"),
                            log.col("v_target"), log.col("state"), log.dt,
                            v_ref=log.col("v_ref"))


def evaluate_tracking(seed: int = 0, prefixes: tuple[str, ...] = PREFIXES
                      ) -> list[TrackingResult]:
    cfg = RunConfig(lattice_enabled=True, health_enabled=True)
    return [result_of_log(run_scenario(sc, seed, cfg)) for sc in catalogue()
            if sc.name.startswith(prefixes)]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = ap.parse_args(argv).out
    res = evaluate_tracking()
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tracking.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "n_ticks", "n_excluded", "lat_p95", "lat_max", "speed_err_vs_cmd_p95",
                    "speed_err_vs_step_p95", "pass"])
        for r in res:
            w.writerow([r.name, r.n_ticks, r.n_excluded, f"{r.lat_p95:.4f}", f"{r.lat_max:.4f}",
                        f"{r.speed_err_vs_cmd_p95:.4f}",
                        f"{r.speed_err_vs_step_p95:.4f}", r.passed])
    print(f"{sum(r.passed for r in res)}/{len(res)} pass")


if __name__ == "__main__":
    main()
