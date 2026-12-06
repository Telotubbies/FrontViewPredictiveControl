"""P7 CARLA-Leaderboard-style scoring and the A/B/C suite runner.

Driving Score = route completion x product of infraction penalties (Leaderboard coefficients).
Stop-sign violations are not measured (the stack has no stop-sign logic: stop = 0 by construction).

  python -m adas.eval.leaderboard run       --routes R.json --out DIR --host H   # one run per route x config
  python -m adas.eval.leaderboard summarize --routes R.json --out DIR            # tables + P4/P7 verdicts
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

PENALTY = {"pedestrian": 0.50, "vehicle": 0.60, "static": 0.65, "red_light": 0.70, "stop": 0.80}
JERK_MAX = 2.5            # [m/s^3]
JERK_FRAC = 0.95          # share of ticks that must stay within JERK_MAX
EGO_HIT_V = 0.5           # [m/s] a contact below this speed is not ego-caused
LEAD_IN_M = 5.0           # run_carla starts its path this far behind the spawn
MOVING_V = 0.5
JERK_WIN_S = 0.35
NEAR_M = 8.0              # a collision with no actor this close is a static object
P4 = {"completion": 0.90, "comfort_frac": JERK_FRAC}
P7_RATIO = 0.8

# A = oracle (truth objects); B = yolo26n -> tracker objects; C = B + CAN drop + camera drop.
CONFIGS = {
    "A": [],
    "B": ["--twin", "--camera", "shadow", "--object-source", "ai", "--imm-tracker"],
    "C": ["--twin", "--camera", "shadow", "--object-source", "ai", "--imm-tracker",
          "--can-drop-every", "7", "--cam-drop-every", "100"],
    # F = A + the opt-in fixes that exist so far (truth-assisted perception, like A).
    "F": ["--caution-after-cap", "--safe-stop-recover", "3.0", "--acc-auto-resume",
          "--lane-kappa-max", "0.25", "--prediction", "--pjso"],
    # R = real car: GNSS/IMU/wheel speed/camera/LiDAR/radar + HD map only, no simulator truth.
    "R": ["--sensor-only", "--caution-after-cap", "--safe-stop-recover", "3.0",
          "--acc-auto-resume", "--lane-kappa-max", "0.25",
          "--so-opt", "gnss-bias", "--so-opt", "long-map-lane", "--so-opt", "light-strip"],
}
# DEPRECATED: A, B, C, F, R are kept so old result dirs stay readable. Use the two eval configs:
#   SIM  = F (truth-assisted perception, the upper reference)
#   REAL = R + the open-source components added by the REAL programme (sensors + HD map only).
CONFIGS["SIM"] = list(CONFIGS["F"])
CONFIGS["REAL"] = list(CONFIGS["R"]) + ["--so-opt", "ekf-robust", "--so-opt", "lidar-loc", "--so-opt", "rss",
                         "--so-opt", "pp-det", "--so-opt", "lane-net", "--so-opt", "parallel",
                         "--so-opt", "async-loc", "--so-opt", "learned-pred"]
DEPRECATED = ("A", "B", "C", "F", "R")
DEFAULT_CONFIGS = ["SIM", "REAL"]
COMMON = ["--lattice", "--perception-health", "--imm-tracker", "--vru-caution",
          "--j-kappa-cap", "2.5", "--lights", "--npc", "10"]
MODEL = "~/fvpc_adas/models/yolo26n.pt"


@dataclass
class RunScore:
    completion: float
    driving_score: float
    route_len_m: float
    collisions: int
    ego_collisions: int
    red_lights: int
    stops: int
    timed_out: bool
    jerk_p95: float
    jerk_ok_frac: float
    n_moving: int
    comfort_ok: bool
    end_reason: str


def jerk_mag(cols: dict) -> tuple[np.ndarray, np.ndarray]:
    """(|jerk| per tick, moving mask): d/dt of the logged a and a_y, Savitzky-Golay as comfort.py."""
    t = np.asarray(cols["t"], float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.05
    win = max(5, int(round(JERK_WIN_S / dt)) | 1)
    mask = np.asarray(cols["v"], float) > MOVING_V
    if len(t) < win:
        return np.zeros(len(t)), mask
    d = [savgol_filter(np.asarray(cols[k], float), win, 2, deriv=1, delta=dt) for k in ("a", "a_y")]
    return np.hypot(*d), mask


def collision_kind(cols: dict) -> str:
    """pedestrian / vehicle / static from the last logged actor snapshot (width < 1 m = walker)."""
    snap = list(cols["actors"][-1]) if "actors" in cols and len(cols["actors"]) else []
    s_ego = float(np.asarray(cols["so_gt_s"] if "so_gt_s" in cols else cols["s"], float)[-1])
    near = [a for a in snap if abs(a[1] + 0.5 * a[3] - s_ego) < NEAR_M]
    if not near:
        return "static"
    best = min(near, key=lambda a: abs(a[1] + 0.5 * a[3] - s_ego))
    return "pedestrian" if best[4] < 1.0 else "vehicle"


def score_run(cols: dict, route_len_m: float, end_reason: str,
              kind: str | None = None) -> RunScore:
    s = np.asarray(cols["so_gt_s"] if "so_gt_s" in cols else cols["s"], float)  # R: progress is scored on the TRUE station
    done = 1.0 if end_reason == "path_end" else float(np.clip((s[-1] - LEAD_IN_M) / route_len_m, 0, 1))
    hit = np.asarray(cols["collided"], bool)
    n_hit = int(hit.any())
    ego_hit = int(n_hit and float(np.asarray(cols["v"], float)[int(np.argmax(hit))]) >= EGO_HIT_V)
    red = np.asarray(cols["sig_ran_red"], bool)
    n_red = int(np.sum(red[1:] & ~red[:-1]) + red[0])
    ds = done
    if n_hit:
        ds *= PENALTY[kind or (collision_kind(cols) if "actors" in cols else "vehicle")]
    ds *= PENALTY["red_light"] ** n_red
    jerk, moving = jerk_mag(cols)
    j = jerk[moving]
    ok_frac = float(np.mean(j <= JERK_MAX)) if j.size else 1.0
    return RunScore(done, ds, route_len_m, n_hit, ego_hit, n_red, 0, end_reason == "time",
                    float(np.percentile(j, 95)) if j.size else 0.0, ok_frac, int(j.size),
                    ok_frac >= JERK_FRAC, end_reason)


def aggregate(scores: list[RunScore]) -> dict:
    n = len(scores)
    km = sum(s.completion * s.route_len_m for s in scores) / 1000.0
    moving = sum(s.n_moving for s in scores)
    return {
        "runs": n,
        "driving_score": sum(s.driving_score for s in scores) / n,
        "completion": sum(s.completion for s in scores) / n,
        "collisions": sum(s.collisions for s in scores),
        "ego_collisions": sum(s.ego_collisions for s in scores),
        "collisions_per_km": sum(s.collisions for s in scores) / km if km else float("nan"),
        "red_lights": sum(s.red_lights for s in scores),
        "stops": sum(s.stops for s in scores),
        "timeouts": sum(s.timed_out for s in scores),
        "comfort_frac": (sum(s.jerk_ok_frac * s.n_moving for s in scores) / moving) if moving else 1.0,
        "km": km,
        "n_failed": sum(s.end_reason == "missing" for s in scores),
    }


def p4_exits(agg: dict) -> dict:
    return {"completion>=90%": "PASS" if agg["completion"] >= P4["completion"] else "MISS",
            "ego_collisions==0": "PASS" if agg["ego_collisions"] == 0 else "MISS",
            "red_lights==0": "PASS" if agg["red_lights"] == 0 else "MISS",
            "jerk95<=2.5": "PASS" if agg["comfort_frac"] >= P4["comfort_frac"] else "MISS"}


def p7_exit(ds_b: float, ds_a: float) -> str:
    return "PASS" if ds_b >= P7_RATIO * ds_a else "MISS"


# ---------------------------------------------------------------- runner / summary (CLI)

def run_cmd(route: dict, cfg: str, out: Path, host: str, port: int, v_set: float = 13.9) -> list[str]:
    seconds = route["length_m"] / (0.5 * v_set) + 30.0           # time-out: half the set speed
    cmd = [sys.executable, "-m", "adas.carla_bridge.run_carla", "--map", route["town"],
           "--spawn-index", str(route["spawn"]), "--v-set", str(v_set), "--seconds", f"{seconds:.0f}",
           "--path-length", str(route["length_m"]), "--seed", "0", "--host", host,
           "--port", str(port), "--out", str(out), *COMMON, *CONFIGS[cfg]]
    if cfg in ("B", "C"):
        cmd += ["--ai-model", str(Path(MODEL).expanduser())]
    return cmd


def cmd_run(a) -> int:
    routes = json.loads(Path(a.routes).read_text())
    out, failed = Path(a.out), 0
    log = out / "progress.log"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(r, c) for c in a.configs for r in routes]
    ran = 0
    for i, (r, c) in enumerate(jobs, 1):
        if a.max_jobs and ran >= a.max_jobs:
            return 75                    # the wrapper restarts CARLA (a long-lived server freezes its NPCs) and resumes
        d = out / c / r["id"]
        tries = d / "attempts"
        n = int(tries.read_text()) if tries.exists() else 0
        if (d / "run.npz").exists() or n >= 2:
            continue
        d.mkdir(parents=True, exist_ok=True)
        ran += 1
        tries.write_text(str(n + 1))
        t0 = time.time()
        with (d / "stdout.log").open("w") as fh:
            try:
                rc = subprocess.run(run_cmd(r, c, d, a.host, a.port), stdout=fh,
                                    stderr=subprocess.STDOUT, timeout=a.run_timeout).returncode
            except subprocess.TimeoutExpired:
                rc = -9
        failed += rc != 0
        with log.open("a") as fh:
            fh.write(f"{time.strftime('%H:%M:%S')} {i}/{len(jobs)} {c} {r['id']} rc={rc} "
                     f"{time.time() - t0:.0f}s\n")
    return 75 if failed else 0           # 75: the wrapper restarts CARLA and calls us again (resumes)


def load_scores(routes: list[dict], out: Path, cfg: str) -> list[tuple[dict, RunScore]]:
    rows = []
    for r in routes:
        f = out / cfg / r["id"] / "run.npz"
        if not f.exists() or not (f.parent / "run.meta.json").exists():
            # a crashed, timed-out or abandoned route scores zero; it is never dropped
            rows.append((r, RunScore(0.0, 0.0, r["length_m"], 0, 0, 0, 0, False, 0.0, 1.0, 0,
                                     False, "missing")))
            continue
        cols = dict(np.load(f, allow_pickle=True))
        meta = json.loads((f.parent / "run.meta.json").read_text())
        rows.append((r, score_run(cols, r["length_m"], meta["end_reason"][0])))
    return rows


def cmd_summarize(a) -> int:
    routes = json.loads(Path(a.routes).read_text())
    out, lines, ds = Path(a.out), [], {}
    with (out / "leaderboard.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "route", "holdout", *RunScore.__dataclass_fields__])
        for cfg in (*DEFAULT_CONFIGS, *DEPRECATED):
            rows = load_scores(routes, out, cfg)
            for r, s in rows:
                w.writerow([cfg, r["id"], r["holdout"], *asdict(s).values()])
            if not rows:
                continue
            for name, sel in (("suite", [s for r, s in rows if not r["holdout"]]),
                              ("holdout", [s for r, s in rows if r["holdout"]])):
                if not sel:
                    continue
                g = aggregate(sel)
                if name == "suite":
                    ds[cfg] = g["driving_score"]
                lines.append(f"{cfg} {name}: " + json.dumps({k: round(v, 3) for k, v in g.items()}))
                if g["n_failed"]:
                    ids = [r["id"] for r, s in rows if s.end_reason == "missing"
                           and r["holdout"] == (name == "holdout")]
                    lines.append(f"   {cfg} {name} FAILED routes (scored 0): {ids}")
                if name == "suite":
                    lines.append(f"   P4 exits {cfg}: {p4_exits(g)}")
    if "A" in ds and "B" in ds:
        lines.append(f"P7: DS_B={ds['B']:.3f} vs 0.8*DS_A={0.8 * ds['A']:.3f} -> {p7_exit(ds['B'], ds['A'])}")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "summarize"):
        p = sub.add_parser(name)
        p.add_argument("--routes", required=True)
        p.add_argument("--out", required=True)
    r = sub.choices["run"]
    r.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=2000)
    r.add_argument("--run-timeout", type=float, default=1500.0)
    r.add_argument("--max-jobs", type=int, default=0, help="exit 75 after this many runs (wrapper restarts CARLA)")
    a = ap.parse_args(argv)
    return cmd_run(a) if a.cmd == "run" else cmd_summarize(a)


if __name__ == "__main__":
    raise SystemExit(main())
