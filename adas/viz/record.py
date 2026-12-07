"""CLI: run catalogue scenarios and record them as Rerun recordings (command centre).

    python -m adas.viz.record [--seed N] [--out DIR] [NAME ...]

Per scenario writes <out>/<name>_s<seed>.rrd and .wav (warning sounds); open with `rerun <file>.rrd` (several files at
once compare runs). Video, if wanted, is captured from the viewer by screen recording. Default output folder is
B:\\06_Media\\ADAS_CommandCenter (user-approved media drive). No NAME = whole catalogue.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path as FsPath

from adas.hmi.cluster import write_wav
from adas.sim.runner import run_scenario
from adas.sim.scenario import catalogue

DEFAULT_OUT = FsPath(r"B:\06_Media\ADAS_CommandCenter")
log = logging.getLogger("adas.viz.record")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=FsPath, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    scenarios = {s.name: s for s in catalogue()}
    unknown = [n for n in args.names if n not in scenarios]
    if unknown:
        log.error("unknown scenario(s): %s\navailable: %s", unknown, ", ".join(scenarios))
        return 2
    from adas.viz.rerun_export import export_rerun       # heavy import only when needed

    failures = 0
    for name in args.names or list(scenarios):
        sc = scenarios[name]
        try:
            run = run_scenario(sc, seed=args.seed)
            out = export_rerun(run, sc.road(), args.out / f"{name}_s{args.seed}.rrd")
            wav = write_wav(args.out / f"{name}_s{args.seed}.wav", run.rows, run.dt)
            log.info("rrd %s, warning sounds %s", out, wav)
        except (OSError, ValueError, RuntimeError) as exc:
            failures += 1
            log.error("FAILED %s: %r", name, exc)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
