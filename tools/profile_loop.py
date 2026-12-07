"""Per-stage and end-to-end latency profiler for the ADAS surrogate tick loop.

Purpose:
    Measures per-stage and total tick latency (p50, p95, p99, mean, max in ms)
    for ``adas.sim.pipeline.stack_step`` on a surrogate scenario and checks the
    loop p99 against the SDLC §3 real-time budget (< 45 ms).

Units & Frames:
    Latency metrics in milliseconds (ms); simulation time in seconds (s);
    vehicle state in SI units and path Frenet frame (``s`` forward, ``e_y``
    positive to the right).

Status:
    [SIM-SURROGATE]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import adas.sim.pipeline as pipeline_mod
from adas.control.common import make_lateral_input
from adas.sim.lateral_harness import initial_state_on_path
from adas.sim.pipeline import stack_init, stack_setup, stack_step
from adas.sim.runner import (
    EGO_S0,
    LOC_RNG_STREAM,
    PATH_END_MARGIN,
    RunConfig,
    _Actor,
    _advance_actors,
    _bumper_stations,
    _truth_gap_and_collision,
    _world_obs,
)
from adas.sim.scenario import catalogue
from adas.vehicle.plant import plant_step

DEFAULT_SCENARIO: str = "LK-arc-R100-50"
DEFAULT_TICKS: int = 100
DEFAULT_WARMUP: int = 10
DEFAULT_SEED: int = 0
DEFAULT_BUDGET_MS: float = 45.0

# Stage callables inside adas.sim.pipeline to time via non-invasive wrapping.
_STAGE_HOOKS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("perception_lane", ("measure_lane", "track_lane")),
    ("perception_objects", ("measure_objects", "sign_objects")),
    ("localization", ("_loc_tick",)),
    ("lateral_control", ("_candidates",)),
    ("aeb", ("aeb_step",)),
    ("monitors", ("monitor_step",)),
    ("supervisor", ("supervisor_step",)),
    ("longitudinal", ("_longitudinal",)),
    ("arbiter", ("arbiter_step",)),
)


@contextlib.contextmanager
def _instrument_pipeline_stages(
    accumulators: dict[str, list[float]],
    tick_buckets: dict[str, float],
) -> Iterator[None]:
    """Temporarily wrap pipeline stage callables to accumulate per-tick ms."""
    originals: dict[str, Callable[..., Any]] = {}
    try:
        for stage_name, attr_names in _STAGE_HOOKS:
            accumulators.setdefault(stage_name, [])
            for attr in attr_names:
                orig = getattr(pipeline_mod, attr)
                originals[attr] = orig

                def _make_wrapper(
                    fn: Callable[..., Any],
                    bucket: str,
                ) -> Callable[..., Any]:
                    def _wrapped(*args: Any, **kwargs: Any) -> Any:
                        t0 = time.perf_counter()
                        try:
                            return fn(*args, **kwargs)
                        finally:
                            tick_buckets[bucket] = (
                                tick_buckets.get(bucket, 0.0) + (time.perf_counter() - t0) * 1e3
                            )

                    return _wrapped

                setattr(pipeline_mod, attr, _make_wrapper(orig, stage_name))
        yield
    finally:
        for attr, orig in originals.items():
            setattr(pipeline_mod, attr, orig)


def _stats_ms(samples: Sequence[float]) -> dict[str, float]:
    """Compute summary latency statistics (ms) for a non-empty sample list."""
    if not samples:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(samples, dtype=float)
    return {
        "p50_ms": float(np.percentile(arr, 50.0)),
        "p95_ms": float(np.percentile(arr, 95.0)),
        "p99_ms": float(np.percentile(arr, 99.0)),
        "mean_ms": float(np.mean(arr)),
        "max_ms": float(np.max(arr)),
    }


def profile_surrogate_loop(
    scenario_name: str = DEFAULT_SCENARIO,
    ticks: int = DEFAULT_TICKS,
    warmup: int = DEFAULT_WARMUP,
    seed: int = DEFAULT_SEED,
    loc_mode: str = "gt",
    budget_ms: float = DEFAULT_BUDGET_MS,
) -> dict[str, Any]:
    """Profile per-stage and total tick latency on a surrogate scenario."""
    if ticks <= 0:
        raise ValueError(f"ticks must be > 0, got {ticks}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    scenarios = {sc.name: sc for sc in catalogue()}
    if scenario_name not in scenarios:
        raise ValueError(f"Unknown scenario {scenario_name!r}")
    sc = scenarios[scenario_name]

    cfg = RunConfig(loc_mode=loc_mode)
    plant_p = cfg.plant_p or cfg.p
    dt = cfg.dt
    rng = np.random.default_rng(seed)
    rng_loc = np.random.default_rng((seed, LOC_RNG_STREAM))

    path = sc.road()
    plant = initial_state_on_path(path, plant_p, EGO_S0, sc.e_y0, sc.v0, sc.e_psi0)
    actors = [_Actor(a.track_id, a.s0, a.v0, 0.0, a.lateral(0.0), a) for a in sc.actors]
    setup = stack_setup(sc, path)
    s0_true = make_lateral_input(plant, path, plant_p).rear.s if cfg.loc_mode == "est" else math.nan
    mem = stack_init(setup, cfg, rng_loc, s0_true)

    stage_samples: dict[str, list[float]] = {name: [] for name, _ in _STAGE_HOOKS}
    loop_samples: list[float] = []
    world_samples: list[float] = []
    tick_buckets: dict[str, float] = {}

    s_hint: float | None = None
    collided = False
    total_steps = warmup + ticks

    with _instrument_pipeline_stages(stage_samples, tick_buckets):
        for k in range(total_steps):
            t = k * dt
            t_w0 = time.perf_counter()
            truth = make_lateral_input(plant, path, plant_p, s_hint)
            s_hint = truth.rear.s
            if s_hint >= path.length - PATH_END_MARGIN:
                break
            obs = _world_obs(sc, k, t, dt, truth, plant, plant_p, actors, collided)
            w_pre_ms = (time.perf_counter() - t_w0) * 1e3

            tick_buckets.clear()
            t_s0 = time.perf_counter()
            out, mem = stack_step(obs, mem, setup, cfg, rng, rng_loc)
            stack_ms = (time.perf_counter() - t_s0) * 1e3

            t_w1 = time.perf_counter()
            if out.cmd is not None:
                plant = plant_step(plant, out.cmd, plant_p, dt)
            _advance_actors(actors, t, dt)
            s_front_n, s_back_n = _bumper_stations(s_hint + plant.v * dt, plant_p)
            _, hit = _truth_gap_and_collision(actors, s_front_n, s_back_n, obs.ego_l, plant_p)
            collided = collided or hit
            w_post_ms = (time.perf_counter() - t_w1) * 1e3

            if k >= warmup:
                loop_samples.append(stack_ms)
                world_samples.append(w_pre_ms + w_post_ms)
                for stage_name in stage_samples:
                    stage_samples[stage_name].append(tick_buckets.get(stage_name, 0.0))

    loop_stats = _stats_ms(loop_samples)
    world_stats = _stats_ms(world_samples)
    stages_report = {name: _stats_ms(vals) for name, vals in stage_samples.items()}
    within_budget = bool(loop_samples) and loop_stats["p99_ms"] < budget_ms

    return {
        "status_tag": "[SIM-SURROGATE]",
        "scenario": scenario_name,
        "loc_mode": loc_mode,
        "seed": seed,
        "warmup_ticks": warmup,
        "measured_ticks": len(loop_samples),
        "budget_ms": budget_ms,
        "within_budget": within_budget,
        "loop": loop_stats,
        "world_plant": world_stats,
        "stages": stages_report,
    }


def format_profile_table(report: dict[str, Any]) -> str:
    """Format profiling metrics as a readable aligned table."""
    lines = [
        f"ADAS Surrogate Tick Profile {report['status_tag']} "
        f"scenario={report['scenario']} ticks={report['measured_ticks']} "
        f"(warmup={report['warmup_ticks']}, loc_mode={report['loc_mode']})",
        "",
        f"{'Stage':<22} {'p50 (ms)':>10} {'p95 (ms)':>10} {'p99 (ms)':>10} {'mean (ms)':>10} {'max (ms)':>10}",
        "-" * 77,
    ]
    for stage_name, stats in report["stages"].items():
        lines.append(
            f"{stage_name:<22} {stats['p50_ms']:>10.3f} {stats['p95_ms']:>10.3f} "
            f"{stats['p99_ms']:>10.3f} {stats['mean_ms']:>10.3f} {stats['max_ms']:>10.3f}"
        )
    lines.append("-" * 77)
    loop = report["loop"]
    world = report["world_plant"]
    lines.append(
        f"{'TOTAL stack_step':<22} {loop['p50_ms']:>10.3f} {loop['p95_ms']:>10.3f} "
        f"{loop['p99_ms']:>10.3f} {loop['mean_ms']:>10.3f} {loop['max_ms']:>10.3f}"
    )
    lines.append(
        f"{'world/plant (sim)':<22} {world['p50_ms']:>10.3f} {world['p95_ms']:>10.3f} "
        f"{world['p99_ms']:>10.3f} {world['mean_ms']:>10.3f} {world['max_ms']:>10.3f}"
    )
    verdict = "PASS" if report["within_budget"] else "FAIL"
    lines.append("")
    lines.append(
        f"SDLC §3 Budget Check: loop p99 = {loop['p99_ms']:.3f} ms "
        f"vs < {report['budget_ms']:.1f} ms -> {verdict}"
    )
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile per-stage and total tick latency of the ADAS surrogate pipeline."
    )
    parser.add_argument(
        "--scenario",
        default=DEFAULT_SCENARIO,
        help=f"Scenario name from adas.sim.scenario.catalogue (default: {DEFAULT_SCENARIO}).",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=DEFAULT_TICKS,
        help=f"Number of measured ticks after warmup (default: {DEFAULT_TICKS}).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"Number of warmup ticks discarded before timing (default: {DEFAULT_WARMUP}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic PRNG seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--loc-mode",
        choices=("gt", "est"),
        default="gt",
        help="Localization mode (default: gt).",
    )
    parser.add_argument(
        "--budget-ms",
        type=float,
        default=DEFAULT_BUDGET_MS,
        help=f"Loop p99 latency budget in ms per SDLC §3 (default: {DEFAULT_BUDGET_MS}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for JSON profiling report.",
    )
    parser.add_argument(
        "--no-fail",
        action="store_true",
        help="Always exit 0 even if loop p99 exceeds --budget-ms.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = _parse_args(argv)
    report = profile_surrogate_loop(
        scenario_name=args.scenario,
        ticks=args.ticks,
        warmup=args.warmup,
        seed=args.seed,
        loc_mode=args.loc_mode,
        budget_ms=args.budget_ms,
    )
    print(format_profile_table(report))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not report["within_budget"] and not args.no_fail:
        print(
            f"ERROR: loop p99 {report['loop']['p99_ms']:.3f} ms >= budget {report['budget_ms']:.1f} ms",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
