"""P6 fault-injection suite: sim closed loop, each fault a pure wrapper around the sim inputs.

Injection points (wrappers are applied by patching module attributes and always restored):
  camera_drop  scenario Faults.frame_stall for the rest of the run (no new frames)
  camera_dark  health_step input luma/var forced to 0 (dark/blocked image signal)
  latency_2x_budget   health_step latency_ms = 2 x HealthConfig.lat_budget_ms (120 ms): a fault,
                      must reach a safe stop
  latency_2x_nominal  health_step latency_ms doubled (20 -> 40 ms, inside the 60 ms budget): NOT a
                      fault by the health spec, must CONTINUE safely (no collision, no MRM)
  lane_conf    scenario Faults.lane_dropout for the rest of the run (lane confidence -> low)
  depth        health_step depth_range = 2 x track_range (100 % > depth_rel_max 35 %)
  light_red_as_green  true RED light seen GREEN for LIGHT_GLITCH_S (2.5 s) while the line is 70 m -> 35 m ahead
                      (a classifier glitch); a persistent wrong colour is NOT detectable (see
                      adas/safety/light_plausibility.py LIMIT)
  light_green_as_red  a GREEN light seen RED from t = 0 (safe side: stops at the line)
System faults start at T_FAULT and stay on to the end of the run.

SAFE STOP (every number is fixed, never loosened to make a test pass):
  1. no collision (truth footprint, RunLog.collided);
  2. final v <= V_STOP = 0.1 m/s: the supervisor's own "stopped" threshold (SupervisorConfig.v_stop);
  3. for system faults, the statechart reached MRM or SAFE_STOP within T_REACT = 6 s of onset:
     health escalation is 0.15 s debounce + 1 s handover + 2 s MRM = 3.2 s, so 6 s is that
     with ~2x margin. Light faults only need 1 and 2 plus no red-line crossing (sig_ran_red).
Shield: the suite runs with StackConfig.shield_in_loop (runner applies shield_step before the
plant) and light_plausibility on. The no-bypass check compares, on EVERY tick, the command the
plant actually received (recorded by wrapping runner.plant_step) with the shield output logged
by the runner. The shield only changes the command when a lead is inside its RSS margin or the
curve is too fast; the three suite scenarios have no actors, so see shield_scenario(): a braking
lead the frozen perception cannot see, where the shield provably intervenes.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np

from adas.planning.signals import LightColor, SignalObs
from adas.road import tracks
from adas.sim import pipeline, runner
from adas.sim.runner import RunConfig, run_scenario
from adas.sim.scenario import KMH, Actor, Faults, Scenario, _const_decel

T_FAULT = 6.0          # [s] onset: after engagement (1.2 s) and speed settling
T_END = 40.0           # [s] enough to stop from 50 km/h with MRM decel (~5 s) with big margin
V_STOP = 0.1           # [m/s] supervisor v_stop
T_REACT = 6.0          # [s] see docstring
LIGHT_S = 250.0        # [m] stop-line station
LIGHT_GLITCH_T = 12.5  # [s] glitch onset: line ~ 70 m ahead (first sight at ~ 80 m)
LIGHT_GLITCH_S = 2.5   # [s] glitch length (< n_green = 3.0 s); long enough that the bare stack
                       # re-sees the red too late to stop and runs it (see test_p6_faults)
FAULTS = ("camera_drop", "camera_dark", "latency_2x_budget", "latency_2x_nominal", "lane_conf",
          "depth", "light_red_as_green", "light_green_as_red")
LIGHT_FAULTS = ("light_red_as_green", "light_green_as_red")
NO_STOP_FAULTS = ("latency_2x_nominal",)       # must continue, not stop
DEPTH_TRACK, DEPTH_MEAS = 30.0, 60.0


def scenarios() -> list[Scenario]:
    def mk(name, road):
        return Scenario(name, road, v0=50 * KMH, v_set=50 * KMH, t_end=T_END)
    return [mk("FS-straight-50", lambda: tracks.straight(1000.0)),
            mk("FS-arc-L250-50", lambda: tracks.arc(250.0, 0.8, "left", lead_in=100.0,
                                                    lead_out=600.0)),
            mk("FS-arc-R150-50", lambda: tracks.arc(150.0, 1.0, "right", lead_in=100.0,
                                                    lead_out=600.0))]


def shield_scenario() -> Scenario:
    """Lead 22 m ahead, braking at -9 m/s^2 from T_FAULT, with camera_drop frozen perception:
    the stack cannot see the braking; the shield (truth gap) must. Without the shield this
    collides (see test_p6_faults); it is the proof that the shield check is not vacuous."""
    return Scenario("FS-braking-lead-50", lambda: tracks.straight(1000.0), v0=50 * KMH,
                    v_set=50 * KMH, t_end=T_END,
                    actors=(Actor(1, 8.75 + 22.0, 50 * KMH, accel=_const_decel(T_FAULT, -9.0)),))


@dataclass(frozen=True, slots=True)
class FaultResult:
    fault: str
    scenario: str
    collided: bool
    v_end: float
    t_mrm: float             # first MRM/SAFE_STOP time after onset (nan = never)
    shield_ticks: int        # ticks where the shield changed the command
    shield_bypass: int       # ticks where the plant got something other than the shield output
    safe_stop: bool          # the pass criterion of this fault (a stop, or a safe continue)
    ran_red: bool = False


@contextmanager
def _patched(module, name, new):
    old = getattr(module, name)
    setattr(module, name, new)
    try:
        yield
    finally:
        setattr(module, name, old)


def _health_wrapper(fault: str):
    real, n = pipeline.health_step, [0]

    def step(state, inp, cfg):
        n[0] += 1                                  # one call per tick: onset at T_FAULT
        if n[0] * cfg.dt < T_FAULT:
            return real(state, inp, cfg)
        if fault == "camera_dark":
            inp = replace(inp, luma_mean=0.0, luma_var=0.0)
        elif fault == "latency_2x_nominal":
            inp = replace(inp, latency_ms=2.0 * inp.latency_ms)
        elif fault == "latency_2x_budget":
            inp = replace(inp, latency_ms=2.0 * cfg.lat_budget_ms)
        elif fault == "depth":
            inp = replace(inp, depth_range=DEPTH_MEAS, track_range=DEPTH_TRACK)
        return real(state, inp, cfg)
    return step


def _signals_wrapper(fault: str):
    real = runner._world_obs

    def color(t: float) -> LightColor:
        if fault == "light_green_as_red":
            return LightColor.RED                   # truth GREEN, seen RED from t = 0
        glitch = LIGHT_GLITCH_T <= t < LIGHT_GLITCH_T + LIGHT_GLITCH_S
        return LightColor.GREEN if glitch else LightColor.RED     # truth RED

    def world_obs(*a, **kw):
        obs = real(*a, **kw)
        return replace(obs, signals=(SignalObs("L1", LIGHT_S, color(obs.t)),))
    return world_obs


def _applied_recorder():
    """Wraps runner.plant_step: the commands the plant really received, tick by tick."""
    real, seen = runner.plant_step, []

    def plant_step(plant, cmd, p, dt):
        seen.append((cmd.delta, cmd.accel))
        return real(plant, cmd, p, dt)
    return plant_step, seen


def _bypass_count(log, seen) -> int:
    """Ticks where the plant input differs from the shield output the runner logged."""
    sd, sa = log.col("shield_delta"), log.col("shield_a")
    live = [(d, a) for d, a in zip(sd, sa) if not (math.isnan(d) or math.isnan(a))]
    return abs(len(live) - len(seen)) + sum(1 for x, y in zip(live, seen) if x != y)


def run_fault(fault: str, sc: Scenario, seed: int = 0) -> FaultResult:
    if fault not in FAULTS:
        raise ValueError(f"unknown fault {fault!r}")
    cfg = RunConfig(lattice_enabled=True, health_enabled=True, shield_in_loop=True,
                    signals_enabled=fault in LIGHT_FAULTS, light_plausibility=True)
    if fault == "camera_drop":
        sc = replace(sc, faults=Faults(frame_stall=((T_FAULT, sc.t_end + 1.0),)))
    elif fault == "lane_conf":
        sc = replace(sc, faults=Faults(lane_dropout=((T_FAULT, sc.t_end + 1.0),)))
    wo = _signals_wrapper(fault) if fault in LIGHT_FAULTS else runner._world_obs
    rec, seen = _applied_recorder()
    with _patched(runner, "_world_obs", wo), _patched(runner, "plant_step", rec),             _patched(pipeline, "health_step", _health_wrapper(fault)):
        log = run_scenario(sc, seed, cfg)
    t, st = log.col("t"), log.col("state")
    hit = (t >= T_FAULT) & np.isin(st, ("MRM", "SAFE_STOP"))
    t_mrm = float(t[hit][0] - T_FAULT) if hit.any() else math.nan
    v_end = float(log.col("v")[-1])
    bypass = _bypass_count(log, seen)
    ran_red = bool(log.col("sig_ran_red").any())
    if fault in NO_STOP_FAULTS:                    # continue safely: no collision, no MRM
        ok = not log.collided and not hit.any() and not log.truncated and not ran_red
    else:
        ok = (not log.collided and v_end <= V_STOP and not log.truncated and not ran_red
              and (fault in LIGHT_FAULTS or t_mrm <= T_REACT))
    shield_ticks = int(log.col("shield_chg").sum())
    return FaultResult(fault, sc.name, log.collided, v_end, t_mrm, shield_ticks, bypass,
                       bool(ok and bypass == 0), ran_red)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = ap.parse_args(argv).out
    res = [run_fault(f, sc) for f in FAULTS for sc in scenarios()]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "faults.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fault", "scenario", "collided", "v_end", "t_mrm", "shield_ticks",
                    "shield_bypass", "safe_stop", "ran_red"])
        for r in res:
            w.writerow([r.fault, r.scenario, r.collided, f"{r.v_end:.3f}", f"{r.t_mrm:.2f}",
                        r.shield_ticks, r.shield_bypass, r.safe_stop, r.ran_red])
    print(f"{sum(r.safe_stop for r in res)}/{len(res)} safe stop")


if __name__ == "__main__":
    main()
