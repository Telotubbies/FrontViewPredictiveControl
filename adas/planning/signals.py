"""Stop at red and yellow lights (kinematic demand into the arbiter as "SIGNAL").

Inputs are simulator truth (CARLA traffic-light state), not a camera detection. All thresholds
are PROPOSED. A light whose state is Off/Unknown is treated as no demand (a limit: the car
drives through it). Right turn on red, stop/yield signs and junction priority are not modelled.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

HOLD_ACCEL = -1.0          # [m/s^2] PROPOSED standstill hold
V_CREEP = 0.5              # [m/s] PROPOSED: a car moving faster than this at a red starts stopping
V_STANDSTILL = 0.1         # [m/s]
T_LAG = 0.8               # [s] PROPOSED: actuator ramp lag counted as lost braking distance
MAX_STOP_DECEL = 5.0       # [m/s^2] PROPOSED: cap of the stopping demand
SAME_LIGHT_M = 1.0         # [m] a passed light is matched to its id within this station gap


class LightColor(str, Enum):
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class SignalObs:
    light_id: str
    s_stop: float              # [m] stop-line station on the route
    color: LightColor


@dataclass(frozen=True, slots=True)
class SignalConfig:
    margin: float = 2.0        # [m] PROPOSED: stop this far before the line
    a_start: float = 1.5       # [m/s^2] PROPOSED: start braking at this required deceleration
    a_commit: float = 3.0      # [m/s^2] PROPOSED: harder than this on first sight = go
    d_look: float = 80.0       # [m] PROPOSED


@dataclass(frozen=True, slots=True)
class SignalMemory:
    go_id: str = ""            # light committed to pass (one yellow/red phase)
    stopping: bool = False
    last: SignalObs | None = None    # target of the previous tick


@dataclass(frozen=True, slots=True)
class SignalOutput:
    accel: float | None        # [m/s^2] kinematic demand, None = no demand
    gap: float                 # [m] stop line minus front bumper, NaN without a target
    color: LightColor
    light_id: str
    ran_red: bool              # the tick in which the front passes a RED line
    stopping: bool


def _passed(obs: tuple[SignalObs, ...], s_front: float, last: SignalObs | None) -> LightColor | None:
    """Colour of the previous target when the front crossed its line this tick, else None."""
    if last is None or s_front <= last.s_stop:
        return None
    same = [o for o in obs if o.light_id == last.light_id
            and abs(o.s_stop - last.s_stop) < SAME_LIGHT_M]
    return same[0].color if same else last.color


def _need(v: float, eff: float) -> float:
    """Deceleration to stop within `eff` metres of effective distance (inf when none is left)."""
    return math.inf if eff <= 0.0 else v * v / (2.0 * eff)


def _brake(target: SignalObs, s_front: float, v: float, mem: SignalMemory,
           cfg: SignalConfig) -> tuple[float | None, SignalMemory]:
    d_line = max(target.s_stop - s_front, 0.0)
    eff_line = d_line - v * T_LAG                       # the distance lost to the actuator ramp
    req_line = _need(v, eff_line) if v >= V_STANDSTILL else 0.0
    req_margin = _need(v, eff_line - cfg.margin) if v >= V_STANDSTILL else 0.0
    req = req_margin if req_margin <= cfg.a_commit else req_line   # aim at the margin if feasible
    if mem.go_id == target.light_id:
        return None, mem
    if not mem.stopping and req_line > cfg.a_commit:        # cannot stop at the LINE: go
        return None, SignalMemory(target.light_id, False, target)
    if v < V_STANDSTILL:
        hold = mem.stopping or d_line <= cfg.margin
        return (HOLD_ACCEL if hold else None), SignalMemory(mem.go_id, hold, target)
    if not (mem.stopping or req >= cfg.a_start or v >= V_CREEP):
        return None, mem
    return -min(req, MAX_STOP_DECEL), SignalMemory(mem.go_id, True, target)


def signal_step(obs: tuple[SignalObs, ...], s_front: float, v: float, mem: SignalMemory,
                cfg: SignalConfig) -> tuple[SignalOutput, SignalMemory]:
    """Demand for the nearest light ahead within d_look; pure."""
    crossed = _passed(obs, s_front, mem.last)
    if crossed is not None:                                  # the previous target is behind now
        mem = SignalMemory("" if mem.go_id == mem.last.light_id else mem.go_id)
    ahead = [o for o in obs if o.s_stop >= s_front and o.s_stop - s_front <= cfg.d_look]
    target = min(ahead, key=lambda o: o.s_stop) if ahead else None
    ran = crossed is LightColor.RED
    if target is None:
        return (SignalOutput(None, math.nan, LightColor.UNKNOWN, "", ran, False),
                SignalMemory(mem.go_id, False, None))
    gap = target.s_stop - s_front
    if target.color is LightColor.GREEN:
        new = SignalMemory("", False, target)
        accel = None
    elif target.color is LightColor.UNKNOWN:
        new, accel = SignalMemory(mem.go_id, False, target), None
    else:
        accel, new = _brake(target, s_front, v, mem, cfg)
        new = SignalMemory(new.go_id, new.stopping, target)
    return SignalOutput(accel, gap, target.color, target.light_id, ran, new.stopping), new
