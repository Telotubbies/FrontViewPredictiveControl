"""Runtime monitors M1-M8 (STATE_CONTROL_DESIGN §4) -> Health. Pure functions of logged inputs,
so they can be replayed offline. Counters live in an immutable MonitorMemory.

Added per the M4 opencode review: lane PLAUSIBILITY (|kappa|, |e_y|, |e_psi| bounds) - the MPC
returns ok=True for an absurd curvature, so the check belongs here, before the controller.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from adas.core.types import ActuatorCmd, Health, LaneEstimate, VehicleParams


@dataclass(frozen=True, slots=True)
class MonitorConfig:
    n_desync: int = 2              # M1 ticks of frame mismatch before F_rec ...
    n_desync_fatal: int = 20       # ... and before F_fatal (persistent)
    t_lane: float = 0.15           # M2 [s]
    c_lo: float = 0.4              # M3
    kappa_max: float = 0.1         # M3 plausibility [1/m] (R >= 10 m) - design choice
    e_y_max_frac: float = 1.0      # M3 |e_y| <= frac * lane width
    e_psi_max: float = 0.6         # M3 [rad]
    n_overrun: int = 3             # M5 consecutive overruns
    t_stall: float = 0.15          # frame stall [s] (sim-side watchdog)


@dataclass(frozen=True, slots=True)
class MonitorMemory:
    desync: int = 0
    overrun: int = 0
    solver_fail: int = 0
    t_last_frame: float | None = None


@dataclass(frozen=True, slots=True)
class MonitorInputs:
    t: float
    frame_image: int
    frame_snapshot: int
    lane: LaneEstimate | None
    solver_ok: bool
    compute_time: float
    dt: float
    last_cmd: ActuatorCmd | None
    collision: bool = False
    exception: str | None = None   # M6: module name + message if any stage raised
    exception_fatal: bool = False


def lane_plausible(lane: LaneEstimate, cfg: MonitorConfig) -> bool:
    vals = (lane.e_y, lane.e_psi, lane.kappa, lane.width, lane.confidence)
    if not all(math.isfinite(x) for x in vals):
        return False
    return (abs(lane.kappa) <= cfg.kappa_max and lane.width > 0.0
            and abs(lane.e_y) <= cfg.e_y_max_frac * lane.width and abs(lane.e_psi) <= cfg.e_psi_max)


def command_status(cmd: ActuatorCmd | None, p: VehicleParams) -> tuple[bool, bool]:
    """M7: (fatal, recoverable). Non-finite -> fatal; outside physical limits -> recoverable."""
    if cmd is None:
        return False, False
    if not (math.isfinite(cmd.delta) and math.isfinite(cmd.accel)):
        return True, False
    out = abs(cmd.delta) > p.delta_max + 1e-9 or cmd.accel < -p.mu * 9.81 - 1e-9 \
        or cmd.accel > p.a_max + 1e-9
    return False, out


def monitor_step(inp: MonitorInputs, mem: MonitorMemory, p: VehicleParams,
                 cfg: MonitorConfig) -> tuple[Health, MonitorMemory]:
    reasons: list[str] = []
    fatal = rec = False
    # M1 frame sync
    desync = mem.desync + 1 if inp.frame_image != inp.frame_snapshot else 0
    if desync > cfg.n_desync_fatal:
        fatal = True
        reasons.append("M1 persistent desync")
    elif desync > cfg.n_desync:
        rec = True
        reasons.append("M1 desync")
    # M2 + M3 lane age / validity / plausibility
    lane = inp.lane
    if lane is None or not lane.valid:
        lane_age, conf = math.inf, 0.0
        reasons.append("M3 no lane")
    else:
        lane_age = (inp.t - lane.t_meas
                    if (math.isfinite(inp.t) and math.isfinite(lane.t_meas)) else math.inf)
        conf = lane.confidence if math.isfinite(lane.confidence) else 0.0
        if not lane_plausible(lane, cfg):
            rec, conf = True, 0.0
            reasons.append("M3 implausible lane")
    if lane_age > cfg.t_lane:
        rec = True
        reasons.append("M2 lane age")
    # M4 solver
    solver_fail = 0 if inp.solver_ok else mem.solver_fail + 1
    if solver_fail:
        reasons.append(f"M4 solver fail x{solver_fail}")
    # M5 overrun
    overrun = mem.overrun + 1 if (
        not math.isfinite(inp.compute_time) or not math.isfinite(inp.dt)
        or inp.compute_time > inp.dt
    ) else 0
    if overrun >= cfg.n_overrun:
        rec = True
        reasons.append("M5 overrun")
    # M6 exception
    if inp.exception is not None:
        fatal = fatal or inp.exception_fatal
        rec = rec or not inp.exception_fatal
        reasons.append(f"M6 {inp.exception}")
    # M7 command plausibility
    c_fatal, c_rec = command_status(inp.last_cmd, p)
    if c_fatal or c_rec:
        fatal, rec = fatal or c_fatal, rec or c_rec
        reasons.append("M7 command")
    # stall watchdog: frame_snapshot < 0 means no new simulator frame arrived this tick
    if not math.isfinite(inp.t):
        t_last = mem.t_last_frame
        stall = True
    else:
        if inp.frame_snapshot >= 0 or mem.t_last_frame is None:
            t_last = inp.t
        else:
            t_last = mem.t_last_frame
        stall = not math.isfinite(t_last) or inp.t - t_last > cfg.t_stall
    if stall:
        reasons.append("frame stall")
    if inp.collision:
        reasons.append("M8 collision")
    health = Health(fatal=fatal, recoverable=rec, frame_stall=stall, collision=inp.collision,
                    lane_age=lane_age, lane_confidence=conf, solver_fail_count=solver_fail,
                    reasons=tuple(reasons))
    return health, MonitorMemory(desync, overrun, solver_fail, t_last)
