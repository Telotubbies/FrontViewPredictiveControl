"""Lane Departure Warning (TLC-based + a marking-distance backstop) and Lane Keeping Assist.

TLC (ALGORITHM table, ADS-02), constant-drift assumption on a straight lane:
    lateral rate of the vehicle body     e_y_dot = v sin(e_psi)              (e_y > 0 right)
    distance edge -> line on side s      d_s = w/2 - w_veh/2 - s e_y,        s = sign(e_y_dot)
    TLC = d_s / |e_y_dot|  if moving toward that line, else +inf;  TLC = 0 if d_s <= 0.
The constant-drift TLC ignores lane curvature and steering; it is exact only for a straight lane
with constant heading error (verified against the plant in tests/test_m6_features.py) and otherwise
an approximation [SIM-SURROGATE].

Distance criterion (design target from EU 2021/646 ELKS/LDWS, as read - NOT certified):
the warning must be on no later than the moment the OUTER FRONT-WHEEL EDGE is 0.3 m beyond the
INNER EDGE of the lane marking. The track width is not modelled, so the body half-width stands
in for the front-wheel outer edge (conservative for a passenger car). Geometry about the lane
centre, y right, on the side the vehicle is leaving:
    lane half-width      w/2      = lane.width / 2
    vehicle half-width   w_veh/2  = cfg.vehicle_width / 2
    margin = w/2 + d_mark - (w_veh/2 + |e_y|)          [m]
    margin <= 0  -> the edge is at least d_mark beyond the marking.
The TLC criterion stays the early criterion (it fires about 1 s before the marking); the distance
criterion is the backstop and also catches a vehicle already past the marking with e_psi ~ 0.
Active speed range 65-130 km/h (18.06-36.1 m/s).

LDW sub-states (release edges explicit, none absorbing - review M12):
    OFF   --permitted & v_min<=v<=v_max & lane valid-->            ARMED
    ARMED --TLC<t_warn or edge past marking+d_mark, side not indicated--> WARN(side)
    WARN  --(TLC>t_release for side, edge inside) & on >= t_min_on--> ARMED
    WARN  --indicator on that side | not available-->              ARMED / OFF   (immediate)
    any   --not available-->                                      OFF
Hysteresis (t_release > t_warn) plus a minimum on-time prevents chatter. Values are design
choices, NOT claimed compliant with any regulation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from adas.core.mathutil import clamp
from adas.core.types import LaneEstimate


class LdwState(str, Enum):
    OFF = "OFF"
    ARMED = "ARMED"
    WARN = "WARN"


class Side(str, Enum):
    NONE = "NONE"
    LEFT = "LEFT"      # e_y decreasing (y right convention)
    RIGHT = "RIGHT"


@dataclass(frozen=True, slots=True)
class LdwConfig:
    v_min: float = 18.06          # [m/s] 65 km/h activation (EU 2021/646 ELKS, as read)
    v_max: float = 36.1           # [m/s] 130 km/h upper activation limit
    c_min: float = 0.6            # lane confidence needed
    t_warn: float = 1.0           # [s]
    t_release: float = 1.5        # [s] hysteresis
    t_min_on: float = 0.5         # [s] minimum warning duration
    vehicle_width: float = 1.85   # [m]
    d_mark: float = 0.3           # [m] allowed overhang past the marking inner edge


@dataclass(frozen=True, slots=True)
class LdwMemory:
    state: LdwState = LdwState.OFF
    side: Side = Side.NONE
    t_on: float = 0.0


@dataclass(frozen=True, slots=True)
class LdwOutput:
    state: LdwState
    side: Side
    tlc: float


def time_to_line_crossing(e_y: float, e_psi: float, v: float, lane_width: float,
                          vehicle_width: float) -> tuple[float, Side]:
    """Return (TLC, side the vehicle is drifting toward). Side.NONE and inf when not drifting."""
    rate = v * math.sin(e_psi)
    if not all(math.isfinite(x) for x in (e_y, e_psi, v, lane_width)):
        raise ValueError("time_to_line_crossing: non-finite input")
    if abs(rate) < 1e-9:
        return math.inf, Side.NONE
    sgn = 1.0 if rate > 0.0 else -1.0
    side = Side.RIGHT if sgn > 0 else Side.LEFT
    dist = 0.5 * lane_width - 0.5 * vehicle_width - sgn * e_y
    return (0.0 if dist <= 0.0 else dist / abs(rate)), side


def wheel_edge_margin(e_y: float, lane_width: float, vehicle_width: float,
                      d_mark: float) -> tuple[float, Side]:
    """Return (margin, side) from the outer wheel edge to the d_mark-beyond-marking line.

    margin = lane_width/2 + d_mark - (vehicle_width/2 + |e_y|); <= 0 means the edge is d_mark
    beyond the marking. side is the marking approached (RIGHT for e_y >= 0). See module docstring.
    """
    if not all(math.isfinite(x) for x in (e_y, lane_width, vehicle_width, d_mark)):
        raise ValueError("wheel_edge_margin: non-finite input")
    side = Side.RIGHT if e_y >= 0.0 else Side.LEFT
    margin = 0.5 * lane_width + d_mark - (0.5 * vehicle_width + abs(e_y))
    return margin, side


def ldw_step(permitted: bool, lane: LaneEstimate | None, v: float, indicator: Side, dt: float,
             mem: LdwMemory, cfg: LdwConfig) -> tuple[LdwOutput, LdwMemory]:
    available = (permitted and lane is not None and lane.valid and lane.confidence >= cfg.c_min
                 and cfg.v_min <= v <= cfg.v_max)
    if not available:
        return LdwOutput(LdwState.OFF, Side.NONE, math.inf), LdwMemory()
    tlc, side = time_to_line_crossing(lane.e_y, lane.e_psi, v, lane.width, cfg.vehicle_width)
    margin, mark_side = wheel_edge_margin(lane.e_y, lane.width, cfg.vehicle_width, cfg.d_mark)
    over = margin <= 0.0
    if mem.state is LdwState.WARN:
        t_on = mem.t_on + dt
        same_side_tlc = tlc if side is mem.side else math.inf
        out_of_marking = over and mark_side is mem.side
        if indicator is mem.side:
            return LdwOutput(LdwState.ARMED, Side.NONE, tlc), LdwMemory(LdwState.ARMED)
        if same_side_tlc > cfg.t_release and not out_of_marking and t_on >= cfg.t_min_on:
            return LdwOutput(LdwState.ARMED, Side.NONE, tlc), LdwMemory(LdwState.ARMED)
        return LdwOutput(LdwState.WARN, mem.side, tlc), LdwMemory(LdwState.WARN, mem.side, t_on)
    warn_side = side if tlc < cfg.t_warn and side is not Side.NONE else (
        mark_side if over else Side.NONE)
    if warn_side is not Side.NONE and indicator is not warn_side:
        return LdwOutput(LdwState.WARN, warn_side, tlc), LdwMemory(LdwState.WARN, warn_side, 0.0)
    return LdwOutput(LdwState.ARMED, Side.NONE, tlc), LdwMemory(LdwState.ARMED)


# ---------------- LKA ----------------
# Design note (measured on the plant, tests/test_m6_features.py): tying LKA to the LDW warning
# made it release as soon as the heading turned back (TLC -> inf) while the vehicle still had a
# large heading error; with a saturated, rate-limited overlay this produced a growing limit cycle
# across BOTH lines (2.19 m excursion vs 1.75 m line). LKA therefore has its own latch:
#   IDLE   --LDW WARN-->                                            ACTIVE
#   ACTIVE --settled (|e_y|<e_y_rel & |e_psi|<e_psi_rel for t_settle)--> IDLE
#   ACTIVE --driver intent (indicator / override) | LDW OFF-->        IDLE  (immediate)
# The overlay ramps in/out at rate_max, so onset and release are bumpless in both cases.
@dataclass(frozen=True, slots=True)
class LkaConfig:
    delta_auth: float = 0.05      # [rad] max corrective road-wheel angle relative to the driver
    rate_max: float = 0.25        # [rad/s] overlay rate limit (< actuator 0.6 rad/s)
    e_y_release: float = 0.3      # [m]
    e_psi_release: float = 0.01   # [rad]
    t_settle: float = 0.5         # [s]


@dataclass(frozen=True, slots=True)
class LkaMemory:
    active: bool = False
    overlay: float = 0.0
    t_settled: float = 0.0


def lka_step(ldw: LdwOutput, lane: LaneEstimate | None, driver_intent: bool,
             delta_driver: float, delta_lane_keep: float, dt: float, mem: LkaMemory,
             cfg: LkaConfig) -> tuple[float, LkaMemory]:
    """Returns the road-wheel angle command = driver + bounded, rate-limited overlay that pulls
    toward the lane-keeping command (the driver can always overpower it)."""
    active, t_settled = mem.active, mem.t_settled
    if driver_intent or ldw.state is LdwState.OFF or lane is None:
        active, t_settled = False, 0.0
    elif ldw.state is LdwState.WARN:
        active, t_settled = True, 0.0
    elif active:
        settled = abs(lane.e_y) < cfg.e_y_release and abs(lane.e_psi) < cfg.e_psi_release
        t_settled = t_settled + dt if settled else 0.0
        if t_settled >= cfg.t_settle:
            active, t_settled = False, 0.0
    want = clamp(delta_lane_keep - delta_driver, -cfg.delta_auth, cfg.delta_auth) if active else 0.0
    step = cfg.rate_max * dt
    overlay = mem.overlay + clamp(want - mem.overlay, -step, step)
    return delta_driver + overlay, LkaMemory(active, overlay, t_settled)
