"""[SIM-SURROGATE] Tactical behaviour planner: KEEP / PREPARE_LC / LANE_CHANGE / ABORT_LC / EVADE.

Pure statechart step(inputs, memory, cfg) -> (output, memory). It decides WHICH lane the ego
should occupy and when; it does not produce steering. lane_change.py turns the decision into a
quintic lateral reference. Every threshold is a PROPOSED surrogate value, not a validated
calibration. Regulatory references below are design targets: the logic is "aligned with" the
cited text and is NEVER a claim of compliance or certification.

Coordinate convention (CARLA-style left-handed frame): x forward, y RIGHT, psi clockwise. A lane
index k is the lateral offset k * cfg.lc.lane_width from the reference path centreline, so +1 is
the lane on the RIGHT. e_y > 0, kappa > 0 (right-hand curve) and a manoeuvre direction of +1 all
mean "to the right". rules.py holds the jurisdiction rules.

Road model (PROPOSED, configurable):
  * lanes are parallel offsets of the reference path, lane width cfg.lc.lane_width (3.5 m);
  * the ego's start lane is 0; the ego lane index lives in memory and advances when a lane
    change completes, so "the ego lane" stays index mem.lane;
  * straight-road model: an object occupies [s_rear, s_rear + length] and the ego occupies
    [s_front - ego_length, s_front]; lane(object) = round(l / W).

Gap acceptance (all of it a PROPOSED surrogate). For the nearest front and nearest rear object in
the target lane:

  1. RSS-style safe distance, one assumed braking capability b for both vehicles:
         d_safe = v_r rho + 0.5 a_max rho^2 + (v_r + rho a_max)^2 / (2 b) - v_f^2 / (2 b)
     (RSS: Shalev-Shwartz et al., 2017, arXiv:1708.06374). NOT a claim of RSS compliance.
  2. UN R79 Category C critical rear distance (rear object only), aligned with (not certified):
         S_critical = dv t_B + dv^2 / (2 a) + v_ego t_G,   dv = max(0, v_rear - v_ego)
     with a = 3 m/s^2, t_B = 0.4 s, t_G = 1 s; the linear and quadratic closing terms only apply
     while the rear object is closing (dv > 0).
  3. TTC = gap / (v_rear - v_front) >= ttc_min, with TTC = +inf when nothing is closing.
  4. Rear detection range: a system-initiated lane change requires
     cfg.rear_sensing_range >= R79_MIN_REAR_RANGE (55 m, UN R79 Cat C). Driver-initiated
     requests are not gated by it (the driver has the rear view / mirrors).

A gap is accepted iff no object is alongside AND the front check passes AND the rear check passes
(d_safe, S_critical and TTC all at once).

Indicator timing (PROPOSED implementation of the regulation targets):
  * UN R171 00 series: the indicator is on for at least 3 s before the lateral motion
    (cfg.t_prepare = 3.0 s);
  * UN R79 Category C: lateral movement starts at least 1 s after the indicator (implied by the
    3 s above) and the manoeuvre completes in less than 5 s (cfg.lc.t_max); a change whose
    quintic needs longer is refused;
  * Thai Land Traffic Act B.E. 2522 s.36: signal at least 30 m before changing direction
    (cfg.d_signal_min = 30 m, measured as the station travelled while signalling);
  * the manoeuvre must start within cfg.t_abort = 7 s of the indicator (UN R171), else the
    request is cancelled back to KEEP;
  * BehaviorOutput.indicator_cmd is lit in PREPARE_LC / LANE_CHANGE / EVADE and switches off on
    the tick the manoeuvre completes (0 s <= 0.5 s allowance). In ABORT_LC it points back to the
    origin lane (PROPOSED).

Jurisdiction (rules.py): a system-initiated lane change is allowed only toward
cfg.rules.overtake_side (Thailand keeps left and overtakes on the RIGHT, Land Traffic Act
s.44-49); returning toward the origin lane is allowed; a driver request may use either side; a
line flagged solid on the crossed side (inputs lane_line_solid_left/right) blocks a new lane
change. Lane-change lateral acceleration is limited to v^2 |kappa| + cfg.lc.a_y_lc (1.0 m/s^2),
aligned with UN R79 Category C (not certified); EVADE keeps its own higher cfg.lc.a_y_evade.

States and entry conditions (thresholds PROPOSED):
  KEEP         lane keeping; may start PREPARE_LC or EVADE.
  PREPARE_LC   overtake when the lead is slower than v_set by > dv_ot for >= t_ot, or driver
               indicator; target-lane gap safe and the quintic fits in t_max. Commits once the
               time and distance signalling minima are met; cancels after t_abort.
  LANE_CHANGE  in progress; completes after the committed quintic duration.
  ABORT_LC     target gap became unsafe (or permission lost) mid-manoeuvre: return to origin.
  EVADE        AEB alone cannot stop (required decel > a_max_brake) AND an adjacent lane gap is
               safe; otherwise stay in KEEP and leave the braking to AEB. A committed evade
               aborts to the origin lane only when the target lane became unsafe AND the origin
               lane is safe again; otherwise returning would meet the obstacle it evaded.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from adas.features.aeb import required_deceleration
from adas.features.ldw import Side
from adas.planning.lane_change import (LaneChangeConfig, manoeuvre_duration,
                                       plan_lane_change_checked, planned_lc_ay)
from adas.planning.rules import RulesConfig

_EPS = 1e-9
R79_MIN_REAR_RANGE = 55.0   # [m] UN R79 Cat C minimum rear detection range (alignment only)


class BehaviorState(str, Enum):
    KEEP = "KEEP"
    PREPARE_LC = "PREPARE_LC"
    LANE_CHANGE = "LANE_CHANGE"
    ABORT_LC = "ABORT_LC"
    EVADE = "EVADE"


@dataclass(frozen=True, slots=True)
class BehaviorConfig:
    """PROPOSED surrogate thresholds. lane_width / a_y_* live in the nested LaneChangeConfig."""
    lc: LaneChangeConfig = LaneChangeConfig()
    dv_ot: float = 2.0           # [m/s] lead must be this much slower than v_set
    t_ot: float = 1.5            # [s] ... for this long before an overtake is requested
    v_min_ot: float = 5.0        # [m/s] no automated overtaking below this speed
    v_min_evade: float = 5.0     # [m/s] no evasive lane change below this speed (TASK Q fix:
                                 # at a standstill the time-parameterised quintic implies an
                                 # unbounded curvature; a stopped ego has nothing to evade)
    x_ot_max: float = 120.0      # [m] only a lead within this gap is worth overtaking
    t_prepare: float = 3.0       # [s] signalling before the lateral motion (UN R171 >= 3 s)
    a_max_brake: float = 8.0     # [m/s^2] required decel above this means AEB alone cannot stop
    aeb_t_sys: float = 0.3       # [s] AEB latency used for the required-decel check
    aeb_d_margin: float = 1.0    # [m] AEB standstill margin used for the required-decel check
    rho: float = 0.3             # [s] RSS response time
    a_max_rss: float = 1.0       # [m/s^2] RSS assumed acceleration during the response time
    b_rss: float = 3.0           # [m/s^2] assumed braking capability of both vehicles
    ttc_min: float = 2.0         # [s] minimum accepted TTC to a front / closing rear object
    prefer_left: bool = True     # legacy side preference; superseded by rules.overtake_side
    evade_prefer_right: bool = True   # evasion side preference
    d_signal_min: float = 30.0   # [m] distance signalled before the motion (Thai Act s.36)
    t_abort: float = 7.0         # [s] cancel if the manoeuvre has not started (UN R171)
    rear_sensing_range: float = 60.0  # [m] rear detection range; < 55 m forbids system changes
    r79_a: float = 3.0           # [m/s^2] R79 Cat C critical-distance deceleration
    r79_t_b: float = 0.4         # [s] R79 Cat C reaction time
    r79_t_g: float = 1.0         # [s] R79 Cat C time gap at the ego speed
    rules: RulesConfig = RulesConfig()   # jurisdiction traffic rules (PROPOSED default TH)


@dataclass(frozen=True, slots=True)
class LaneObject:
    """Road-frame object: rear-bumper station and lateral offset from the path centreline."""
    track_id: int
    s_rear: float                # [m] rear bumper station on the reference path
    l: float                     # [m] lateral offset of the object centre, y right
    v: float                     # [m/s] longitudinal speed
    a: float = 0.0               # [m/s^2] longitudinal acceleration
    length: float = 4.7          # [m]
    width: float = 1.85          # [m]


@dataclass(frozen=True, slots=True)
class BehaviorInputs:
    t: float
    dt: float
    v: float                     # ego speed [m/s]
    v_set: float                 # requested cruise speed [m/s]
    s_front: float               # ego front-bumper station [m]
    ego_length: float            # [m]
    objects: tuple[LaneObject, ...] = ()
    engaged: bool = False        # caller passes: supervisor state is ENGAGED
    indicator_left: bool = False
    indicator_right: bool = False
    kappa: float = 0.0           # [1/m] path curvature at the manoeuvre (> 0 = right turn)
    lane_line_solid_left: bool = False    # solid line on the ego's left (blocks direction -1)
    lane_line_solid_right: bool = False   # solid line on the ego's right (blocks direction +1)
    bsw_left: bool = False       # blind-spot / closing-vehicle inhibit (BSW-01), per side
    bsw_right: bool = False


@dataclass(frozen=True, slots=True)
class BehaviorMemory:
    state: BehaviorState = BehaviorState.KEEP
    lane: int = 0                # lane index of the ego (0 = start lane)
    direction: int = 0           # manoeuvre direction, -1 left / +1 right / 0 none
    t_in_state: float = 0.0      # [s]
    slow_time: float = 0.0       # [s] lead has been slower than v_set by > dv_ot
    t0: float = 0.0              # [s] time the current state was entered
    s0: float = 0.0              # [m] front-bumper station when signalling started
    duration: float = 0.0        # [s] committed quintic duration (0 = not committed)


@dataclass(frozen=True, slots=True)
class GapAssessment:
    front_gap: float | None
    rear_gap: float | None
    d_front: float               # [m] required RSS distance to the front object
    d_rear: float                # [m] required RSS distance to the rear object
    ttc_front: float             # [s]
    ttc_rear: float              # [s]
    blocked: bool                # an object overlaps the ego longitudinally (alongside)
    safe: bool
    s_critical: float = 0.0      # [m] UN R79 Cat C critical rear distance (alignment only)
    rear_range_ok: bool = True   # cfg.rear_sensing_range >= R79 minimum (system changes only)


@dataclass(frozen=True, slots=True)
class BehaviorOutput:
    state: BehaviorState
    direction: int
    target_lane: int             # lane index the lateral reference should aim for
    target_offset: float         # [m] e_y offset from the path centreline (y right)
    t0: float                    # [s] state entry time (lane_change plan t0)
    reason: str
    gap: GapAssessment | None = None
    indicator_cmd: Side = Side.NONE   # lamp the planner requires: on in PREPARE_LC / progress


def lane_of(l: float, cfg: BehaviorConfig) -> int:
    return int(round(l / cfg.lc.lane_width))


def rss_safe_distance(v_rear: float, v_front: float, cfg: BehaviorConfig) -> float:
    """The RSS-style formula in the module docstring, clipped at 0. Not a compliance claim."""
    v_r, v_f = max(0.0, v_rear), max(0.0, v_front)
    v_react = v_r + cfg.rho * cfg.a_max_rss
    d = (v_r * cfg.rho + 0.5 * cfg.a_max_rss * cfg.rho ** 2
         + v_react ** 2 / (2.0 * cfg.b_rss) - v_f ** 2 / (2.0 * cfg.b_rss))
    return max(0.0, d)


def r79_s_critical(v_ego: float, v_rear: float, cfg: BehaviorConfig) -> float:
    """UN R79 Cat C critical rear distance S_critical [m] (aligned with, not certified):

        S_critical = dv t_B + dv^2 / (2 a) + v_ego t_G,   dv = max(0, v_rear - v_ego)

    with a = cfg.r79_a (3 m/s^2), t_B = cfg.r79_t_b (0.4 s) and t_G = cfg.r79_t_g (1 s). The
    closing terms are dropped when the rear object is not closing (dv = 0).
    """
    v_e = max(0.0, v_ego)
    dv = max(0.0, v_rear - v_e)
    return dv * cfg.r79_t_b + dv * dv / (2.0 * cfg.r79_a) + v_e * cfg.r79_t_g


def rear_range_ok(cfg: BehaviorConfig) -> bool:
    """True when the rear detection range meets the UN R79 Cat C 55 m minimum (alignment only)."""
    return cfg.rear_sensing_range >= R79_MIN_REAR_RANGE - _EPS


def signal_requirements_met(t_signal: float, d_signal: float, cfg: BehaviorConfig) -> bool:
    """Both signalling minima: >= t_prepare seconds (UN R171) and >= d_signal_min (Thai s.36)."""
    return t_signal >= cfg.t_prepare - _EPS and d_signal >= cfg.d_signal_min - _EPS


def solid_line_blocked(direction: int, inp: BehaviorInputs, cfg: BehaviorConfig) -> bool:
    """True when starting a lane change in `direction` would cross a line flagged solid."""
    if not cfg.rules.solid_line_blocks_lc or direction == 0:
        return False
    return inp.lane_line_solid_right if direction > 0 else inp.lane_line_solid_left


def _bsw_blocked(direction: int, inp: BehaviorInputs) -> bool:
    return inp.bsw_right if direction > 0 else inp.bsw_left if direction < 0 else False


def _ttc(gap: float, v_rear: float, v_front: float) -> float:
    closing = v_rear - v_front
    return gap / closing if closing > 1e-6 else math.inf


def _front_safe(gap: float, v_ego: float, v_front: float,
                cfg: BehaviorConfig) -> tuple[bool, float, float]:
    d = rss_safe_distance(v_ego, v_front, cfg)
    ttc = _ttc(gap, v_ego, v_front)
    return gap >= d and ttc >= cfg.ttc_min - _EPS, d, ttc


def _rear_safe(gap: float, v_rear: float, v_ego: float,
               cfg: BehaviorConfig) -> tuple[bool, float, float]:
    d = rss_safe_distance(v_rear, v_ego, cfg)
    ttc = _ttc(gap, v_rear, v_ego)
    return gap >= d and ttc >= cfg.ttc_min - _EPS, d, ttc


def _occupies_lane(o: LaneObject, lane: int, cfg: BehaviorConfig) -> bool:
    if not math.isfinite(o.l):
        return False
    w = cfg.lc.lane_width
    half_w = 0.5 * w
    obj_half = 0.5 * max(0.0, o.width) if math.isfinite(o.width) else 0.0
    return abs(o.l - lane * w) < half_w + obj_half - _EPS


def lane_gap(objects: tuple[LaneObject, ...], lane: int, s_front: float, ego_length: float,
             v: float, cfg: BehaviorConfig) -> GapAssessment:
    """Acceptance of the nearest front and nearest rear object in `lane`."""
    if not (math.isfinite(v) and math.isfinite(s_front) and math.isfinite(ego_length)):
        return GapAssessment(None, None, 0.0, 0.0, math.inf, math.inf, True, safe=False,
                             s_critical=0.0, rear_range_ok=rear_range_ok(cfg))
    s_rear = s_front - ego_length
    front_gap, rear_gap = math.inf, math.inf
    v_front = v_rear = 0.0
    blocked = False
    for o in objects:
        if not _occupies_lane(o, lane, cfg):
            continue
        if not (math.isfinite(o.s_rear) and math.isfinite(o.length)):
            blocked = True
            continue
        if o.s_rear >= s_front - _EPS:                       # ahead
            if o.s_rear - s_front < front_gap:
                front_gap, v_front = o.s_rear - s_front, o.v
        elif o.s_rear + o.length <= s_rear + _EPS:           # behind
            if s_rear - (o.s_rear + o.length) < rear_gap:
                rear_gap, v_rear = s_rear - (o.s_rear + o.length), o.v
        else:                                                # alongside / overlapping
            blocked = True
    f_ok, d_f, ttc_f = ((False, 0.0, math.inf) if not math.isfinite(v_front)
                        else _front_safe(front_gap, v, v_front, cfg)) if front_gap < math.inf \
        else (True, 0.0, math.inf)
    r_ok, d_r, ttc_r = ((False, 0.0, math.inf) if not math.isfinite(v_rear)
                        else _rear_safe(rear_gap, v_rear, v, cfg)) if rear_gap < math.inf \
        else (True, 0.0, math.inf)
    s_crit = r79_s_critical(v, v_rear, cfg) if (rear_gap < math.inf and math.isfinite(v_rear)) else 0.0
    if rear_gap < math.inf:
        r_ok = r_ok and rear_gap >= s_crit - _EPS
    return GapAssessment(
        None if front_gap == math.inf else front_gap,
        None if rear_gap == math.inf else rear_gap,
        d_f, d_r, ttc_f, ttc_r, blocked,
        safe=not blocked and f_ok and r_ok,
        s_critical=s_crit, rear_range_ok=rear_range_ok(cfg))


def _lead(objects: tuple[LaneObject, ...], lane: int, s_front: float,
          cfg: BehaviorConfig) -> LaneObject | None:
    best: tuple[float, LaneObject] | None = None
    for o in objects:
        if not _occupies_lane(o, lane, cfg):
            continue
        if not (math.isfinite(o.s_rear) and math.isfinite(o.length)) or o.s_rear + o.length <= s_front:
            continue
        gap = max(0.0, o.s_rear - s_front)
        if best is None or gap < best[0]:
            best = (gap, o)
    return best[1] if best is not None else None


def _sides(first: int) -> tuple[int, int]:
    return (first, -first)


def _evade_choice(inp: BehaviorInputs, lane: int,
                  cfg: BehaviorConfig) -> tuple[int, GapAssessment | None]:
    """Non-zero direction only when AEB cannot stop and that adjacent lane gap is safe."""
    if not math.isfinite(inp.v) or inp.v <= cfg.v_min_evade:
        return 0, None
    lead = _lead(inp.objects, lane, inp.s_front, cfg)
    if lead is None or not (math.isfinite(lead.v) and math.isfinite(lead.a)):
        return 0, None
    gap = max(0.0, lead.s_rear - inp.s_front)
    b_req = required_deceleration(gap, inp.v, max(0.0, lead.v), lead.a,
                                  cfg.aeb_t_sys, cfg.aeb_d_margin)
    if b_req <= cfg.a_max_brake:
        return 0, None
    for d in _sides(1 if cfg.evade_prefer_right else -1):
        g = lane_gap(inp.objects, lane + d, inp.s_front, inp.ego_length, inp.v, cfg)
        if g.safe:
            return d, g
    return 0, None


def _side(direction: int) -> Side:
    return Side.RIGHT if direction > 0 else Side.LEFT if direction < 0 else Side.NONE


def _indicator_for(state: BehaviorState, direction: int) -> Side:
    """Lamp the planner requires for a state: on while preparing / moving, off in KEEP."""
    if state in (BehaviorState.PREPARE_LC, BehaviorState.LANE_CHANGE, BehaviorState.EVADE):
        return _side(direction)
    if state is BehaviorState.ABORT_LC:
        return _side(-direction)          # PROPOSED: signal the return to the origin lane
    return Side.NONE


def _output(state: BehaviorState, target_lane: int, direction: int, t0: float, reason: str,
            gap: GapAssessment | None, cfg: BehaviorConfig) -> BehaviorOutput:
    return BehaviorOutput(state, direction, target_lane, target_lane * cfg.lc.lane_width,
                          t0, reason, gap, _indicator_for(state, direction))


def _keep_out(inp: BehaviorInputs, mem: BehaviorMemory, reason: str, cfg: BehaviorConfig,
              gap: GapAssessment | None = None) -> BehaviorOutput:
    return _output(BehaviorState.KEEP, mem.lane, 0, inp.t, reason, gap, cfg)


def _memory(state: BehaviorState, lane: int, direction: int = 0, t_in_state: float = 0.0,
            slow_time: float = 0.0, t0: float = 0.0, s0: float = 0.0,
            duration: float = 0.0) -> BehaviorMemory:
    return BehaviorMemory(state, lane, direction, t_in_state, slow_time, t0, s0, duration)


def _lc_duration(inp: BehaviorInputs, cfg: BehaviorConfig) -> float | None:
    """Quintic duration for one lane width at the lane-change budget, or None (refuse)."""
    plan = plan_lane_change_checked(inp.t, 0.0, cfg.lc.lane_width, inp.v, inp.kappa, cfg.lc)
    return None if plan is None else plan.duration


def _start_prepare(inp: BehaviorInputs, mem: BehaviorMemory, d: int, reason: str,
                   cfg: BehaviorConfig) -> tuple[BehaviorOutput, BehaviorMemory]:
    """Enter PREPARE_LC for direction d, or stay in KEEP with the blocking reason."""
    lane = mem.lane
    keep = _memory(BehaviorState.KEEP, lane, t_in_state=mem.t_in_state + max(0.0, inp.dt),
                   t0=inp.t)
    if solid_line_blocked(d, inp, cfg):
        return _keep_out(inp, mem, f"{reason}: solid line", cfg), keep
    if _bsw_blocked(d, inp):
        return _keep_out(inp, mem, f"{reason}: blind spot occupied", cfg), keep
    g = lane_gap(inp.objects, lane + d, inp.s_front, inp.ego_length, inp.v, cfg)
    if not g.safe:
        return _keep_out(inp, mem, f"{reason}: gap unsafe", cfg, g), keep
    duration = _lc_duration(inp, cfg)
    if duration is None:
        return _keep_out(inp, mem, f"{reason}: refused, quintic > t_max", cfg, g), keep
    return (_output(BehaviorState.PREPARE_LC, lane, d, inp.t, reason, g, cfg),
            _memory(BehaviorState.PREPARE_LC, lane, d, t0=inp.t, s0=inp.s_front,
                    duration=duration))


def _candidate_directions(lane: int, cfg: BehaviorConfig) -> tuple[int, ...]:
    """System-initiated sides: the jurisdiction overtake side, then the way back home."""
    side = cfg.rules.overtake_side
    return (side, -side) if lane != 0 and lane - side == 0 else (side,)


def _overtake_step(inp: BehaviorInputs, mem: BehaviorMemory, t_in: float,
                   cfg: BehaviorConfig) -> tuple[BehaviorOutput, BehaviorMemory]:
    """Overtake request: jurisdiction side only, never across a solid line, rear range >= 55 m."""
    dt = max(0.0, inp.dt)
    slow = 0.0
    lead = _lead(inp.objects, mem.lane, inp.s_front, cfg)
    if lead is not None and inp.v > cfg.v_min_ot and inp.v_set - lead.v > cfg.dv_ot:
        if max(0.0, lead.s_rear - inp.s_front) <= cfg.x_ot_max:
            slow = mem.slow_time + dt
    if slow >= cfg.t_ot and rear_range_ok(cfg):
        reason = "keep: gap or side blocks the target lane"
        for d in _candidate_directions(mem.lane, cfg):
            out, new_mem = _start_prepare(inp, mem, d, "overtake", cfg)
            if new_mem.state is BehaviorState.PREPARE_LC:
                return out, new_mem
            reason = out.reason
    elif not rear_range_ok(cfg):
        reason = "keep: rear sensing range below UN R79 55 m"
    else:
        reason = "keep"
    return _keep_out(inp, mem, reason, cfg), _memory(
        BehaviorState.KEEP, mem.lane, t_in_state=t_in, slow_time=slow, t0=inp.t)


def _keep_step(inp: BehaviorInputs, mem: BehaviorMemory,
               cfg: BehaviorConfig) -> tuple[BehaviorOutput, BehaviorMemory]:
    dt = max(0.0, inp.dt)
    t_in = mem.t_in_state + dt
    lane = mem.lane
    if not inp.engaged:
        return _keep_out(inp, mem, "not engaged", cfg), _memory(
            BehaviorState.KEEP, lane, t_in_state=t_in, t0=inp.t)
    d_ev, g_ev = _evade_choice(inp, lane, cfg)
    if d_ev != 0:
        return (_output(BehaviorState.EVADE, lane + d_ev, d_ev, inp.t,
                        "evade: AEB cannot stop", g_ev, cfg),
                _memory(BehaviorState.EVADE, lane, d_ev, t0=inp.t))
    req = -1 if inp.indicator_left else (1 if inp.indicator_right else 0)
    if req != 0:
        return _start_prepare(inp, mem, req, "driver request", cfg)
    return _overtake_step(inp, mem, t_in, cfg)


def _prepare_step(inp: BehaviorInputs, mem: BehaviorMemory,
                  cfg: BehaviorConfig) -> tuple[BehaviorOutput, BehaviorMemory]:
    dt = max(0.0, inp.dt)
    d, lane = mem.direction, mem.lane
    if not inp.engaged:
        return (_keep_out(inp, mem, "not engaged", cfg),
                _memory(BehaviorState.KEEP, lane, t0=inp.t))
    d_ev, g_ev = _evade_choice(inp, lane, cfg)
    if d_ev != 0:
        return (_output(BehaviorState.EVADE, lane + d_ev, d_ev, inp.t,
                        "evade: AEB cannot stop", g_ev, cfg),
                _memory(BehaviorState.EVADE, lane, d_ev, t0=inp.t))
    g = lane_gap(inp.objects, lane + d, inp.s_front, inp.ego_length, inp.v, cfg)
    if not g.safe or _bsw_blocked(d, inp) or solid_line_blocked(d, inp, cfg):
        reason = ("gap unsafe" if not g.safe else "blind spot occupied" if _bsw_blocked(d, inp)
                  else "solid line")
        return (_keep_out(inp, mem, f"prepare: {reason}", cfg, g),
                _memory(BehaviorState.KEEP, lane, t0=inp.t))
    t_in = mem.t_in_state + dt
    if signal_requirements_met(t_in, inp.s_front - mem.s0, cfg):
        duration = _lc_duration(inp, cfg)
        if duration is None:
            return (_keep_out(inp, mem, "prepare: refused, quintic > t_max", cfg, g),
                    _memory(BehaviorState.KEEP, lane, t0=inp.t))
        return (_output(BehaviorState.LANE_CHANGE, lane + d, d, inp.t, "commit", g, cfg),
                _memory(BehaviorState.LANE_CHANGE, lane, d, t0=inp.t, s0=mem.s0,
                        duration=duration))
    if t_in >= cfg.t_abort - _EPS:
        return (_keep_out(inp, mem, "prepare: timeout, no manoeuvre within t_abort", cfg, g),
                _memory(BehaviorState.KEEP, lane, t0=inp.t))
    return (_output(BehaviorState.PREPARE_LC, lane, d, mem.t0, "prepare", g, cfg),
            _memory(BehaviorState.PREPARE_LC, lane, d, t_in, t0=mem.t0, s0=mem.s0,
                    duration=mem.duration))


def _change_step(inp: BehaviorInputs, mem: BehaviorMemory,
                 cfg: BehaviorConfig) -> tuple[BehaviorOutput, BehaviorMemory]:
    dt = max(0.0, inp.dt)
    d, lane = mem.direction, mem.lane
    g = lane_gap(inp.objects, lane + d, inp.s_front, inp.ego_length, inp.v, cfg)
    if not inp.engaged or not g.safe:
        reason = "abort: permission lost" if not inp.engaged else "abort: gap unsafe"
        return (_output(BehaviorState.ABORT_LC, lane, d, inp.t, reason, g, cfg),
                _memory(BehaviorState.ABORT_LC, lane, d, t0=inp.t, s0=mem.s0,
                        duration=mem.duration))
    t_in = mem.t_in_state + dt
    duration = mem.duration if mem.duration > 0.0 else _lc_duration(inp, cfg)
    if duration is None:
        return (_output(BehaviorState.ABORT_LC, lane, d, inp.t, "abort: quintic > t_max", g, cfg),
                _memory(BehaviorState.ABORT_LC, lane, d, t0=inp.t))
    if t_in >= duration - _EPS:
        return (_output(BehaviorState.KEEP, lane + d, 0, inp.t, "lane change complete",
                        g, cfg), _memory(BehaviorState.KEEP, lane + d, t0=inp.t))
    return (_output(BehaviorState.LANE_CHANGE, lane + d, d, mem.t0, "lane change", g, cfg),
            _memory(BehaviorState.LANE_CHANGE, lane, d, t_in, t0=mem.t0, s0=mem.s0,
                    duration=duration))


def _abort_step(inp: BehaviorInputs, mem: BehaviorMemory,
                cfg: BehaviorConfig) -> tuple[BehaviorOutput, BehaviorMemory]:
    dt = max(0.0, inp.dt)
    t_in = mem.t_in_state + dt
    duration = mem.duration if mem.duration > 0.0 else _lc_duration(inp, cfg)
    if duration is None:
        duration = manoeuvre_duration(cfg.lc.lane_width,
                                      planned_lc_ay(cfg.lc.lane_width, cfg.lc), cfg.lc)
    if t_in >= duration - _EPS:
        return (_output(BehaviorState.KEEP, mem.lane, 0, inp.t, "abort complete",
                        None, cfg), _memory(BehaviorState.KEEP, mem.lane, t0=inp.t))
    return (_output(BehaviorState.ABORT_LC, mem.lane, mem.direction, mem.t0, "abort",
                    None, cfg),
            _memory(BehaviorState.ABORT_LC, mem.lane, mem.direction, t_in, t0=mem.t0,
                    s0=mem.s0, duration=duration))


def _evade_step(inp: BehaviorInputs, mem: BehaviorMemory,
                cfg: BehaviorConfig) -> tuple[BehaviorOutput, BehaviorMemory]:
    dt = max(0.0, inp.dt)
    t_in = mem.t_in_state + dt
    duration = manoeuvre_duration(cfg.lc.lane_width, cfg.lc.a_y_evade, cfg.lc)
    d, lane = mem.direction, mem.lane
    tgt = lane_gap(inp.objects, lane + d, inp.s_front, inp.ego_length, inp.v, cfg)
    if not inp.engaged:
        return (_output(BehaviorState.ABORT_LC, lane, d, inp.t, "evade abort: permission lost", tgt, cfg),
                _memory(BehaviorState.ABORT_LC, lane, d, t0=inp.t, duration=duration))
    if not tgt.safe and lane_gap(inp.objects, lane, inp.s_front, inp.ego_length, inp.v, cfg).safe:
        return (_output(BehaviorState.ABORT_LC, lane, d, inp.t, "evade abort: gap unsafe", tgt, cfg),
                _memory(BehaviorState.ABORT_LC, lane, d, t0=inp.t, duration=duration))
    if t_in >= duration:
        return (_output(BehaviorState.KEEP, mem.lane + mem.direction, 0, inp.t,
                        "evade complete", None, cfg),
                _memory(BehaviorState.KEEP, mem.lane + mem.direction, t0=inp.t))
    return (_output(BehaviorState.EVADE, mem.lane + mem.direction, mem.direction, mem.t0,
                    "evade", None, cfg),
            _memory(BehaviorState.EVADE, mem.lane, mem.direction, t_in, t0=mem.t0))


def behavior_step(inp: BehaviorInputs, mem: BehaviorMemory,
                  cfg: BehaviorConfig) -> tuple[BehaviorOutput, BehaviorMemory]:
    """One tactical tick. Pure: inputs and memory are never mutated."""
    if mem.state is BehaviorState.PREPARE_LC:
        return _prepare_step(inp, mem, cfg)
    if mem.state is BehaviorState.LANE_CHANGE:
        return _change_step(inp, mem, cfg)
    if mem.state is BehaviorState.ABORT_LC:
        return _abort_step(inp, mem, cfg)
    if mem.state is BehaviorState.EVADE:
        return _evade_step(inp, mem, cfg)
    return _keep_step(inp, mem, cfg)
