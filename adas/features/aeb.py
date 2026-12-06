"""Autonomous Emergency Braking: required deceleration (ALGORITHM §5.4 v2) + latched staging.

All quantities are magnitudes unless stated: b >= 0 is a deceleration, a < 0 is a command.
Staging (REC, tune per scenario): FCW at TTC < 2.6 s or b_req > 2; PARTIAL at b_req > 3;
FULL at TTC < 1.2 s or b_req > 5 (incl. +inf). Braking levels only escalate while latched.

FCW lead (design target from UN R152 5.2.1.1, as read - not certified): PARTIAL/FULL may only
be commanded once FCW has been continuously active for t_fcw_lead = 0.8 s. The exception is an
"unavoidable" threat, defined precisely as b_req > |a_full|: the minimal constant deceleration
(after t_sys) that keeps gap >= d_margin already exceeds the hardest brake AEB can command, so
waiting for the 0.8 s lead could only make the collision worse. In that case braking starts
immediately and the output flags fcw_lead_violated_unavoidable. This is a design margin, NOT a
compliance claim. [SIM-SURROGATE]

Release (v2, after a measured [SIM-SURROGATE] creep/re-trigger cycle against a stopped lead):
the threat must be CLEAR for t_clear, where clear means
  - moving: no warning request AND (no target OR not closing OR b_req < b_clear), and
  - HOLD (stopped by AEB): no target OR lead driving away (v_lead > v_release) OR driver override.
So once braking for a stopped obstacle, AEB brakes to standstill and holds; it never releases
into a creep towards the same obstacle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

from adas.core.mathutil import require_finite

INF = math.inf


class AebLevel(IntEnum):
    OFF = 0
    FCW = 1        # warning only, no braking
    PARTIAL = 2
    FULL = 3
    HOLD = 4       # stopped by AEB, brake held until the threat clears


BRAKING = (AebLevel.PARTIAL, AebLevel.FULL, AebLevel.HOLD)


@dataclass(frozen=True, slots=True)
class AebConfig:
    t_sys: float = 0.3           # sensing + actuation latency [s] (plant tau_accel = 0.25 s)
    d_margin: float = 1.0        # standstill margin d_0 [m]
    ttc_fcw: float = 2.6
    ttc_full: float = 1.2
    b_fcw: float = 2.0
    b_partial: float = 3.0
    b_full: float = 5.0
    a_partial: float = -4.0
    a_full: float = -8.0         # plant clamps at -mu g
    a_hold: float = -3.0
    v_stop: float = 0.1          # [m/s]
    t_clear: float = 1.0         # threat-absent time to release [s]
    b_clear: float = 0.5         # residual required decel regarded as "no threat" [m/s^2]
    v_release: float = 0.5       # lead speed that releases HOLD [m/s]
    t_fcw_lead: float = 0.8      # [s] FCW must precede braking (UN R152 5.2.1.1, as read)


@dataclass(frozen=True, slots=True)
class AebMemory:
    level: AebLevel = AebLevel.OFF
    t_clear: float = 0.0
    t_fcw: float = 0.0           # continuous FCW-on time [s]


@dataclass(frozen=True, slots=True)
class AebOutput:
    level: AebLevel
    fcw: bool
    accel: float | None          # None when not braking (does not take part in the min)
    b_req: float
    ttc: float
    fcw_lead_violated_unavoidable: bool = False   # braked before the 0.8 s FCW lead (see module)


def _lead_travel(v_l: float, b_l: float, t: float) -> float:
    if b_l <= 0.0:
        return v_l * t
    t_stop = v_l / b_l
    if t >= t_stop:
        return v_l * v_l / (2.0 * b_l)
    return v_l * t - 0.5 * b_l * t * t


def time_to_collision(gap: float, v_ego: float, v_lead: float) -> float:
    closing = v_ego - v_lead
    if gap <= 0.0:
        return 0.0
    return gap / closing if closing > 0.0 else INF


def required_deceleration(gap: float, v_ego: float, v_lead: float, a_lead: float,
                          t_sys: float, d_margin: float) -> float:
    """Minimal constant ego deceleration (after t_sys) that keeps gap >= d_margin. May be +inf.

    A gap already inside the margin after the latency is only a threat when it is still closing:
    an opening gap (faster lead, or braking that cannot eat the deficit before the lead slows to
    the ego speed) needs no braking, so it must not trigger FULL AEB.
    """
    require_finite("required_deceleration", gap, v_ego, v_lead, a_lead, t_sys, d_margin)
    if v_ego < 0.0 or v_lead < 0.0 or t_sys < 0.0:
        raise ValueError("speeds and latency must be >= 0 (forward gear only)")
    b_l = max(0.0, -a_lead)
    v_l = max(0.0, v_lead - b_l * t_sys)
    d = gap - d_margin - (v_ego * t_sys - _lead_travel(v_lead, b_l, t_sys))
    if v_ego == 0.0:
        return 0.0                     # stopped: nothing left to brake (margin includes standstill)
    if d <= 0.0:
        if v_ego > v_l:
            return INF
        gain = (v_l - v_ego) ** 2 / (2.0 * b_l) if b_l > 0.0 else INF
        return 0.0 if gain >= -d else INF   # margin recovered only if the opening covers it
    v_rel = v_ego - v_l
    if v_rel > 0.0:
        b_b = b_l + v_rel * v_rel / (2.0 * d)
        t_star = 2.0 * d / v_rel     # = v_rel / (b_b - b_l); this form cannot divide by 0
        if b_l == 0.0 or t_star <= v_l / b_l:
            return b_b
    if b_l > 0.0 or v_l == 0.0:
        lead_stop = v_l * v_l / (2.0 * b_l) if b_l > 0.0 else 0.0
        return v_ego * v_ego / (2.0 * (d + lead_stop))
    return 0.0


def _requested(b_req: float, ttc: float, cfg: AebConfig) -> AebLevel:
    if ttc < cfg.ttc_full or b_req > cfg.b_full:
        return AebLevel.FULL
    if b_req > cfg.b_partial:
        return AebLevel.PARTIAL
    if ttc < cfg.ttc_fcw or b_req > cfg.b_fcw:
        return AebLevel.FCW
    return AebLevel.OFF


def _accel(level: AebLevel, cfg: AebConfig) -> float | None:
    return {AebLevel.PARTIAL: cfg.a_partial, AebLevel.FULL: cfg.a_full,
            AebLevel.HOLD: cfg.a_hold}.get(level)


def _is_clear(cur: AebLevel, req: AebLevel, gap: float | None, v_lead: float, b_req: float,
              ttc: float, driver_override: bool, cfg: AebConfig) -> bool:
    if gap is None or driver_override:
        return True
    if cur is AebLevel.HOLD:
        return v_lead > cfg.v_release
    return req is AebLevel.OFF and (ttc == INF or b_req < cfg.b_clear)


def _gate_braking(req: AebLevel, level: AebLevel, t_fcw: float, unavoid: bool,
                  cfg: AebConfig) -> tuple[AebLevel, bool]:
    """Hold a PARTIAL/FULL request at FCW until the FCW lead is met (unless unavoidable).

    Returns (request, fcw_lead_violated_unavoidable for this tick).
    """
    if req not in (AebLevel.PARTIAL, AebLevel.FULL):
        return req, False
    if level in BRAKING or t_fcw >= cfg.t_fcw_lead:
        return req, False
    return (AebLevel.FULL, True) if unavoid else (AebLevel.FCW, False)


def aeb_step(gap: float | None, v_ego: float, v_lead: float, a_lead: float, dt: float,
             mem: AebMemory, cfg: AebConfig,
             driver_override: bool = False) -> tuple[AebOutput, AebMemory]:
    """gap=None means no in-path target. Pure function of (inputs, memory)."""
    if gap is None:
        b_req, ttc = 0.0, INF
    else:
        b_req = required_deceleration(gap, v_ego, v_lead, a_lead, cfg.t_sys, cfg.d_margin)
        ttc = time_to_collision(gap, v_ego, v_lead)
    req = _requested(b_req, ttc, cfg)
    t_fcw = mem.t_fcw + dt if req >= AebLevel.FCW else 0.0
    unavoid = b_req > abs(cfg.a_full)     # +inf included: already inside the margin
    req, violated = _gate_braking(req, mem.level, mem.t_fcw, unavoid, cfg)
    clear = _is_clear(mem.level, req, gap, v_lead, b_req, ttc, driver_override, cfg)
    t_clear = mem.t_clear + dt if clear else 0.0
    level = _next_level(mem.level, req, v_ego, t_clear, cfg)
    out = AebOutput(level, fcw=level is not AebLevel.OFF, accel=_accel(level, cfg),
                    b_req=b_req, ttc=ttc, fcw_lead_violated_unavoidable=violated)
    return out, AebMemory(level, t_clear, t_fcw)


def _next_level(cur: AebLevel, req: AebLevel, v_ego: float, t_clear: float,
                cfg: AebConfig) -> AebLevel:
    if cur in BRAKING:
        if t_clear >= cfg.t_clear:
            return AebLevel.OFF                       # release edge (no absorbing state)
        if v_ego < cfg.v_stop:
            return AebLevel.HOLD
        if cur is AebLevel.HOLD:                      # rolling again while held -> re-brake
            return max(req, AebLevel.PARTIAL)
        return max(cur, req)                          # latched: escalate only
    if req is AebLevel.OFF:
        return AebLevel.OFF if t_clear >= cfg.t_clear or cur is AebLevel.OFF else cur
    return req
