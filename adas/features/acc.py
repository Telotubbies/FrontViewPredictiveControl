"""Adaptive Cruise Control: constant time-gap policy (ALGORITHM §5.3) with Stop&Go and CAP.

a_ACC = k1 (d - d0 - tau_h v) + k2 (v_l - v), clipped to [a_min, a_max].
Gains (tau_h=1.8, k1=0.3, k2=0.5) were chosen from the computed string-stability transfer function
G(s) = (k2 s + k1) / (tau_a s^3 + s^2 + (k2 + k1 tau_h) s + k1) with actuator lag tau_a = 0.25 s:
max_w |G(jw)| <= 1 (see tests/test_longitudinal.py). The output is an UPPER BOUND on acceleration;
the arbiter takes min(a_nominal, a_ACC, a_MRM, a_AEB). Sub-modes:
  OFF      - not permitted (supervisor not in ENGAGED/DEGRADED) or driver disabled
  CRUISE   - no target: no ACC demand (speed controller governs)
  FOLLOW   - target present
  STOP_GO  - stopped behind a target: brake held until lead moves AND resume (ENGAGED only)
  CAP      - DEGRADED: same law as a bound only, no Stop&Go automation

Selectable gap (design targets from ISO 15622 tau_min >= 0.8 s with at least one gap in 1.5-2.2 s,
and the UN R171 "inform the driver when the set gap is below 2 s" wording, both as read - NOT
certified): tau_h is derived from gaps[gap_index]; every gap must be >= 0.8 s. The default
gap_index 2 selects 1.8 s, so the law is unchanged from the earlier fixed value.
[SIM-SURROGATE]
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from adas.core.mathutil import clamp, require_finite

TAU_MIN = 0.8   # [s] ISO 15622 minimum selectable time gap (as read)


class AccMode(str, Enum):
    OFF = "OFF"
    CRUISE = "CRUISE"
    FOLLOW = "FOLLOW"
    STOP_GO = "STOP_GO"
    CAP = "CAP"


@dataclass(frozen=True, slots=True)
class AccConfig:
    d0: float = 4.0               # standstill distance [m]
    gaps: tuple[float, ...] = (1.0, 1.5, 1.8, 2.2)   # selectable time gaps [s]
    gap_index: int = 2            # default 1.8 s (behaviour unchanged)
    k1: float = 0.3               # [1/s^2]
    k2: float = 0.5               # [1/s]
    a_min: float = -3.5           # ACC authority (beyond this AEB is responsible)
    a_max: float = 2.0
    v_stop: float = 0.3           # [m/s]
    a_hold: float = -1.5          # standstill hold [m/s^2]
    v_lead_go: float = 0.5        # lead speed that permits a resume [m/s]
    auto_resume: bool = False     # opt-in: leave STOP_GO without a driver resume once the lead has left
    auto_resume_margin: float = 3.0   # gap must exceed d_des + margin [m] (or lead moving)
    auto_resume_ticks: int = 10   # ... for this many consecutive ticks (0.5 s at 20 Hz)

    def __post_init__(self) -> None:
        if not self.gaps:
            raise ValueError("AccConfig: gaps must not be empty")
        if any(g < TAU_MIN for g in self.gaps):
            raise ValueError(f"AccConfig: every time gap must be >= {TAU_MIN} s")
        if not 0 <= self.gap_index < len(self.gaps):
            raise ValueError("AccConfig: gap_index out of range")

    @property
    def tau_h(self) -> float:
        """Effective time gap of the selected gap setting [s]."""
        return self.gaps[self.gap_index]


@dataclass(frozen=True, slots=True)
class AccMemory:
    mode: AccMode = AccMode.OFF
    go_ticks: int = 0             # consecutive ticks the auto-resume condition held


@dataclass(frozen=True, slots=True)
class AccOutput:
    mode: AccMode
    accel: float | None           # None -> no constraint from ACC
    d_des: float | None = None
    gap_below_2s: bool = False    # selected gap < 2 s: driver should be informed (UN R171, as read)


def acc_law(gap: float, v: float, v_lead: float, cfg: AccConfig) -> tuple[float, float]:
    d_des = cfg.d0 + cfg.tau_h * v
    a = cfg.k1 * (gap - d_des) + cfg.k2 * (v_lead - v)
    return clamp(a, cfg.a_min, cfg.a_max), d_des


def acc_step(permitted: bool, degraded: bool, gap: float | None, v: float, v_lead: float,
             resume: bool, mem: AccMemory, cfg: AccConfig) -> tuple[AccOutput, AccMemory]:
    """permitted: supervisor in ENGAGED/DEGRADED and ACC enabled; degraded: DEGRADED (-> CAP)."""
    below_2s = cfg.tau_h < 2.0
    if not permitted:
        return AccOutput(AccMode.OFF, None, gap_below_2s=below_2s), AccMemory(AccMode.OFF)
    if gap is None:
        mode = AccMode.CAP if degraded else AccMode.CRUISE
        return AccOutput(mode, None, gap_below_2s=below_2s), AccMemory(mode)
    require_finite("acc_step", gap, v, v_lead)
    a, d_des = acc_law(gap, v, v_lead, cfg)
    if degraded:
        return AccOutput(AccMode.CAP, a, d_des, below_2s), AccMemory(AccMode.CAP)
    stopped = v < cfg.v_stop and v_lead < cfg.v_stop
    if mem.mode is AccMode.STOP_GO:
        go = resume and v_lead > cfg.v_lead_go
        ticks = 0
        if cfg.auto_resume and not go:
            left = v_lead > cfg.v_lead_go or gap > d_des + cfg.auto_resume_margin
            ticks = mem.go_ticks + 1 if left else 0
            go = ticks >= cfg.auto_resume_ticks
        if not go:
            return (AccOutput(AccMode.STOP_GO, cfg.a_hold, d_des, below_2s),
                    AccMemory(AccMode.STOP_GO, ticks))
        return AccOutput(AccMode.FOLLOW, a, d_des, below_2s), AccMemory(AccMode.FOLLOW)
    if stopped and gap < d_des + 2.0:
        return AccOutput(AccMode.STOP_GO, cfg.a_hold, d_des, below_2s), AccMemory(AccMode.STOP_GO)
    return AccOutput(AccMode.FOLLOW, a, d_des, below_2s), AccMemory(AccMode.FOLLOW)
