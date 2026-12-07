"""Driver-monitoring (DMS) escalation to hands-on requests, acoustic warnings and RMF.

[SIM-SURROGATE] The driver is not observed: `DriverSignals` is a scripted stand-in for a real
DMS camera / hands-on sensor (see driver_state.py). This module maps those signals to the HMI
warning ladder and to risk-mitigation / disengagement requests.

Two profiles (cfg.profile), timings as read from the cited documents - this is NOT a compliance
claim, and the model has not been verified against the regulations:
  R171    UN R171 00 series as read: hands-off > 5 s -> visual hands-on request, a further 10 s
          -> acoustic; eyes-off-road > 5 s -> visual eyes-on request, a further 3 s -> acoustic;
          still unresolved after the acoustic warning -> RMF request (controlled deceleration,
          hazard lights).
  R79_B1  UN R79 rev4 5.6.2.2.5 as read: hands-off -> optical warning at 15 s, acoustic at 30 s,
          system deactivation within 30 s after the acoustic warning starts (the model acts at
          that deadline).
Levels only rise while a condition persists; each condition's timer restarts at zero when the
condition clears, and no timer runs unless the system is engaged. Timings the read text does not
fix are marked UNVERIFIED / PROPOSED in HmiConfig. R79_B1 supervises hands only.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from adas.hmi.driver_state import DriverSignals

PROFILES = ("R171", "R79_B1")


class HmiLevel(str, Enum):
    NONE = "NONE"
    VISUAL = "VISUAL"
    ACOUSTIC = "ACOUSTIC"
    RMF_REQUEST = "RMF_REQUEST"      # risk mitigation: controlled decel + hazard lights


class HmiReason(str, Enum):
    NONE = "NONE"
    HANDS_OFF = "HANDS_OFF"
    EYES_OFF = "EYES_OFF"


_RANK = {HmiLevel.NONE: 0, HmiLevel.VISUAL: 1, HmiLevel.ACOUSTIC: 2, HmiLevel.RMF_REQUEST: 3}
_Thr = tuple[float, float, float]   # (visual, acoustic, rmf) crossing times [s]


@dataclass(frozen=True, slots=True)
class HmiConfig:
    """Timings per profile. Comments cite the read source; PROPOSED/UNVERIFIED when it is silent."""
    profile: str = "R171"
    # UN R171 00 series as read: hands-off > 5 s -> visual, 10 s later -> acoustic.
    r171_t_hands_visual: float = 5.0
    r171_t_hands_acoustic: float = 15.0       # = 5 + 10
    # UN R171 00 series as read: eyes-off-road > 5 s -> visual, 3 s later -> acoustic.
    r171_t_eyes_visual: float = 5.0
    r171_t_eyes_acoustic: float = 8.0         # = 5 + 3
    r171_t_rmf_after_acoustic: float = 10.0   # UNVERIFIED: the read text fixes no RMF delay
    # UN R171 00 series as read: RMF deceleration magnitude <= 4 m/s^2 (arbiter ramp floor).
    rmf_decel: float = -4.0
    # UN R79 rev4 5.6.2.2.5 as read: optical at 15 s, acoustic at 30 s.
    r79_t_optical: float = 15.0
    r79_t_acoustic: float = 30.0
    # UN R79 rev4 5.6.2.2.5 as read: deactivate within 30 s after the acoustic warning starts;
    # acting exactly at that deadline is a PROPOSED choice, not a text requirement.
    r79_t_deactivate_after_acoustic: float = 30.0


@dataclass(frozen=True, slots=True)
class HmiMemory:
    t_hands_off: float = 0.0     # [s] hands off, continuously, while engaged
    t_eyes_off: float = 0.0      # [s] eyes off road, continuously, while engaged


@dataclass(frozen=True, slots=True)
class HmiOutput:
    level: HmiLevel
    reason: HmiReason
    t_hands_off: float
    t_eyes_off: float
    t_level: float               # [s] since the current level was reached
    request_rmf: bool
    request_disengage: bool
    hazard_lights: bool


def _level_at(t: float, thr: _Thr) -> tuple[HmiLevel, float]:
    """Level for a condition active for t seconds, and the time since that level was reached."""
    t_visual, t_acoustic, t_rmf = thr
    if t >= t_rmf:
        return HmiLevel.RMF_REQUEST, t - t_rmf
    if t >= t_acoustic:
        return HmiLevel.ACOUSTIC, t - t_acoustic
    if t >= t_visual:
        return HmiLevel.VISUAL, t - t_visual
    return HmiLevel.NONE, 0.0


def _r171(sig: DriverSignals, t_hands: float, t_eyes: float,
          cfg: HmiConfig) -> tuple[HmiLevel, HmiReason, float]:
    """Highest active condition wins; on a tie hands-off wins (steering authority first)."""
    # An unresponsive driver skips the remaining acoustic period: RMF at the acoustic onset.
    rmf_delay = cfg.r171_t_rmf_after_acoustic if sig.responsive else 0.0
    hands_thr = (cfg.r171_t_hands_visual, cfg.r171_t_hands_acoustic,
                 cfg.r171_t_hands_acoustic + rmf_delay)
    eyes_thr = (cfg.r171_t_eyes_visual, cfg.r171_t_eyes_acoustic,
                cfg.r171_t_eyes_acoustic + rmf_delay)
    lh, t_level_h = _level_at(t_hands, hands_thr)
    le, t_level_e = _level_at(t_eyes, eyes_thr)
    if lh is not HmiLevel.NONE and _RANK[lh] >= _RANK[le]:
        return lh, HmiReason.HANDS_OFF, t_level_h
    if le is not HmiLevel.NONE:
        return le, HmiReason.EYES_OFF, t_level_e
    return HmiLevel.NONE, HmiReason.NONE, 0.0


def _r79(t_hands: float, cfg: HmiConfig) -> tuple[HmiLevel, float]:
    """Hands-only ladder; no RMF, deactivation is requested separately."""
    return _level_at(t_hands, (cfg.r79_t_optical, cfg.r79_t_acoustic, float("inf")))


def escalation_step(sig: DriverSignals, system_engaged: bool, mem: HmiMemory, cfg: HmiConfig,
                     dt: float) -> tuple[HmiOutput, HmiMemory]:
    """One tick. Pure: sig and mem are not mutated, the new memory is returned."""
    if cfg.profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {cfg.profile!r}")
    if not system_engaged:
        return HmiOutput(HmiLevel.NONE, HmiReason.NONE, 0.0, 0.0, 0.0,
                         False, False, False), HmiMemory()
    t_hands = mem.t_hands_off + dt if not sig.hands_on else 0.0
    t_eyes = mem.t_eyes_off + dt if not sig.eyes_on_road else 0.0
    if cfg.profile == "R171":
        level, reason, t_level = _r171(sig, t_hands, t_eyes, cfg)
        rmf = level is HmiLevel.RMF_REQUEST
        out = HmiOutput(level, reason, t_hands, t_eyes, t_level, rmf, False, rmf)
        return out, HmiMemory(t_hands, t_eyes)
    level, t_level = _r79(t_hands, cfg)
    disengage = t_hands >= cfg.r79_t_acoustic + cfg.r79_t_deactivate_after_acoustic
    reason = HmiReason.NONE if level is HmiLevel.NONE else HmiReason.HANDS_OFF
    out = HmiOutput(level, reason, t_hands, t_eyes, t_level, False, disengage, False)
    return out, HmiMemory(t_hands, t_eyes)
