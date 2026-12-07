"""Driving-rule status of one logged tick for the command-center panels [SIM-CARLA].

Every threshold is PROPOSED, not taken from a regulation. Inputs are RunLog columns; a missing or
NaN column gives NA and never raises. Light colour and solid lines are simulator truth.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

KMH = 3.6
SPEED_OK_KMH, SPEED_WARN_KMH = 1.0, 5.0          # PROPOSED
GAP_OK_S, GAP_WARN_S, GAP_MAX_M, GAP_V_MIN = 2.0, 1.0, 100.0, 1.0   # PROPOSED
LANE_WARN_M, LANE_VIOL_M = 0.4, 0.8              # PROPOSED
HALF_LANE_M, HALF_BODY_M = 1.75, 0.95
LANE_PITCH_M = 3.5                               # lane centres sit at e_y = 0, 3.5, ...
STOP_DECEL_WARN = 2.0                            # [m/s^2] PROPOSED: decel needed to stop at the line


@dataclass(frozen=True, slots=True)
class RuleStatus:
    rule: str
    level: str      # OK | WARN | VIOLATION | NA
    text: str


def _num(row: Mapping, key: str) -> float:
    try:
        v = float(row.get(key, math.nan))
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def _speed(row: Mapping) -> RuleStatus:
    v, lim = _num(row, "v") * KMH, _num(row, "v_limit") * KMH
    if math.isnan(v) or math.isnan(lim):
        return RuleStatus("SPEED LIMIT", "NA", "no limit")
    over = v - lim
    level = "OK" if over <= SPEED_OK_KMH else "WARN" if over <= SPEED_WARN_KMH else "VIOLATION"
    return RuleStatus("SPEED LIMIT", level, f"{v:.0f} / {lim:.0f} km/h")


def _flag(value) -> bool:
    """True only for a real true: NaN, None and the string "False" are false."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1")
    try:
        return float(value) == 1.0      # numpy bool, 1, 1.0; NaN/None are false
    except (TypeError, ValueError):
        return False


def _light(row: Mapping) -> RuleStatus:
    if _flag(row.get("sig_ran_red")) or _flag(row.get("ran_red_hold")):
        return RuleStatus("TRAFFIC LIGHT", "VIOLATION", "RAN RED")
    color, gap = str(row.get("sig_color") or ""), _num(row, "sig_gap")
    if color not in ("RED", "YELLOW", "GREEN"):
        return RuleStatus("TRAFFIC LIGHT", "NA", "no light")
    if color == "GREEN":
        return RuleStatus("TRAFFIC LIGHT", "OK", color if math.isnan(gap) else f"{color}, {gap:.0f} m")
    if math.isnan(gap):
        level = "OK" if row.get("lon_src") == "SIGNAL" else "WARN"
        return RuleStatus("TRAFFIC LIGHT", level, color)
    v = _num(row, "v")
    need = 0.0 if math.isnan(v) else v * v / (2.0 * max(gap, 0.1))
    # shortcut: lon_src == "SIGNAL" stands in for "stopping"; a lead brake is not told apart
    warn = row.get("lon_src") != "SIGNAL" and need > STOP_DECEL_WARN
    return RuleStatus("TRAFFIC LIGHT", "WARN" if warn else "OK", f"{color}, stop in {gap:.0f} m")


def _following(row: Mapping) -> RuleStatus:
    gap, v = _num(row, "gap"), _num(row, "v")
    if math.isnan(gap) or math.isnan(v) or gap > GAP_MAX_M or v < GAP_V_MIN:
        return RuleStatus("FOLLOWING GAP", "NA", "no lead")
    t = gap / v
    level = "OK" if t >= GAP_OK_S else "WARN" if t >= GAP_WARN_S else "VIOLATION"
    return RuleStatus("FOLLOWING GAP", level, f"{t:.1f} s")


def _dev(row: Mapping) -> float:
    return _num(row, "e_y") - _num(row, "e_y_ref")


def _lane(row: Mapping) -> RuleStatus:
    d = abs(_dev(row))
    if math.isnan(d):
        return RuleStatus("LANE KEEPING", "NA", "no data")
    level = "OK" if d <= LANE_WARN_M else "WARN" if d <= LANE_VIOL_M else "VIOLATION"
    return RuleStatus("LANE KEEPING", level, f"{d:.2f} m off centre")


def _solid(row: Mapping) -> RuleStatus:
    # solid_left/right come from the CARLA lane the car physically occupies (world.py
    # _solid_lines), so the offset is taken from the nearest lane centre, not from e_y_ref
    # (which moves ahead of the car during a lane change).
    e_y = _num(row, "e_y")
    if math.isnan(e_y):
        return RuleStatus("SOLID LINE", "NA", "no data")
    dev = e_y - LANE_PITCH_M * round(e_y / LANE_PITCH_M)
    key = "solid_right" if dev > 0 else "solid_left"
    solid = _num(row, key) if not isinstance(row.get(key), bool) else float(row[key])
    if math.isnan(solid):
        return RuleStatus("SOLID LINE", "NA", "no data")
    if not solid:
        return RuleStatus("SOLID LINE", "OK", "clear")
    margin = HALF_LANE_M - HALF_BODY_M - abs(dev)
    return RuleStatus("SOLID LINE", "VIOLATION" if margin < 0 else "OK", f"{margin:.2f} m to line")


def rules_status(row: Mapping) -> tuple[RuleStatus, ...]:
    return tuple(f(row) for f in (_speed, _light, _following, _lane, _solid))
