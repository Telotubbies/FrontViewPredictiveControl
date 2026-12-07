"""P3 Hybrid AI-Control Safety Shield and Shadow Evaluator.

Pure per-tick safety envelope over AI/nominal control commands (CARLA signs:
e_y > 0 right, delta > 0 right, SI units) and 1-to-1 shadow-mode evaluator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

_SOLID_LINE_CLEARANCE_RATIO = 0.8  # PROPOSED: fraction of (lane_half_w - ego_half_w)


@dataclass(frozen=True, slots=True)
class ShieldConfig:
    a_brake_max: float = 6.0    # [m/s^2] PROPOSED
    reaction_s: float = 0.25    # [s] PROPOSED
    min_gap_m: float = 2.5      # [m] PROPOSED
    vru_margin_m: float = 4.0   # [m] PROPOSED
    lane_half_w: float = 1.75   # [m] PROPOSED
    ego_half_w: float = 0.95    # [m] PROPOSED
    max_lat_accel: float = 4.5  # [m/s^2] PROPOSED
    mrm_decel: float = -3.0     # [m/s^2] PROPOSED


@dataclass(frozen=True, slots=True)
class ShieldInput:
    delta_cmd: float
    a_cmd: float
    v: float
    e_y: float
    kappa: float
    solid_left: bool = False
    solid_right: bool = False
    lead_gap: float = float("nan")
    lead_rel_v: float = 0.0
    lead_is_vru: bool = False
    can_healthy: bool = True
    perception_ok: bool = True


@dataclass(frozen=True, slots=True)
class ShieldOutput:
    delta_cmd: float
    a_cmd: float
    intervened: bool
    mrm_required: bool
    reason: str


@dataclass(frozen=True, slots=True)
class ShadowMetrics:
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    pos_rmse_m: float


def _rss_decel(inp: ShieldInput, cfg: ShieldConfig) -> float | None:
    if not math.isfinite(inp.lead_gap):
        return None
    v_ego = max(0.0, inp.v)
    v_lead = max(0.0, v_ego + inp.lead_rel_v)
    margin = cfg.min_gap_m + (cfg.vru_margin_m if inp.lead_is_vru else 0.0)
    dv2 = max(0.0, v_ego * v_ego - v_lead * v_lead)
    d_req = v_ego * cfg.reaction_s + dv2 / (2.0 * cfg.a_brake_max) + margin
    if inp.lead_gap >= d_req:
        return None
    avail = max(0.1, inp.lead_gap - margin)
    a_req = -dv2 / (2.0 * avail) if dv2 > 0.0 else cfg.mrm_decel
    return max(-cfg.a_brake_max, a_req)


def _solid_line_clamp(inp: ShieldInput, cfg: ShieldConfig) -> float | None:
    bar = _SOLID_LINE_CLEARANCE_RATIO * (cfg.lane_half_w - cfg.ego_half_w)
    if inp.solid_right and inp.e_y >= bar and inp.delta_cmd > 0.0:
        return 0.0
    if inp.solid_left and inp.e_y <= -bar and inp.delta_cmd < 0.0:
        return 0.0
    return None


def _lat_accel_decel(inp: ShieldInput, cfg: ShieldConfig) -> float | None:
    ak = abs(inp.kappa)
    if ak <= 1e-9 or inp.v * inp.v * ak <= cfg.max_lat_accel:
        return None
    v_safe = math.sqrt(cfg.max_lat_accel / ak)
    return max(-cfg.a_brake_max, -(abs(inp.v) - v_safe) / cfg.reaction_s)


def shield_step(inp: ShieldInput, cfg: ShieldConfig = ShieldConfig()) -> ShieldOutput:
    """Evaluate safety envelope and return clamped command with intervention reason."""
    if not all(math.isfinite(x) for x in (inp.delta_cmd, inp.a_cmd, inp.v, inp.e_y, inp.kappa)):
        return ShieldOutput(0.0, cfg.mrm_decel, True, True, "INVALID_INPUT")
    if not inp.can_healthy:
        a_mrm = max(-cfg.a_brake_max, min(inp.a_cmd, cfg.mrm_decel))
        return ShieldOutput(inp.delta_cmd, a_mrm, True, True, "CAN_FAULT")
    if not inp.perception_ok:
        a_mrm = max(-cfg.a_brake_max, min(inp.a_cmd, cfg.mrm_decel))
        return ShieldOutput(inp.delta_cmd, a_mrm, True, True, "PERCEPTION_LOSS")

    a_cmd, delta_cmd, reason = inp.a_cmd, inp.delta_cmd, "OK"
    rss_a = _rss_decel(inp, cfg)
    if rss_a is not None:
        a_cmd = max(-cfg.a_brake_max, min(a_cmd, rss_a))
        reason = "RSS_STOP_MARGIN"

    clamped_delta = _solid_line_clamp(inp, cfg)
    if clamped_delta is not None:
        delta_cmd = clamped_delta
        reason = "SOLID_LINE" if reason == "OK" else reason

    lat_a = _lat_accel_decel(inp, cfg)
    if lat_a is not None:
        a_cmd = max(-cfg.a_brake_max, min(a_cmd, lat_a))
        reason = "LAT_ACCEL" if reason == "OK" else reason

    return ShieldOutput(delta_cmd, a_cmd, reason != "OK", False, reason)


def shadow_compare(
    truth_xy: Sequence[tuple[float, float]],
    ai_xy: Sequence[tuple[float, float]],
    match_radius_m: float = 3.5,   # PROPOSED: ~2 m known position bias
) -> ShadowMetrics:
    """Greedy nearest-neighbor 1-to-1 evaluation of AI detections vs simulator truth."""
    pairs = sorted(
        (math.hypot(tx - ax, ty - ay), i, j)
        for i, (tx, ty) in enumerate(truth_xy)
        for j, (ax, ay) in enumerate(ai_xy)
    )
    used_t: set[int] = set()
    used_a: set[int] = set()
    sq_err = 0.0
    for dist, i, j in pairs:
        if dist > match_radius_m:
            break
        if i not in used_t and j not in used_a:
            used_t.add(i)
            used_a.add(j)
            sq_err += dist * dist
    tp = len(used_t)
    fp = len(ai_xy) - tp
    fn = len(truth_xy) - tp
    precision = tp / len(ai_xy) if ai_xy else math.nan     # NaN = no data
    recall = tp / len(truth_xy) if truth_xy else math.nan
    rmse = math.sqrt(sq_err / tp) if tp > 0 else 0.0
    return ShadowMetrics(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, pos_rmse_m=rmse)
