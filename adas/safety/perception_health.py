"""P6 perception-health monitors [SIM-SURROGATE thresholds, design choices, not measured].

Pure `health_step(state, inputs, cfg) -> (state, HealthOut)`; state is immutable. Each fault has a
debounce (n_on bad ticks to assert, n_off good ticks to clear) and a threshold hysteresis band.
Any asserted fault latches an escalation: DEGRADED at once, HANDOVER after t_handover, MRM after a
further t_mrm. The latch (and the escalation timer) releases only after n_recover consecutive ticks
with no asserted fault; the timer is frozen while no fault is asserted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

OK, DEGRADED, HANDOVER, MRM = "OK", "DEGRADED", "HANDOVER", "MRM"
FAULTS = ("dark", "blocked", "frozen", "latency", "lane_conf", "depth")


@dataclass(frozen=True, slots=True)
class HealthConfig:
    dt: float = 0.05
    luma_min: float = 25.0        # mean luma [0..255]: below -> dark
    var_min: float = 40.0         # luma variance: below -> blocked
    hyst: float = 0.2             # clear band: thresholds relaxed by this fraction once asserted
    n_frozen: int = 3             # identical hashes in a row -> frozen
    lat_budget_ms: float = 60.0
    lat_pct: float = 0.95
    lat_window: int = 20
    lane_conf_min: float = 0.4
    depth_rel_max: float = 0.35   # |depth - track| / track
    n_on: int = 3
    n_off: int = 10
    t_handover: float = 1.0       # [s] after first fault
    t_mrm: float = 2.0            # [s] after handover
    n_recover: int = 40


@dataclass(frozen=True, slots=True)
class HealthInputs:
    luma_mean: float | None = None      # None = no frame
    luma_var: float | None = None
    frame_hash: object = None
    latency_ms: float | None = None
    lane_conf: float | None = None
    depth_range: float | None = None
    track_range: float | None = None


@dataclass(frozen=True, slots=True)
class HealthState:
    bad: tuple = (0,) * len(FAULTS)
    good: tuple = (0,) * len(FAULTS)
    active: tuple = (False,) * len(FAULTS)
    last_hash: object = None
    same: int = 0
    lat: tuple = ()
    latched: bool = False
    since: int = 0
    healthy: int = 0


@dataclass(frozen=True, slots=True)
class HealthOut:
    level: str
    reasons: tuple


def _pct(vals, p):
    s = sorted(vals)
    return s[min(len(s) - 1, math.ceil(p * len(s)) - 1)]


def _low(x, thr, active, hyst):
    return x is None or not math.isfinite(x) or x < thr * (1 + hyst if active else 1)


def _conds(st, inp, cfg, same, lat):
    a = dict(zip(FAULTS, st.active))
    h = cfg.hyst
    depth_bad = False
    if inp.depth_range is not None and inp.track_range is not None:
        if not (math.isfinite(inp.depth_range) and math.isfinite(inp.track_range)) \
                or inp.track_range <= 0:
            depth_bad = True
        else:
            rel = abs(inp.depth_range - inp.track_range) / inp.track_range
            depth_bad = rel > cfg.depth_rel_max * (1 - h if a["depth"] else 1)
    lat_bad = bool(lat) and len(lat) >= min(cfg.lat_window, 5) and \
        _pct(lat, cfg.lat_pct) > cfg.lat_budget_ms * (1 - h if a["latency"] else 1)
    return (
        _low(inp.luma_mean, cfg.luma_min, a["dark"], h),
        _low(inp.luma_var, cfg.var_min, a["blocked"], h),
        same >= cfg.n_frozen,
        lat_bad,
        inp.lane_conf is not None and _low(inp.lane_conf, cfg.lane_conf_min, a["lane_conf"], h),
        depth_bad,
    )


def health_step(state, inp, cfg):
    same = state.same + 1 if inp.frame_hash is not None and inp.frame_hash == state.last_hash else 0
    lat = state.lat
    if inp.latency_ms is not None and math.isfinite(inp.latency_ms):
        lat = (lat + (inp.latency_ms,))[-cfg.lat_window:]
    conds = _conds(state, inp, cfg, same, lat)
    bad, good, active = [], [], []
    for c, b, g, act in zip(conds, state.bad, state.good, state.active):
        b, g = (b + 1, 0) if c else (0, g + 1)
        if not act and b >= cfg.n_on:
            act = True
        elif act and g >= cfg.n_off:
            act = False
        bad.append(b), good.append(g), active.append(act)
    any_active = any(active)
    latched = state.latched or any_active
    healthy = 0 if any_active else state.healthy + 1
    since = state.since + (1 if any_active else 0) if latched else 0
    if latched and healthy >= cfg.n_recover:
        latched, since, healthy = False, 0, 0
    t = since * cfg.dt
    if not latched:
        level = OK
    elif t >= cfg.t_handover + cfg.t_mrm:
        level = MRM
    elif t >= cfg.t_handover:
        level = HANDOVER
    else:
        level = DEGRADED
    new = HealthState(tuple(bad), tuple(good), tuple(active), inp.frame_hash, same, lat,
                      latched, since, healthy)
    reasons = tuple(f"PH:{n}" for n, a in zip(FAULTS, active) if a)
    return new, HealthOut(level, reasons)
