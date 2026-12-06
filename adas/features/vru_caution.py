"""Precautionary speed cap near a narrow road user at the lane edge [SIM-SURROGATE, PROPOSED].

A cyclist or pedestrian that stands or moves beside the path can step in with less lead than
the brakes need. Measured (CARLA 3 Dec 2026 stored runs, sudden-emergence crossing): the VRU
starts moving ~0.6 s before the ego front arrives, reaches the ego body 0.48 s after it starts,
and the AEB plus plant need ~0.2 s to build -6.5 m/s^2. Braking alone then avoids contact only
from about 5.5 m/s or less (0.5 m left at 5.5); the 60 km/h case reached the lane at 9.6 m/s.

This module only LIMITS the speed target. Pure function; the stack applies it opt-in.
Rule: a narrow road user (width <= narrow_max, kind VEHICLE or PEDESTRIAN: a cyclist is a
VEHICLE in CARLA, so the width decides, not the kind) at path offset |y| <= y_watch gives
  t_e   = clear lateral distance to the ego body / assumed emergence speed of its kind
  v_obj = max(V_FLOOR, 2 A_BRAKE (t_e - T_REACT))     (can stop before the VRU line)
  cap   = sqrt(v_obj^2 + 2 A_PLAN x)                  (comfort-decel approach to the VRU)
so the cap never goes below V_FLOOR (no full stop for a walker on the pavement), parked cars
(wide) and signs are never considered, and every constant below is PROPOSED.
Hysteresis: an already engaged id uses the wider keep limits; the cap relaxes at A_RELEASE.
Shortcut: position only; a VRU moving away or along the road still counts, upgrade with the
tracked heading when the perception provides it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from adas.core.mathutil import require_finite
from adas.core.types import ObjectKind, ObjectTrack

A_BRAKE = 5.0        # [m/s^2] PROPOSED design brake (measured plateau 6.5 = mu g)
T_REACT = 0.2        # [s] PROPOSED: trigger tick 0.05 + ramp, measured in stored runs
V_FLOOR = 3.5        # [m/s] PROPOSED: the cap never goes lower (no stop for a walker)
A_PLAN = 1.5         # [m/s^2] PROPOSED approach decel (< planner a_dec 2.0, jerk lag margin)
A_RELEASE = 1.5      # [m/s^2] PROPOSED rate at which the cap is lifted again
_NO_CAP = math.inf


@dataclass(frozen=True, slots=True)
class CautionConfig:
    half_ego: float = 0.925      # [m] ego half width
    narrow_max: float = 1.0      # [m] PROPOSED: wider objects (cars) are never road users here
    narrow_keep: float = 1.15    # [m] PROPOSED hysteresis for an engaged id
    y_watch: float = 5.0         # [m] PROPOSED path offset that engages
    y_keep: float = 5.5          # [m] PROPOSED path offset that keeps it engaged
    x_watch: float = 70.0        # [m] PROPOSED look-ahead
    x_keep: float = 80.0         # [m]
    ego_length: float = 4.7      # [m] cap holds until the ego rear bumper has passed
    u_pedestrian: float = 2.8    # [m/s] PROPOSED assumed emergence speed (running)
    u_vehicle: float = 4.2       # [m/s] PROPOSED (cyclist 15 km/h)
    v_off: float = 30.0          # [m/s] a cap above this is no cap


@dataclass(frozen=True, slots=True)
class CautionMemory:
    cap: float = _NO_CAP         # last output [m/s]
    ids: tuple[int, ...] = ()    # engaged track ids


@dataclass(frozen=True, slots=True)
class CautionOutput:
    v_cap: float                 # [m/s], inf = no cap
    a_ff: float                  # [m/s^2] <= 0 slope of the cap while it falls (for speed_ref_step)
    track_id: int | None


def _engaged(o: ObjectTrack, held: bool, cfg: CautionConfig) -> bool:
    if o.kind is ObjectKind.SIGN:
        return False
    w_max, y_max, x_max = ((cfg.narrow_keep, cfg.y_keep, cfg.x_keep) if held
                           else (cfg.narrow_max, cfg.y_watch, cfg.x_watch))
    behind = -(o.length + cfg.ego_length)
    return o.width <= w_max and abs(o.y_rel) <= y_max and behind < o.x_rel <= x_max


def _cap_of(o: ObjectTrack, cfg: CautionConfig) -> float:
    u = cfg.u_pedestrian if o.kind is ObjectKind.PEDESTRIAN else cfg.u_vehicle
    clear = max(abs(o.y_rel) - 0.5 * o.width - cfg.half_ego, 0.0)
    v_obj = max(V_FLOOR, 2.0 * A_BRAKE * (clear / u - T_REACT))
    return math.sqrt(v_obj * v_obj + 2.0 * A_PLAN * max(o.x_rel, 0.0))


def caution_speed(objs: Sequence[ObjectTrack], v: float, mem: CautionMemory,
                  cfg: CautionConfig, dt: float) -> tuple[CautionOutput, CautionMemory]:
    """Speed cap [m/s] from the tracked objects of this tick; pure, returns the new memory."""
    require_finite("caution_speed", v, dt, *(x for o in objs for x in (o.x_rel, o.y_rel, o.width)))
    live = [o for o in objs if _engaged(o, o.track_id in mem.ids, cfg)]
    best = min(live, key=lambda o: _cap_of(o, cfg), default=None)
    raw = _cap_of(best, cfg) if best is not None else _NO_CAP
    out = min(raw, mem.cap + A_RELEASE * dt)           # rate-limited release, instant tightening
    if out >= cfg.v_off:
        out = _NO_CAP
    falling = best is not None and best.x_rel > 0.0 and out == raw
    outp = CautionOutput(out, -A_PLAN if falling else 0.0, best.track_id if best else None)
    return outp, CautionMemory(out, tuple(o.track_id for o in live))
