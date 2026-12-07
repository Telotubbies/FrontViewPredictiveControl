"""Blind Spot Warning + Lane Change Assist inhibit (closing vehicle) with debounced occupancy.

Ego frame: x forward from the ego FRONT bumper, y right; ObjectTrack.x_rel is the target's rear
bumper relative to the ego front bumper, so the target occupies [x_rel, x_rel + length].
Blind-spot zone per side (geometry in the style of ISO 17387, values are design choices and NOT
claimed compliant):
    lateral:      target body overlaps [w_ego/2 + y_in, w_ego/2 + y_out] on that side
    longitudinal: target body overlaps [-(L_ego + x_back), -x_front_offset]
Closing vehicle (LCA): same lateral band, target behind ego (x_rel + length < 0), approaching with
TTC = gap / closing_speed < t_closing within x_lca_range.
States per side: CLEAR <-> OCCUPIED with on/off debounce counters (release edge explicit).
Warning level: 1 = object present, 2 = object present AND indicator on that side.
A lane change to a side is inhibited when its level >= 1 (zone or closing).
"""
from __future__ import annotations

from dataclasses import dataclass

from adas.core.types import ObjectKind, ObjectTrack
from adas.features.ldw import Side


@dataclass(frozen=True, slots=True)
class BswConfig:
    ego_length: float = 4.7
    ego_width: float = 1.85
    y_in: float = 0.5
    y_out: float = 3.0
    x_back: float = 3.0
    x_front_offset: float = 1.5   # ~driver position behind the front bumper
    x_lca_range: float = 70.0
    t_closing: float = 3.5        # [s]
    n_on: int = 2                 # ticks to declare occupied
    n_off: int = 5                # ticks to declare clear


@dataclass(frozen=True, slots=True)
class SideMemory:
    occupied: bool = False
    count: int = 0


@dataclass(frozen=True, slots=True)
class BswMemory:
    left: SideMemory = SideMemory()
    right: SideMemory = SideMemory()


@dataclass(frozen=True, slots=True)
class BswOutput:
    left_level: int
    right_level: int

    def lane_change_inhibited(self, side: Side) -> bool:
        return (self.left_level if side is Side.LEFT else self.right_level) >= 1 \
            if side is not Side.NONE else False


def _in_lateral_band(o: ObjectTrack, side: Side, cfg: BswConfig) -> bool:
    sgn = 1.0 if side is Side.RIGHT else -1.0
    y_near, y_far = sgn * o.y_rel - 0.5 * o.width, sgn * o.y_rel + 0.5 * o.width
    return y_far >= 0.5 * cfg.ego_width + cfg.y_in and y_near <= 0.5 * cfg.ego_width + cfg.y_out


def in_blind_zone(o: ObjectTrack, side: Side, cfg: BswConfig) -> bool:
    if o.kind is not ObjectKind.VEHICLE or not _in_lateral_band(o, side, cfg):
        return False
    return o.x_rel + o.length >= -(cfg.ego_length + cfg.x_back) and o.x_rel <= -cfg.x_front_offset


def closing_from_behind(o: ObjectTrack, side: Side, cfg: BswConfig) -> bool:
    if o.kind is not ObjectKind.VEHICLE or not _in_lateral_band(o, side, cfg):
        return False
    front_of_target = o.x_rel + o.length          # <= 0 when behind the ego front bumper
    gap = -(front_of_target) - cfg.ego_length      # target front -> ego rear bumper
    if gap <= 0.0 or gap > cfg.x_lca_range or o.v_rel_x <= 0.0:
        return False
    return gap / o.v_rel_x < cfg.t_closing


def _debounce(raw: bool, m: SideMemory, cfg: BswConfig) -> SideMemory:
    if raw == m.occupied:
        return SideMemory(m.occupied, 0)
    count = m.count + 1
    if count >= (cfg.n_on if raw else cfg.n_off):
        return SideMemory(raw, 0)
    return SideMemory(m.occupied, count)


def bsw_step(objs: list[ObjectTrack], indicator: Side, mem: BswMemory,
             cfg: BswConfig) -> tuple[BswOutput, BswMemory]:
    def raw(side: Side) -> bool:
        return any(in_blind_zone(o, side, cfg) or closing_from_behind(o, side, cfg) for o in objs)

    left, right = _debounce(raw(Side.LEFT), mem.left, cfg), _debounce(raw(Side.RIGHT), mem.right, cfg)

    def level(m: SideMemory, side: Side) -> int:
        return 0 if not m.occupied else 2 if indicator is side else 1

    return BswOutput(level(left, Side.LEFT), level(right, Side.RIGHT)), BswMemory(left, right)

