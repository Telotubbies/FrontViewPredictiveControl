"""In-path target selection (STATE §ACC/TJA): corridor along the previewed path + ID persistence.

ObjectTrack.y_rel / v_rel_y are PATH-RELATIVE (offset and rate w.r.t. the EGO PATH, so a
same-lane object has y_rel = 0 on a curve too): the corridor is |y_rel| <= (w_corr + obj
width) / 2 and no curvature term enters. ACC is position-only and switches to a new target only
after it has persisted n_persist ticks (cut-in filter).

AEB may use predictive_in_path(): an object outside the corridor now is also a candidate when
its constant-velocity prediction is inside the corridor while the ego passes its station
(PROPOSED, gap fix for crossing VRUs; see the function docstring). [SIM-SURROGATE]
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from adas.core.types import ObjectKind, ObjectTrack

_IN_PATH_KINDS = (ObjectKind.VEHICLE, ObjectKind.PEDESTRIAN)


@dataclass(frozen=True, slots=True)
class TargetConfig:
    corridor_width: float = 2.6   # [m] ~ lane width minus margin; for 3.5 m lanes
    x_max: float = 150.0          # [m]
    n_persist: int = 3            # ticks
    t_pred_max: float = 3.0       # [s] PROPOSED AEB prediction horizon (crossing VRUs)
    v_y_deadband_vehicle: float = 0.3   # [m/s] PROPOSED: vehicle lateral-rate noise floor
    ego_length: float = 4.7       # [m] PROPOSED: ego length for the ego-occupation sweep


@dataclass(frozen=True, slots=True)
class TargetMemory:
    target_id: int | None = None
    candidate_id: int | None = None
    candidate_count: int = 0


def _candidate(obj: ObjectTrack, cfg: TargetConfig) -> bool:
    return obj.kind in _IN_PATH_KINDS and 0.0 < obj.x_rel + obj.length <= cfg.x_max


def in_path(obj: ObjectTrack, kappa: float, cfg: TargetConfig) -> bool:
    """Position-only corridor test. `kappa` is unused: y_rel is already path-relative."""
    if not _candidate(obj, cfg):
        return False
    return abs(obj.y_rel) <= 0.5 * (cfg.corridor_width + obj.width)


def _predicted_rate(obj: ObjectTrack, cfg: TargetConfig) -> float:
    """v_rel_y of the prediction; vehicle lateral-rate noise below the deadband counts as 0."""
    if obj.kind is ObjectKind.VEHICLE and abs(obj.v_rel_y) < cfg.v_y_deadband_vehicle:
        return 0.0
    return obj.v_rel_y


def predictive_in_path(obj: ObjectTrack, kappa: float, cfg: TargetConfig) -> bool:
    """AEB in-path test: in the corridor now, or predicted to be while the ego passes (PROPOSED).

    t_reach = x_rel / -v_rel_x is when the ego front bumper reaches the object; the ego then
    occupies the object's station for (ego_length + obj.length) / -v_rel_x more seconds. With a
    constant v_rel_y the path-relative offset is linear in t, so the swept offsets are a segment
    whose exact min/max is tested against the corridor (no sampling). Not closing (v_rel_x >= 0)
    or reaching beyond t_pred_max -> the position-only result, never a test at a capped time.
    kappa is unused: y_rel is already path-relative.
    """
    if in_path(obj, kappa, cfg):
        return True
    if not _candidate(obj, cfg) or obj.v_rel_x >= 0.0:
        return False
    closing = -obj.v_rel_x
    t_reach = max(obj.x_rel, 0.0) / closing
    if t_reach > cfg.t_pred_max:
        return False
    t_end = t_reach + (cfg.ego_length + obj.length) / closing
    v_y = _predicted_rate(obj, cfg)
    y_enter, y_exit = obj.y_rel + v_y * t_reach, obj.y_rel + v_y * t_end
    half = 0.5 * (cfg.corridor_width + obj.width)
    return min(y_enter, y_exit) <= half and max(y_enter, y_exit) >= -half


def nearest_in_path(objs: Iterable[ObjectTrack], kappa: float,
                    cfg: TargetConfig, predictive: bool = False) -> ObjectTrack | None:
    test = predictive_in_path if predictive else in_path
    cands = [o for o in objs if test(o, kappa, cfg)]
    return min(cands, key=lambda o: o.x_rel) if cands else None


def select_acc_target(objs: list[ObjectTrack], kappa: float, mem: TargetMemory,
                      cfg: TargetConfig) -> tuple[ObjectTrack | None, TargetMemory]:
    """No valid current target -> adopt the nearest in-path object immediately (a cut-out that
    reveals a slower car must not be delayed). Current target present and a DIFFERENT nearer
    object appears (cut-in) -> switch only after it has been nearest for n_persist ticks."""
    in_path_objs = {o.track_id: o for o in objs if in_path(o, kappa, cfg)}
    nearest = nearest_in_path(in_path_objs.values(), kappa, cfg)
    if nearest is None:
        return None, TargetMemory()
    current = in_path_objs.get(mem.target_id) if mem.target_id is not None else None
    if current is None or nearest.track_id == current.track_id:
        return nearest, TargetMemory(nearest.track_id)
    count = mem.candidate_count + 1 if nearest.track_id == mem.candidate_id else 1
    if count >= cfg.n_persist:
        return nearest, TargetMemory(nearest.track_id)
    return current, TargetMemory(current.track_id, nearest.track_id, count)
