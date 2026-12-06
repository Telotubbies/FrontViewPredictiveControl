"""Traffic Sign Recognition consumer: confirmed speed-limit adoption -> v_limit for the planner.

Input: SIGN ObjectTracks carrying speed_limit [m/s] (oracle + noise in the surrogate; a real
detector is out of scope). A sign is adopted after the same value has been seen in the relevance
window for n_confirm consecutive ticks; the adopted limit persists after the sign leaves view
(a limit applies until superseded). States: OFF (no limit known) -> ACTIVE(limit); a new
confirmed value supersedes; reset() on route change returns to OFF (release edge).
Informational only: it bounds v_ref, never commands braking itself.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from adas.core.types import ObjectKind, ObjectTrack


@dataclass(frozen=True, slots=True)
class TsrConfig:
    x_max: float = 60.0           # [m] relevance window ahead
    y_max: float = 8.0            # [m] lateral (right-hand roadside + gantry)
    n_confirm: int = 3
    v_min: float = 2.0            # [m/s] plausibility bounds for a speed limit
    v_max: float = 45.0


@dataclass(frozen=True, slots=True)
class TsrMemory:
    v_limit: float | None = None
    candidate: float | None = None
    count: int = 0


def _relevant(o: ObjectTrack, cfg: TsrConfig) -> bool:
    return (o.kind is ObjectKind.SIGN and o.speed_limit is not None
            and math.isfinite(o.speed_limit) and cfg.v_min <= o.speed_limit <= cfg.v_max
            and 0.0 <= o.x_rel <= cfg.x_max and abs(o.y_rel) <= cfg.y_max)


def tsr_step(objs: list[ObjectTrack], mem: TsrMemory, cfg: TsrConfig) -> tuple[float | None,
                                                                              TsrMemory]:
    signs = sorted((o for o in objs if _relevant(o, cfg)), key=lambda o: o.x_rel)
    if not signs:
        return mem.v_limit, TsrMemory(mem.v_limit)
    seen = signs[0].speed_limit
    count = mem.count + 1 if mem.candidate is not None and abs(seen - mem.candidate) < 1e-6 else 1
    if count >= cfg.n_confirm:
        return seen, TsrMemory(seen, seen, count)
    return mem.v_limit, TsrMemory(mem.v_limit, seen, count)


def tsr_reset() -> TsrMemory:
    return TsrMemory()
