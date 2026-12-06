"""Constant-velocity multi-object tracker in CARLA world frame (x forward, y right)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from adas.perception.ai_detector import ObjClass, PerceivedObj3D

VEL_ALPHA = 0.4  # PROPOSED: exponential smoothing factor for velocity updates


@dataclass(frozen=True, slots=True)
class Track:
    track_id: int
    cls: ObjClass
    x: float
    y: float
    vx: float
    vy: float
    width: float
    length: float
    conf: float
    hits: int
    missed: int


@dataclass(frozen=True, slots=True)
class TrackerState:
    tracks: tuple[Track, ...] = ()
    next_id: int = 1


def _update_track(tr: Track, det: PerceivedObj3D, dt: float) -> Track:
    if dt > 1e-6:
        obs_vx = (det.x - tr.x) / dt
        obs_vy = (det.y - tr.y) / dt
        if tr.hits == 1:
            vx, vy = obs_vx, obs_vy
        else:
            vx = VEL_ALPHA * obs_vx + (1.0 - VEL_ALPHA) * tr.vx
            vy = VEL_ALPHA * obs_vy + (1.0 - VEL_ALPHA) * tr.vy
    else:
        vx, vy = tr.vx, tr.vy
    return Track(
        track_id=tr.track_id,
        cls=tr.cls,
        x=det.x,
        y=det.y,
        vx=vx,
        vy=vy,
        width=det.width,
        length=det.length,
        conf=det.conf,
        hits=tr.hits + 1,
        missed=0,
    )


def tracker_step(
    state: TrackerState,
    detections: Sequence[PerceivedObj3D],
    dt: float,
    max_dist_m: float = 3.5,   # PROPOSED: max association distance in meters
    max_missed: int = 5,       # PROPOSED: max consecutive missed frames before pruning
) -> TrackerState:
    """Predict, greedily associate by class + Euclidean distance, smooth velocity, and prune."""
    preds = [(tr.x + tr.vx * dt, tr.y + tr.vy * dt) for tr in state.tracks]
    pairs: list[tuple[float, int, int]] = []
    for ti, (tr, (px, py)) in enumerate(zip(state.tracks, preds)):
        for di, det in enumerate(detections):
            if tr.cls != det.cls:
                continue
            d = math.hypot(det.x - px, det.y - py)
            if d <= max_dist_m:
                pairs.append((d, ti, di))
    pairs.sort(key=lambda item: item[0])

    matched_t: dict[int, int] = {}
    matched_d: set[int] = set()
    for _, ti, di in pairs:
        if ti not in matched_t and di not in matched_d:
            matched_t[ti] = di
            matched_d.add(di)

    out: list[Track] = []
    for ti, tr in enumerate(state.tracks):
        if ti in matched_t:
            out.append(_update_track(tr, detections[matched_t[ti]], dt))
        elif tr.missed + 1 <= max_missed:
            px, py = preds[ti]
            out.append(Track(
                tr.track_id, tr.cls, px, py, tr.vx, tr.vy,
                tr.width, tr.length, tr.conf, tr.hits, tr.missed + 1,
            ))

    nid = state.next_id
    for di, det in enumerate(detections):
        if di not in matched_d:
            out.append(Track(
                nid, det.cls, det.x, det.y, 0.0, 0.0,
                det.width, det.length, det.conf, 1, 0,
            ))
            nid += 1
    return TrackerState(tracks=tuple(out), next_id=nid)
