"""Multi-modal trajectory prediction: lane-following (IDM speed) + CTRV free motion. Pedestrians: CV.

World frame x forward, y right. `lanes` is a sequence of (N,2) centreline polylines.
`track` needs x, y, vx, vy, cls and optionally yaw_rate (see imm.TrackOut).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from adas.perception.ai_detector import ObjClass

SIGMA_D = 1.0        # PROPOSED: lateral-offset scale (m) in the lane score
SIGMA_H = 0.35       # PROPOSED: heading-error scale (rad, ~20 deg)
FREE_LOGIT = -4.5    # PROPOSED: CTRV free-motion logit = lane score of a car 3 m off-centre
OFFSET_TAU = 1.5     # PROPOSED: lateral offset decay time-constant onto the centreline (s)
MIN_HEADING_SPEED = 0.5
IDM_A, IDM_B, IDM_T, IDM_S0 = 1.5, 2.0, 1.5, 2.0  # PROPOSED: max accel, comfort decel, headway, min gap
_VEHICLES = (ObjClass.CAR, ObjClass.TRUCK, ObjClass.CYCLIST)


@dataclass(frozen=True, slots=True)
class Mode:
    prob: float
    xy: np.ndarray   # (N, 2)
    t: np.ndarray    # (N,)
    kind: str = ""


def _project(lane: np.ndarray, p: np.ndarray):
    """Nearest point on polyline: (arclen s, closest point, tangent angle)."""
    seg = np.diff(lane, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    L = np.maximum(L, 1e-9)
    cum = np.concatenate([[0.0], np.cumsum(L)])
    u = np.clip(np.einsum("ij,ij->i", p - lane[:-1], seg) / L**2, 0.0, 1.0)
    q = lane[:-1] + seg * u[:, None]
    i = int(np.argmin(np.hypot(*(q - p).T)))
    return cum[i] + u[i] * L[i], q[i], math.atan2(seg[i, 1], seg[i, 0]), cum


def _at(lane: np.ndarray, cum: np.ndarray, s: np.ndarray) -> np.ndarray:
    xy = np.stack([np.interp(s, cum, lane[:, 0]), np.interp(s, cum, lane[:, 1])], axis=1)
    over = s > cum[-1]  # extrapolate straight past the end
    if over.any():
        d = lane[-1] - lane[-2]
        d = d / max(np.hypot(*d), 1e-9)
        xy[over] = lane[-1] + (s[over] - cum[-1])[:, None] * d
    return xy


def _idm_speeds(v0: float, lead, n: int, dt: float) -> np.ndarray:
    """Distance travelled along the lane at each step. lead = (gap_m, v_lead) or None -> constant speed."""
    s, v, out = 0.0, v0, []
    gap, vl = lead if lead else (None, 0.0)
    for _ in range(n):
        if gap is not None:
            sstar = IDM_S0 + max(0.0, v * IDM_T + v * (v - vl) / (2 * math.sqrt(IDM_A * IDM_B)))
            a = IDM_A * (1 - (v / max(v0, 0.1)) ** 4 - (sstar / max(gap, 0.1)) ** 2)
            gap += (vl - v) * dt
        else:
            a = 0.0
        v = max(0.0, v + a * dt)
        s += v * dt
        out.append(s)
    return np.array(out)


def _cv(track, n: int, dt: float) -> np.ndarray:
    t = dt * np.arange(1, n + 1)
    return np.stack([track.x + track.vx * t, track.y + track.vy * t], axis=1)


def _ctrv(track, n: int, dt: float) -> np.ndarray:
    v, yaw, w = math.hypot(track.vx, track.vy), math.atan2(track.vy, track.vx), getattr(track, "yaw_rate", 0.0)
    t = dt * np.arange(1, n + 1)
    if abs(w) < 1e-4:
        return _cv(track, n, dt)
    return np.stack([track.x + v / w * (np.sin(yaw + w * t) - math.sin(yaw)),
                     track.y + v / w * (math.cos(yaw) - np.cos(yaw + w * t))], axis=1)


def predict(track, lanes: Sequence[np.ndarray], horizon: float = 4.0, dt: float = 0.1, k: int = 3,
            lead: tuple[float, float] | None = None) -> tuple[Mode, ...]:
    n = max(1, int(round(horizon / dt)))
    t = dt * np.arange(1, n + 1)
    if track.cls not in _VEHICLES:
        return (Mode(1.0, _cv(track, n, dt), t, "cv"),)

    p = np.array([track.x, track.y])
    speed = math.hypot(track.vx, track.vy)
    heading = math.atan2(track.vy, track.vx)
    cands = []  # (logit, kind, xy)
    prog = _idm_speeds(speed, lead, n, dt)
    for lane in lanes:
        lane = np.asarray(lane, dtype=float)
        if len(lane) < 2:
            continue
        s0, q, tang, cum = _project(lane, p)
        d = float(np.hypot(*(p - q)))
        herr = _wrap(heading - tang) if speed > MIN_HEADING_SPEED else 0.0
        logit = -0.5 * (d / SIGMA_D) ** 2 - 0.5 * (herr / SIGMA_H) ** 2
        xy = _at(lane, cum, s0 + prog) + (p - q) * np.exp(-t / OFFSET_TAU)[:, None]
        cands.append((logit, "lane", xy))
    cands.sort(key=lambda c: -c[0])
    cands = cands[: max(k - 1, 0)] + [(FREE_LOGIT, "ctrv", _ctrv(track, n, dt))]
    logits = np.array([c[0] for c in cands])
    pr = np.exp(logits - logits.max())
    pr /= pr.sum()
    return tuple(Mode(float(q_), c[2], t, c[1]) for q_, c in zip(pr, cands))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def ade_fde(pred, truth) -> tuple[float, float]:
    """Average / final displacement error between (N,2) trajectories (Mode accepted for pred)."""
    e = np.hypot(*(np.asarray(getattr(pred, "xy", pred)) - np.asarray(truth)).T)
    return float(e.mean()), float(e[-1])


def id_switches(assignments: Sequence[dict], route_m: float) -> float:
    """ID switches per 100 m. assignments: per-frame {truth_id: track_id}."""
    last: dict = {}
    n = 0
    for frame in assignments:
        for g, tid in frame.items():
            if g in last and last[g] != tid:
                n += 1
            last[g] = tid
    return 100.0 * n / max(route_m, 1e-9)
