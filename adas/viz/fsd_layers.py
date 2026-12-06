"""FSD-style layers as one compact JSON-able dict for the live header (opt-in, CARLA frame, SI).

Layers: banner, occ (occupied cells), lanes (vector lane lines), traj (speed ramp), pred (mode fans).
"""
from __future__ import annotations

import json
import math

import numpy as np

from adas.perception.occupancy import OCCUPIED, OccGrid, cell_state
from adas.road.path import Path
from adas.viz.scene import LANE_WIDTH, actor_box, offset_point

FSD_MAX_BYTES = 12000
OCC_MAX_CELLS, LANE_MAX_PTS, TRAJ_MAX_PTS, PRED_MAX_PTS, PRED_MAX_OBJ = 300, 30, 40, 12, 8
OCC_RES_M, STEP_M, AHEAD_M, PRED_T_S, PRED_DRIFT_M = 0.5, 2.0, 60.0, 4.0, 1.0
BANNERS = {
    "INIT": "Starting up", "STANDBY": "Standby, ready to engage", "ENGAGED": "Driving",
    "DEGRADED": "Degraded, driving carefully", "MRM": "Minimal risk manoeuvre",
    "SAFE_STOP": "Stopped safely", "FAULT": "Fault, driver takeover", "SHUTDOWN": "Shutting down",
}
CTX_BANNERS = (("vru_ahead", "Yielding to pedestrian"), ("red", "Stopping for red light"),
               ("lead", "Following lead vehicle"), ("gap", "Waiting for gap"))


def _r(v, n=2):
    return round(float(v), n) if math.isfinite(float(v)) else 0.0


def banner(state: str, ctx: dict) -> dict:
    """Behaviour text from the supervisor state; context only refines ENGAGED/DEGRADED."""
    text = BANNERS.get(str(state), "Unknown state")
    if str(state) in ("ENGAGED", "DEGRADED"):
        text = next((t for k, t in CTX_BANNERS if ctx.get(k)), text)
    return {"state": str(state), "text": text}


def occupancy_layer(grid: OccGrid) -> dict:
    """Occupied cells of a local grid (grid frame), max-pooled to OCC_RES_M and capped."""
    c, st = grid.cfg, cell_state(grid) == OCCUPIED
    k = max(1, round(OCC_RES_M / c.res))
    ii, jj = np.nonzero(st)
    cells = {(i // k, j // k) for i, j in zip(ii, jj)}
    out = sorted(cells, key=lambda ij: (ij[0] * k * c.res + c.x_min) ** 2 + (ij[1] * k * c.res + c.y_min) ** 2)
    return {"res": k * c.res, "cells": [[_r(c.x_min + (i + .5) * k * c.res), _r(c.y_min + (j + .5) * k * c.res)]
                                        for i, j in out[:OCC_MAX_CELLS]]}


def traj_layer(xy, v) -> list:
    """Planned points [x, y, speed] (max TRAJ_MAX_PTS)."""
    n = min(len(xy), TRAJ_MAX_PTS)
    return [[_r(xy[i][0]), _r(xy[i][1]), _r(v[i])] for i in range(n)]


def pred_layer(objs) -> list:
    """objs: [(id, [(prob, xy (N, 2)), ...])] -> fans, alpha taken from prob by the renderer."""
    out = []
    for oid, modes in list(objs)[:PRED_MAX_OBJ]:
        out.append({"id": oid, "modes": [{"p": _r(p, 3), "pts": [[_r(x), _r(y)] for x, y in np.asarray(xy)[:PRED_MAX_PTS]]}
                                         for p, xy in modes]})
    return out


def fit(fsd: dict, limit: int = FSD_MAX_BYTES) -> dict:
    """Drop the heaviest layers until the JSON fits; the banner is kept."""
    fsd = dict(fsd)
    for key in ("occ", "pred", "lanes", "traj"):
        if len(json.dumps(fsd)) <= limit:
            break
        fsd.pop(key, None)
    return fsd


def _ahead(path: Path, s: float, l: float, step=STEP_M, n=None):
    n = n or int(AHEAD_M / step) + 1
    return [offset_point(path, min(s + k * step, path.length), l)[:2] for k in range(n)]


def _num(row, key):
    try:
        return float(row.get(key, math.nan))
    except (TypeError, ValueError):
        return math.nan


def from_row(row: dict, path: Path) -> dict:
    """Live adapter: layers built from the logged row alone (no stack objects are in the loop here)."""
    s, v, vt = _num(row, "s"), _num(row, "v"), _num(row, "v_target")
    if not math.isfinite(s):
        return fit({"banner": banner(row.get("state"), {})})
    acts, e_y = row.get("actors", ()), _num(row, "e_y")
    ahead = [a for a in acts if 0.0 < a[1] - s < AHEAD_M and abs(a[2] - e_y) < 2.0]
    ctx = {"vru_ahead": any(a[4] < 1.2 and a[3] < 2.5 for a in ahead), "red": row.get("sig_color") == "RED",
           "lead": any(a[4] >= 1.2 for a in ahead)}
    cells = {(math.floor(x / OCC_RES_M), math.floor(y / OCC_RES_M))
             for a in acts if abs(a[1] - s) < AHEAD_M
             for x, y in _box_samples(actor_box(path, *a[1:5]))}
    x0, y0 = _ahead(path, s, 0.0, n=1)[0]
    cells = sorted(cells, key=lambda c: (c[0] * OCC_RES_M - x0) ** 2 + (c[1] * OCC_RES_M - y0) ** 2)[:OCC_MAX_CELLS]
    half = 0.5 * LANE_WIDTH
    pts = _ahead(path, s, 0.0)
    ramp = np.linspace(v if math.isfinite(v) else 0.0, vt if math.isfinite(vt) else 0.0, len(pts))
    if ctx["red"]:
        ramp = ramp * np.linspace(1.0, 0.0, len(pts))
    pred = []
    for a in ahead[:PRED_MAX_OBJ]:
        sp, ts = max(a[5], 0.0), np.linspace(0.0, PRED_T_S, PRED_MAX_PTS)
        modes = [(p, [offset_point(path, min(a[1] + sp * t, path.length), a[2] + d * t / PRED_T_S)[:2] for t in ts])
                 for p, d in ((0.7, 0.0), (0.15, -PRED_DRIFT_M), (0.15, PRED_DRIFT_M))]
        pred.append((a[0], modes))
    return fit({"banner": banner(row.get("state"), ctx),
                "occ": {"res": OCC_RES_M, "cells": [[_r((i + .5) * OCC_RES_M), _r((j + .5) * OCC_RES_M)] for i, j in cells]},
                "lanes": [[[_r(x), _r(y)] for x, y in _ahead(path, s, l, 3.0, LANE_MAX_PTS)] for l in (-half, half)],
                "traj": traj_layer(pts, ramp), "pred": pred_layer(pred)})


def _box_samples(corners, step=OCC_RES_M):
    """Points filling a rotated box (4 corners), spaced step apart."""
    a, b, d = corners[0], corners[1], corners[3]
    na, nb = max(2, int(np.hypot(*(b - a)) / step) + 1), max(2, int(np.hypot(*(d - a)) / step) + 1)
    return [a + (b - a) * u + (d - a) * w for u in np.linspace(0, 1, na) for w in np.linspace(0, 1, nb)]
