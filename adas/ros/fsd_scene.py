"""FSD layers (header["fsd"], CARLA frame) -> marker specs in the ROS frame (y flipped)."""
import math

import numpy as np

try:
    from . import scene3d as S
except ImportError:
    import scene3d as S

OCC_RGB, LANE_RGB, PRED_RGB = (1.0, 0.45, 0.1), (0.9, 0.9, 0.95), (0.7, 0.3, 1.0)
SPEED_MAX_MPS, FADE_S = 20.0, 4.0
BANNER_RGB = {"ENGAGED": S.PATH_GREEN, "STANDBY": S.BLUE, "DEGRADED": S.AMBER}


def _xyz(pts, z):
    return [(float(p[0]), -float(p[1]), z) for p in pts]


def speed_rgb(v):
    """Red (stopped) through amber to green (SPEED_MAX_MPS)."""
    f = float(np.clip(v / SPEED_MAX_MPS, 0.0, 1.0))
    return (1.0 - max(0.0, 2 * f - 1), min(1.0, 2 * f), 0.1)


def _pairs(pts):
    return [q for a, b in zip(pts[:-1], pts[1:]) for q in (a, b)]


def fsd_specs(h, ego):
    fsd = h.get("fsd")
    if not isinstance(fsd, dict):
        return []
    z, out = ego[2], []
    b = fsd.get("banner")
    if isinstance(b, dict) and b.get("text"):
        yaw = float(ego[3]) if len(ego) >= 4 and S._num(ego[3]) else 0.0
        c, s = math.cos(yaw), math.sin(yaw)
        banner_pos = (float(ego[0]) + 18.0 * c, float(ego[1]) + 18.0 * s, float(z) + 4.2)
        out.append(S._text("fsd_banner", 0, banner_pos, 0.75, str(b["text"]),
                           BANNER_RGB.get(b.get("state"), S.RED)))
    occ = fsd.get("occ") or {}
    if occ.get("cells"):
        r = float(occ.get("res", 0.5))
        out.append(S._spec("points", "fsd_occ", 0, OCC_RGB, 0.8, scale=(r, r, 0.0),
                           points=_xyz(occ["cells"], z + 0.08)))
    for i, lane in enumerate(fsd.get("lanes") or []):
        if len(lane) >= 2:
            out.append(S._lines("line", "fsd_lane", i, LANE_RGB, 0.9, _xyz(lane, z + 0.1), 0.12))
    tr = fsd.get("traj") or []
    if len(tr) >= 2:
        pts = _xyz(tr, z + 0.15)
        cols = [(*speed_rgb(p[2]), 1.0) for p in tr]
        out.append(S._lines("line", "fsd_traj", 0, S.WHITE, 1.0, pts, 0.35, colors=cols))
    k = 0
    for obj in fsd.get("pred") or []:
        for m in obj.get("modes", ()):
            if len(m.get("pts", ())) >= 2:
                out.append(S._lines("line", "fsd_pred", k, PRED_RGB, 0.15 + 0.85 * float(m.get("p", 0.0)),
                                    _xyz(m["pts"], z + 0.2), 0.15))
                k += 1
    return out
