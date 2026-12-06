"""Read a traffic-light colour from the camera image (logged only, never a control input).

Map-assisted colour reading, not object detection: the head box comes from the map's light
boxes projected with the camera pose; only the colour inside that box is read from pixels.
No CARLA import. All thresholds are PROPOSED.
"""
from __future__ import annotations

import numpy as np

from adas.planning.signals import LightColor
from adas.viz.camera_math import world_to_optical

MIN_BOX_PX = 3.0
MIN_LIT_PX = 2
V_MIN = 0.78               # PROPOSED: "lit" brightness (0..1)
S_MIN = 0.55               # PROPOSED: "lit" saturation
FACING_COS = 0.7           # PROPOSED: head face vs ego heading, |cos| above this = facing ego
HUE_BANDS = ((LightColor.RED, (-25.0, 18.0)), (LightColor.YELLOW, (22.0, 70.0)),
             (LightColor.GREEN, (85.0, 175.0)))
POSITION_BANDS = ((0.0, 0.6), (0.2, 0.8), (0.4, 1.0))  # PROPOSED: red/yellow/green place in head
MIN_FILL = 0.5             # PROPOSED: blob area / bbox area
MAX_ASPECT = 2.0
MAX_AREA_FRAC = 0.6        # PROPOSED: blob bbox area / box area
DARK_V = 0.5               # PROPOSED: housing brightness around a lamp
MIN_DARK_RING = 0.7
CORE_V, CORE_S = 0.95, 0.35
_UNKNOWN = (LightColor.UNKNOWN, 0.0)


MAX_CROP_PX = 96   # PROPOSED: longest crop side before HSV; shortcut: stride decimation, a lamp under k px can vanish


def _hsv(px: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = px.astype(float) / 255.0
    r, g, b = p[:, 0], p[:, 1], p[:, 2]
    v = p.max(axis=1)
    d = v - p.min(axis=1)
    s = np.where(v > 0, d / np.maximum(v, 1e-9), 0.0)
    dd = np.maximum(d, 1e-9)
    h = np.where(v == r, ((g - b) / dd) % 6, np.where(v == g, (b - r) / dd + 2, (r - g) / dd + 4))
    return h * 60.0, s, v


def _blobs(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """4-connected components of a boolean mask (small boxes only)."""
    seen = np.zeros_like(mask)
    out = []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        stack, comp = [(y, x)], []
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            comp.append((cy, cx))
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] \
                        and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        out.append(comp)
    return out


def _lamp(comp, color_px: np.ndarray, val: np.ndarray, area_box: float):
    """(colour, fill) if comp is a compact blob with a dark surround and one clear hue, else None."""
    ys, xs = np.array(comp).T
    bh, bw = np.ptp(ys) + 1, np.ptp(xs) + 1
    fill = len(comp) / (bh * bw)
    if fill < MIN_FILL or max(bh, bw) > MAX_ASPECT * min(bh, bw) \
            or bh * bw > MAX_AREA_FRAC * area_box:
        return None
    y0, y1, x0, x1 = max(ys.min() - 1, 0), ys.max() + 2, max(xs.min() - 1, 0), xs.max() + 2
    ring = np.ones(val[y0:y1, x0:x1].shape, bool)
    ring[ys - y0, xs - x0] = False
    if not ring.any() or (val[y0:y1, x0:x1][ring] < DARK_V).mean() < MIN_DARK_RING:
        return None
    hues = color_px[ys, xs]  # band index per pixel, -1 = not coloured
    counts = [(int((hues == i).sum()), i) for i in range(len(HUE_BANDS))]
    n, i = max(counts)
    if n < MIN_LIT_PX or n < 0.8 * (hues >= 0).sum():
        return None
    return i, fill, float(ys.mean()), float(xs.mean())


def _position_ok(idx: int, cy: float, cx: float, box: tuple[int, int, int, int]) -> bool:
    """Red first (top, or left on a wide head), green last; a square box skips the check.
    shortcut: horizontal heads assumed red-left, upgrade with a per-country flag."""
    u0, v0, u1, v1 = box
    w, h = u1 - u0, v1 - v0
    if 0.8 <= w / h <= 1.25:
        return True
    frac = (cx - u0) / w if w > h else (cy - v0) / h
    lo, hi = POSITION_BANDS[idx]
    return lo <= frac <= hi


def classify_light(rgb: np.ndarray, box: tuple[float, float, float, float]
                   ) -> tuple[LightColor, float]:
    """Find the one compact bright blob on a dark surround in box (u0, v0, u1, v1), read its hue
    and check its place in the head. Anything ambiguous gives (UNKNOWN, 0.0): wrong is worse."""
    h_img, w_img = rgb.shape[:2]
    u0, v0, u1, v1 = box
    iu0, iv0 = max(int(np.floor(u0)), 0), max(int(np.floor(v0)), 0)
    iu1, iv1 = min(int(np.ceil(u1)), w_img), min(int(np.ceil(v1)), h_img)
    if u1 - u0 < MIN_BOX_PX or v1 - v0 < 1.0 or iu1 - iu0 < MIN_BOX_PX or iv1 <= iv0:
        return _UNKNOWN
    k = -(-max(iv1 - iv0, iu1 - iu0) // MAX_CROP_PX)    # decimate big crops: cost grows with area
    crop = rgb[iv0:iv1:k, iu0:iu1:k, :3]
    hh, ww = crop.shape[:2]
    h, s, v = _hsv(crop.reshape(-1, 3))
    hue = np.where(h > 340.0, h - 360.0, h)
    band = np.full(len(h), -1)
    for i, (_, (lo, hi)) in enumerate(HUE_BANDS):
        band[(hue >= lo) & (hue <= hi)] = i
    coloured = (v >= V_MIN) & (s >= S_MIN) & (band >= 0)
    band = np.where(coloured, band, -1).reshape(hh, ww)
    val = v.reshape(hh, ww)
    near = np.pad(band >= 0, 1)
    near = near[:-2, 1:-1] | near[2:, 1:-1] | near[1:-1, :-2] | near[1:-1, 2:]
    core = (val >= CORE_V) & (s.reshape(hh, ww) <= CORE_S) & near  # overexposed lamp centre
    found = [_lamp(c, band, val, hh * ww) for c in _blobs((band >= 0) | core)]
    found = [f for f in found if f is not None]
    if len(found) != 1:
        return _UNKNOWN
    i, fill, cy, cx = found[0]
    if not _position_ok(i, cy, cx, (0, 0, ww, hh)):
        return _UNKNOWN
    n = int((band == i).sum())
    return HUE_BANDS[i][0], float(fill) * min(1.0, n / 4.0)


def head_box(corners_world: np.ndarray, cam_to_world: np.ndarray, K: np.ndarray,
             width: int, height: int) -> tuple[float, float, float, float] | None:
    """Pixel box of one head's 8 world corners; None if any corner is behind the camera
    or the box misses the image. shortcut: a head straddling the near plane is dropped."""
    o = world_to_optical(corners_world, cam_to_world)
    if np.any(o[:, 2] < 0.1):
        return None
    uv = (K @ o.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    u0, v0 = uv.min(axis=0)
    u1, v1 = uv.max(axis=0)
    if u1 < 0 or v1 < 0 or u0 > width or v0 > height:
        return None
    return float(u0), float(v0), float(u1), float(v1)


def _facing_ego(corners: np.ndarray, ego_fwd: np.ndarray) -> bool:
    # shortcut: normal = thinnest axis of the box, sign unknown; |cos| only, upgrade with box rotation
    c = corners - corners.mean(axis=0)
    normal = np.linalg.svd(c, full_matrices=False)[2][-1]
    return abs(float(normal @ ego_fwd)) >= FACING_COS


def pick_head(heads: list[np.ndarray], cam_to_world: np.ndarray, K: np.ndarray,
              width: int, height: int) -> int | None:
    """Index of the head facing the ego (camera forward = ego heading) nearest the image
    centre among those inside the image; None if there is none."""
    fwd = np.asarray(cam_to_world)[:3, 0]
    best, best_d = None, float("inf")
    for i, corners in enumerate(heads):
        box = head_box(corners, cam_to_world, K, width, height)
        if box is None or not _facing_ego(np.asarray(corners, float), fwd):
            continue
        d = np.hypot((box[0] + box[2]) / 2 - width / 2, (box[1] + box[3]) / 2 - height / 2)
        if d < best_d:
            best, best_d = i, d
    return best


# --------------------------------------------------------------- strip search (haze-robust)

STRIP_PEAK_V = 150         # PROPOSED: a lit lamp is at least this bright (0..255)
STRIP_CONTRAST = 55        # PROPOSED: lamp minus local background brightness
STRIP_MIN_DCHROMA = 28     # PROPOSED: colour excess over the local background (haze keeps hue, loses saturation)
STRIP_BG_PX = 25           # box-filter size of the local background


def _box_mean(a: np.ndarray, k: int) -> np.ndarray:
    """k x k moving average (edge-replicated) of a 2-D or 3-D array over the first two axes."""
    pad = k // 2
    p = np.pad(a, ((pad, pad), (pad, pad)) + ((0, 0),) * (a.ndim - 2), mode="edge")
    c = p.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0)) + ((0, 0),) * (a.ndim - 2))
    h, w = a.shape[:2]
    return (c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]) / float(k * k)


def classify_light_strip(rgb: np.ndarray, u: float, v_lo: float, v_hi: float, half_w: float,
                         lamp_px: float) -> tuple[LightColor, float]:
    """Colour of the lit lamp in the image strip u +- half_w, v_lo..v_hi (pixels).

    For a map-assisted reader whose head height is unknown (2.5 m in one town, 6 m in another):
    a lit lamp is a small bright blob with a colour excess over its local background, so it still
    reads in fog where the saturation is gone. lamp_px is the expected lamp diameter at the head's
    range. Several differently coloured blobs, or none, give UNKNOWN.
    """
    h, w = rgb.shape[:2]
    u0, u1 = max(int(u - half_w), 0), min(int(u + half_w) + 1, w)
    v0, v1 = max(int(v_lo), 0), min(int(v_hi) + 1, h)
    if u1 - u0 < 3 or v1 - v0 < 3:
        return _UNKNOWN
    pad = STRIP_BG_PX // 2
    ctx = rgb[max(v0 - pad, 0):v1 + pad, max(u0 - pad, 0):u1 + pad, :3].astype(np.float32)
    bg = _box_mean(ctx, STRIP_BG_PX)
    oy, ox = v0 - max(v0 - pad, 0), u0 - max(u0 - pad, 0)
    px = ctx[oy:oy + v1 - v0, ox:ox + u1 - u0]
    d = px - bg[oy:oy + v1 - v0, ox:ox + u1 - u0]
    dr, dg, db = d[..., 0], d[..., 1], d[..., 2]
    peak = px.max(axis=2)
    lit = (peak >= STRIP_PEAK_V) & (d.max(axis=2) >= STRIP_CONTRAST)
    lo = STRIP_MIN_DCHROMA
    red = lit & (dr - np.maximum(dg, db) >= lo)
    grn = lit & (dg - dr >= 0.6 * lo) & (dg - db >= 0.3 * lo)
    yel = lit & (peak >= 225) & (np.abs(dr - dg) <= 0.6 * lo) & (np.minimum(dr, dg) - db >= 0.6 * lo) & ~red & ~grn
    best = []
    for col, m in ((LightColor.RED, red), (LightColor.GREEN, grn), (LightColor.YELLOW, yel)):
        for comp in _blobs(m):
            ys, xs = np.array(comp).T
            size = max(np.ptp(ys), np.ptp(xs)) + 1
            if size > max(3.0 * lamp_px, 4.0) or len(comp) < 1:
                continue
            cx = xs.mean() + u0
            score = len(comp) * 1.0 / (1.0 + abs(cx - u) / max(half_w, 1.0))
            best.append((score, col, len(comp)))
    if not best:
        return _UNKNOWN
    best.sort(key=lambda t: -t[0])
    cols = {b[1] for b in best if b[0] >= 0.5 * best[0][0]}
    if len(cols) != 1:
        return _UNKNOWN
    return best[0][1], float(min(1.0, best[0][2] / 3.0))
