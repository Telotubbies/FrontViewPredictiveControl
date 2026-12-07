"""Pure Dreamview-style 3D scene specs for the RViz view (numpy only, no ROS), converted to Marker in live_node.

A spec is a dict: type, ns, id, rgb, alpha, scale, and as needed pos, quat, points, colors, text, closed.
types: cube cyl sphere arrow text line (strip) lines (list) tris points. Input is the CARLA frame (y right);
specs are in the ROS frame (y and yaw negated). `ego` below is already ROS: (x, y, z, yaw).
Objects come only from header["ai_objects"]. Simulator truth is drawn only when asked for, and a missing AI
stream says so; it never falls back to truth. Every builder skips bad input (None, NaN, wrong type, short
polylines, duplicate ids) and never raises.
"""
import math

import numpy as np

GREEN, AMBER, RED, BLUE = (0.30, 0.76, 0.54), (0.96, 0.71, 0.27), (1.00, 0.48, 0.45), (0.42, 0.58, 1.00)
PATH_GREEN = (0.0, 230 / 255, 64 / 255)
STATE_COLOR = {"ENGAGED": PATH_GREEN, "STANDBY": BLUE, "DEGRADED": AMBER}  # any other state: RED
LIGHT_COLOR = {"RED": RED, "YELLOW": AMBER, "GREEN": GREEN}
LIGHT_ORDER = ("RED", "YELLOW", "GREEN")
OFF_LAMP = (0.20, 0.20, 0.20)
TRUTH_GREY, STOP_RED, WHITE = (0.55, 0.55, 0.55), (1.0, 0.1, 0.1), (1.0, 1.0, 1.0)
FORZA_GREEN, FORZA_YELLOW, FORZA_RED = (0.15, 0.90, 0.35), (1.0, 0.78, 0.10), (0.98, 0.18, 0.18)
NO_AI_TEXT = "AI PERCEPTION: NO DATA"
HEIGHT_STOPS = ((0.0, (0, 255, 255)), (1.0, (0, 255, 0)), (2.0, (255, 255, 0)), (3.5, (255, 0, 0)))  # PROPOSED m

# Dreamview palette (0xRRGGBB)
KIND_COLOR = {"VEHICLE": 0x00FF3C, "PEDESTRIAN": 0xFFEA00, "BICYCLE": 0x00DCEB, "UNKNOWN": 0xA020F0}
CIPV_COLOR = 0xFF9966
FENCE_COLOR = {"STOP": 0xFF3030, "FOLLOW": 0x1AD061, "YIELD": 0xFF30F7}
_KIND_WORDS = {"VEHICLE": ("car", "truck", "bus", "vehicle", "motorcycle"), "PEDESTRIAN": ("person", "pedestrian"),
               "BICYCLE": ("bicycle", "cyclist", "bike")}
KIND_HEIGHT_M = {"VEHICLE": 1.6, "PEDESTRIAN": 1.8, "BICYCLE": 1.5, "UNKNOWN": 1.5}
KIND_SIZE_M = {"VEHICLE": (4.5, 1.9), "PEDESTRIAN": (0.6, 0.6), "BICYCLE": (1.8, 0.7), "UNKNOWN": (1.0, 1.0)}  # PROPOSED (length, width)

MAX_OBJECTS = 64
ID_MOD = 1 << 24            # object ids wrap here so marker ids stay int32
PRED_STEP_S, PRED_HORIZON_S, PRED_MIN_V = 0.5, 3.0, 0.5
TRACK_EMA, TRACK_DROP_S = 0.5, 1.0
CIPV_LATERAL_M = 1.5
OBJ_ALPHA, FOOT_ALPHA, PRED_ALPHA = 0.9, 0.25, 0.6

BAND_HALF_M, BAND_ALPHA_NEAR, BAND_ALPHA_FAR, BAND_RANGE_M = 1.0, 0.85, 0.25, 60.0
CHEVRON_STEP_M, TICK_STEP_M, MAX_PATH_POINTS = 5.0, 10.0, 512
RING_RADII_M, RING_COLOR, RING_ALPHA, RING_SEGMENTS = (10.0, 20.0, 30.0, 40.0), (0.35, 0.35, 0.35), 0.5, 64
FENCE_WIDTH_M, FENCE_HEIGHT_M, FENCE_ALPHA = 3.5, 1.5, 0.35

BODY_RGB, GLASS_RGB, HEADLIGHT_RGB = (0.22, 0.28, 0.38), (0.06, 0.08, 0.11), (1.0, 0.93, 0.72)  # PROPOSED
TAIL_BRIGHT, TAIL_DIM = (1.0, 0.04, 0.04), (0.35, 0.02, 0.02)
WHEEL_RADIUS_M, WHEEL_WIDTH_M, STEER_MAX_RAD = 0.33, 0.22, 0.7
BRAKE_A = -0.5


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _on(v):
    """Truthiness of a flag that may be bool, number, string or junk (NaN is off)."""
    return v != 0 if _num(v) else (not isinstance(v, float)) and bool(v)


def _fmt(v, spec=".1f"):
    return format(v, spec) if _num(v) else "-"


def _rgb(c):
    return ((c >> 16) & 255) / 255, ((c >> 8) & 255) / 255, (c & 255) / 255


def _quat(yaw, roll=0.0):
    """Quaternion (x, y, z, w) of Rz(yaw) * Rx(roll)."""
    a, b = yaw / 2, roll / 2
    return (math.cos(a) * math.sin(b), math.sin(a) * math.sin(b), math.sin(a) * math.cos(b), math.cos(a) * math.cos(b))


def _spec(type_, ns, i, rgb, alpha=1.0, **kw):
    return dict(type=type_, ns=ns, id=i, rgb=tuple(rgb), alpha=alpha, **kw)


def _solid(type_, ns, i, rgb, alpha, pos, yaw, size, roll=0.0):
    return _spec(type_, ns, i, rgb, alpha, pos=pos, quat=_quat(yaw, roll), scale=size)


def _text(ns, i, pos, size, text, rgb=WHITE):
    return _spec("text", ns, i, rgb, pos=pos, scale=(0.0, 0.0, size), text=text)


def _lines(type_, ns, i, rgb, alpha, pts, width, **kw):
    return _spec(type_, ns, i, rgb, alpha, points=[(float(x), float(y), float(z)) for x, y, z in pts],
                 scale=(width, 0.0, 0.0), **kw)


def _poly(poly):
    """CARLA polyline -> (n, 2) ROS array of its finite points, or None when under two are left."""
    try:
        a = np.asarray(poly, float)
    except (TypeError, ValueError):
        return None
    if a.ndim != 2 or a.shape[1] < 2:
        return None
    a = a[:MAX_PATH_POINTS, :2]
    a = a[np.isfinite(a).all(1)]
    return np.stack([a[:, 0], -a[:, 1]], 1) if len(a) >= 2 else None


def path_ahead(h):
    """The planned path in the ROS frame with repeated points removed, or None."""
    a = _poly(h.get("path_ahead"))
    if a is None:
        return None
    a = a[np.r_[True, np.hypot(*np.diff(a, axis=0).T) > 1e-6]]
    return a if len(a) >= 2 else None


def _unit(v):
    n = np.hypot(v[..., 0], v[..., 1])[..., None]
    return v / np.maximum(n, 1e-9)


def _ego_ok(ego):
    return isinstance(ego, (list, tuple)) and len(ego) >= 4 and all(_num(v) for v in ego[:4])


def _delta(values):
    """Steering angle in the CARLA sign (> 0 = right); delta, else delta_cmd, else None."""
    d = values.get("delta") if _num(values.get("delta")) else values.get("delta_cmd")
    return float(d) if _num(d) else None


def ego_label(values):
    """'v, delta, a' above the ego, e.g. '4.67, 0.02, 0.10'; a missing value is '-'."""
    v = values if isinstance(values, dict) else {}
    return ", ".join(_fmt(x, ".2f") for x in (v.get("v"), _delta(v), v.get("a")))


# -- ego car -----------------------------------------------------------------------------------------------
def ego_specs(ego, values):
    """Lower body, glass cabin, roof, 4 wheels (front ones steered), 2 headlights, 2 tail lights, label."""
    if not _ego_ok(ego):
        return []
    values = values if isinstance(values, dict) else {}
    x, y, z, yaw = (float(v) for v in ego[:4])
    c, s = math.cos(yaw), math.sin(yaw)

    def at(fwd, left, up):
        return (x + fwd * c - left * s, y + fwd * s + left * c, z + up)
    delta = _delta(values)
    steer = -max(-STEER_MAX_RAD, min(STEER_MAX_RAD, delta or 0.0))      # CARLA right (+) is ROS yaw (-)
    braking = _on(values.get("aeb")) or (_num(values.get("a")) and values["a"] < BRAKE_A)
    out = [_solid("cube", "ego_body", 0, BODY_RGB, 1.0, at(0, 0, 0.62), yaw, (4.5, 1.9, 0.6)),
           _solid("cube", "ego_cabin", 0, GLASS_RGB, 0.9, at(-0.3, 0, 1.18), yaw, (2.4, 1.7, 0.55)),
           _solid("cube", "ego_cabin", 1, BODY_RGB, 1.0, at(-0.3, 0, 1.48), yaw, (1.9, 1.6, 0.06))]
    wheels = ((1.4, 0.85, steer), (1.4, -0.85, steer), (-1.4, 0.85, 0.0), (-1.4, -0.85, 0.0))
    for k, (fwd, left, st) in enumerate(wheels):
        out.append(_solid("cyl", "ego_wheel", k, (0.02, 0.02, 0.02), 1.0, at(fwd, left, WHEEL_RADIUS_M), yaw + st,
                          (2 * WHEEL_RADIUS_M, 2 * WHEEL_RADIUS_M, WHEEL_WIDTH_M), roll=math.pi / 2))
    for k, left in enumerate((0.65, -0.65)):
        out.append(_solid("cube", "ego_head", k, HEADLIGHT_RGB, 1.0, at(2.26, left, 0.7), yaw, (0.08, 0.35, 0.15)))
        out.append(_solid("cube", "ego_tail", k, TAIL_BRIGHT if braking else TAIL_DIM, 1.0,
                          at(-2.26, left, 0.7), yaw, (0.08, 0.35, 0.15)))
    out.append(_text("ego_txt", 0, (x, y, z + 2.6), 0.55, ego_label(values)))
    return out


# -- planning band, rings ----------------------------------------------------------------------------------
def ribbon_spec(ns, i, rgb, a, b, z, alpha=1.0, fade=None):
    """Triangle strip between the point rows a and b ((n, 2) ROS); fade (n,) gives per-vertex alpha."""
    tri = np.concatenate([np.stack([a[:-1], b[:-1], a[1:]], 1), np.stack([b[:-1], b[1:], a[1:]], 1)])
    sp = _spec("tris", ns, i, rgb, alpha, scale=(1.0, 1.0, 1.0),
               points=[(float(p), float(q), float(z)) for p, q in tri.reshape(-1, 2)])
    if fade is not None:
        f = np.concatenate([np.stack([fade[:-1], fade[:-1], fade[1:]], 1),
                            np.stack([fade[:-1], fade[1:], fade[1:]], 1)]).reshape(-1)
        sp["colors"] = [(*rgb, float(v)) for v in f]
    return sp


def _interp(a, s, ss):
    """Positions and unit tangents of the path a (arc length s) at the arc lengths ss."""
    t = _unit(np.gradient(a, axis=0))
    pos = np.stack([np.interp(ss, s, a[:, k]) for k in (0, 1)], 1)
    return pos, _unit(np.stack([np.interp(ss, s, t[:, k]) for k in (0, 1)], 1))


def _rings(ego):
    x, y, z, yaw = (float(v) for v in ego[:4])
    ang = np.linspace(0, 2 * math.pi, RING_SEGMENTS + 1)
    out = []
    for k, r in enumerate(RING_RADII_M):
        pts = [(x + r * math.cos(t), y + r * math.sin(t), z + 0.03) for t in ang]
        out.append(_lines("line", "ring", k, RING_COLOR, RING_ALPHA, pts, 0.03))
        out.append(_text("ring_txt", k, (x + r * math.sin(yaw), y - r * math.cos(yaw), z + 0.1), 0.6, f"{r:.0f} m",
                         RING_COLOR))
    return out


def _lerp_rgb(c0, c1, t):
    t = max(0.0, min(1.0, float(t)))
    return (c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t, c0[2] + (c1[2] - c0[2]) * t)


def forza_chevron_color(
    v_ego: float,
    kappa: float,
    dist_ahead: float,
    v_limit: float = 30.0,
    gap_ahead: float | None = None,
    a_lat_max: float = 2.5,
    a_brake: float = 3.0,
) -> tuple[float, float, float]:
    """Forza Motorsport 6 dynamic racing/braking line RGB color in [0, 1]."""
    v = max(0.0, float(v_ego)) if _num(v_ego) else 0.0
    k = abs(float(kappa)) if _num(kappa) else 0.0
    d = max(0.0, float(dist_ahead)) if _num(dist_ahead) else 0.0
    v_lim = float(v_limit) if _num(v_limit) and v_limit > 0.0 else 30.0
    a_lat = float(a_lat_max) if _num(a_lat_max) and a_lat_max > 0.0 else 2.5
    a_brk = float(a_brake) if _num(a_brake) and a_brake > 0.0 else 3.0

    v_curve = min(v_lim, math.sqrt(a_lat / max(k, 1e-4)))

    # Braking for lead obstacle: target speed drops toward 0 in/approaching obstacle stop zone
    if _num(gap_ahead):
        gap = max(0.0, float(gap_ahead))
        d_stop = (v * v) / (2.0 * a_brk)
        obs_red_start = max(0.0, gap - max(8.0, d_stop))
        if d >= obs_red_start:
            return FORZA_RED
        if d >= obs_red_start - 10.0 and v > 0.5:
            t = (d - (obs_red_start - 10.0)) / 10.0
            if t < 0.7:
                return _lerp_rgb(FORZA_GREEN, FORZA_YELLOW, min(1.0, t / 0.7))
            return _lerp_rgb(FORZA_YELLOW, FORZA_RED, (t - 0.7) / 0.3)

    d_brake = max(0.0, v * v - v_curve * v_curve) / (2.0 * a_brk)

    # Must brake: exceeding curve/limit speed or inside required braking distance
    if v > v_curve:
        if d <= d_brake:
            return FORZA_RED
        if d <= d_brake + 10.0:
            if v > v_curve * 1.5:
                return FORZA_RED
            return _lerp_rgb(FORZA_RED, FORZA_YELLOW, (d - d_brake) / 10.0)
        if v > v_curve * 1.15:
            return FORZA_RED
        return _lerp_rgb(FORZA_YELLOW, FORZA_RED, (v - v_curve) / (0.15 * v_curve))

    # Approaching safe cornering / speed limit (0.85 * v_curve < v <= v_curve)
    if v > 0.85 * v_curve:
        t = min(1.0, math.sqrt((v - 0.85 * v_curve) / (0.10 * v_curve)))
        return _lerp_rgb(FORZA_GREEN, FORZA_YELLOW, t)

    return FORZA_GREEN


def _path_curvature(a):
    """Unsigned 3-point Menger curvature |kappa| (1/m) at each vertex of an (n, 2) polyline."""
    n = len(a)
    k = np.zeros(n, float)
    if n < 3:
        return k
    v1, v2, v3 = a[1:-1] - a[:-2], a[2:] - a[1:-1], a[2:] - a[:-2]
    cross = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    denom = np.hypot(v1[:, 0], v1[:, 1]) * np.hypot(v2[:, 0], v2[:, 1]) * np.hypot(v3[:, 0], v3[:, 1])
    k[1:-1] = np.where(denom > 1e-12, 2.0 * cross / np.maximum(denom, 1e-12), 0.0)
    k[0], k[-1] = k[1], k[-2]
    return k


def plan_specs(h, ego, z):
    """Fading state-coloured band, Forza 6 dynamic centre line and chevrons every 5 m, ticks every 10 m, and rings."""
    out = _rings(ego) if _ego_ok(ego) else []
    a = path_ahead(h)
    if a is None:
        return out
    values = h.get("values") if isinstance(h.get("values"), dict) else {}
    rgb = STATE_COLOR.get(str(values.get("state")), RED)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(a, axis=0).T))]
    n = np.stack([-np.gradient(a[:, 1]), np.gradient(a[:, 0])], 1)
    n = _unit(n)
    fade = BAND_ALPHA_NEAR + (BAND_ALPHA_FAR - BAND_ALPHA_NEAR) * np.clip(s / BAND_RANGE_M, 0.0, 1.0)
    out.append(ribbon_spec("band", 0, rgb, a + BAND_HALF_M * n, a - BAND_HALF_M * n, z + 0.03, fade=fade))

    v_ego = float(values["v"]) if _num(values.get("v")) else 0.0
    v_limit = float(values["v_limit"]) if _num(values.get("v_limit")) and values["v_limit"] > 0 else 30.0
    gap_ahead = float(values["gap"]) if _num(values.get("gap")) and values["gap"] >= 0 else None
    sig = h.get("signal")
    if (
        isinstance(sig, dict)
        and str(sig.get("color", "")).upper() in ("RED", "YELLOW")
        and _num(sig.get("gap"))
        and sig["gap"] >= 0
    ):
        sig_gap = float(sig["gap"])
        gap_ahead = sig_gap if gap_ahead is None else min(gap_ahead, sig_gap)

    kappa_pts = _path_curvature(a)
    centre_rgbs = [forza_chevron_color(v_ego, float(k), float(d), v_limit=v_limit, gap_ahead=gap_ahead)
                   for k, d in zip(kappa_pts, s)]
    out.append(_lines("line", "plan_centre", 0, centre_rgbs[0], 0.9, [(p, q, z + 0.05) for p, q in a], 0.08,
                      colors=[(*c, 0.9) for c in centre_rgbs]))

    chev_s = np.arange(CHEVRON_STEP_M, s[-1], CHEVRON_STEP_M)
    pos, tan = _interp(a, s, chev_s)
    chev_k = np.interp(chev_s, s, kappa_pts) if len(chev_s) else np.empty(0)
    chev, chev_cols, chev_rgbs = [], [], []
    for d_i, k_i, p, t in zip(chev_s, chev_k, pos, tan):
        nl = np.array([-t[1], t[0]])
        tip, w1, w2 = p + 0.5 * t, p - 0.5 * t + 0.6 * nl, p - 0.5 * t - 0.6 * nl
        c = forza_chevron_color(v_ego, float(k_i), float(d_i), v_limit=v_limit, gap_ahead=gap_ahead)
        chev += [tip, w1, tip, w2]
        chev_cols += [(*c, 0.95)] * 4
        chev_rgbs.append(c)
    if chev:
        out.append(_lines("lines", "plan_chevron", 0, chev_rgbs[0], 0.95,
                          [(p, q, z + 0.06) for p, q in chev], 0.10, colors=chev_cols))
    ticks = np.arange(TICK_STEP_M, s[-1] + 1e-9, TICK_STEP_M)
    pos, tan = _interp(a, s, ticks)
    for k, (d, p, t) in enumerate(zip(ticks, pos, tan)):
        q = p + (BAND_HALF_M + 1.2) * np.array([-t[1], t[0]])       # left of the band
        out.append(_text("plan_tick", k, (q[0], q[1], z + 0.1), 0.6, f"{d:.0f} m"))
    return out


# -- AI obstacles ------------------------------------------------------------------------------------------
class ObjectTracker:
    """Velocity per object id by finite difference over the header time, smoothed with an EMA.

    Frame-agnostic: velocity is in the frame of the positions fed in. No velocity on the first sighting;
    an id unseen for TRACK_DROP_S is forgotten; t going backwards (playback restart) resets everything.
    """

    def __init__(self):
        self.t = None
        self.s = {}      # id -> [x, y, vx, vy, last_t]; vx is None until two sightings

    def update(self, t, pos):
        """pos {id: (x, y)} -> {id: (vx, vy) or None}."""
        if not _num(t):
            return {k: None for k in pos}
        if self.t is not None and t < self.t:
            self.s = {}
        self.t = t
        self.s = {k: v for k, v in self.s.items() if t - v[4] <= TRACK_DROP_S}
        out = {}
        for k, (x, y) in pos.items():
            old = self.s.get(k)
            vx = vy = None
            if old is not None:
                vx, vy = old[2], old[3]
                dt = t - old[4]
                if dt > 0:
                    rx, ry = (x - old[0]) / dt, (y - old[1]) / dt
                    vx, vy = (rx, ry) if vx is None else (TRACK_EMA * rx + (1 - TRACK_EMA) * vx,
                                                          TRACK_EMA * ry + (1 - TRACK_EMA) * vy)
            if old is None or t > old[4]:
                self.s[k] = [x, y, vx, vy, t]
            out[k] = None if vx is None else (vx, vy)
        return out


def cls_kind(cls):
    """VEHICLE, PEDESTRIAN, BICYCLE or UNKNOWN from a class text, case-insensitive."""
    s = cls.strip().lower().replace("_", ".").split(".")[0] if isinstance(cls, str) else ""
    return next((k for k, words in _KIND_WORDS.items() if s in words), "UNKNOWN")


def _clip(v, lo, hi, default):
    return float(v) if _num(v) and lo <= v <= hi else default


def _parse_objects(objs):
    """Well-formed, de-duplicated objects in the ROS frame."""
    out, seen = [], set()
    for idx, o in enumerate(objs if isinstance(objs, list) else ()):
        if not isinstance(o, dict) or not (_num(o.get("x")) and _num(o.get("y"))):
            continue
        if _num(o.get("id")):
            oid = int(o["id"])
            mid = oid % ID_MOD
            if mid in seen:
                continue
        else:
            import zlib
            raw_id = o.get("id")
            oid = zlib.crc32(repr(raw_id).encode()) if raw_id is not None else (ID_MOD + idx)
            mid = oid % ID_MOD
            while mid in seen and len(seen) < ID_MOD:
                mid = (mid + 1) % ID_MOD
            if mid in seen:
                continue
        seen.add(mid)
        kind = cls_kind(o.get("cls"))
        ln, wd = KIND_SIZE_M[kind]
        out.append(dict(mid=mid, oid=oid, kind=kind, x=float(o["x"]), y=-float(o["y"]),
                        length=_clip(o.get("length"), 0.1, 30.0, ln), width=_clip(o.get("width"), 0.1, 30.0, wd),
                        yaw=-float(o["yaw"]) if _num(o.get("yaw")) else None))
    return out


def _lateral(path, pts):
    """Distance of each point (m, 2) to the polyline and the unit tangent of its nearest segment."""
    a, ab = path[:-1], np.diff(path, axis=0)
    rel = pts[:, None, :] - a[None]
    u = np.clip((rel * ab).sum(2) / np.maximum((ab ** 2).sum(1), 1e-9), 0.0, 1.0)
    d = np.hypot(*(rel - u[..., None] * ab).transpose(2, 0, 1))
    k = d.argmin(1)
    return d[np.arange(len(pts)), k], _unit(ab)[k]


def _find_cipv(objs, ego, path):
    """Nearest object ahead of the ego whose centre is within CIPV_LATERAL_M of the path, with the path tangent."""
    if path is None or not objs:
        return None
    pts = np.array([(o["x"], o["y"]) for o in objs])
    lat, tan = _lateral(path, pts)
    ahead = (pts[:, 0] - ego[0]) * math.cos(ego[3]) + (pts[:, 1] - ego[1]) * math.sin(ego[3]) > 0
    ok = [i for i in range(len(objs)) if ahead[i] and lat[i] <= CIPV_LATERAL_M]
    if not ok:
        return None
    i = min(ok, key=lambda j: objs[j]["d"])
    return dict(objs[i], tangent=(float(tan[i][0]), float(tan[i][1])))


def _object_specs(o, vel, is_cipv, z):
    """Footprint, wireframe, heading arrow, label and (when moving) the constant-velocity prediction."""
    mid, kind, x, y = o["mid"], o["kind"], o["x"], o["y"]
    rgb = _rgb(CIPV_COLOR if is_cipv else KIND_COLOR[kind])
    speed = math.hypot(*vel) if vel else None
    yaw = o["yaw"] if o["yaw"] is not None else (math.atan2(vel[1], vel[0]) if speed and speed > PRED_MIN_V else 0.0)
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw, hh = o["length"] / 2, o["width"] / 2, KIND_HEIGHT_M[kind]
    cor = [(x + a * c - b * s, y + a * s + b * c) for a, b in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))]
    foot = _spec("tris", "ai_foot", mid, rgb, FOOT_ALPHA, scale=(1.0, 1.0, 1.0),
                 points=[(*cor[i], z + 0.03) for i in (0, 1, 2, 0, 2, 3)])
    edges = [(i, (i + 1) % 4) for i in range(4)]
    wire = []
    for i, j in edges:
        wire += [(*cor[i], z), (*cor[j], z), (*cor[i], z + hh), (*cor[j], z + hh), (*cor[i], z), (*cor[i], z + hh)]
    d = o["d"]
    line2 = f"{_fmt(speed)} m/s · {_fmt(d)} m"
    label = f"{kind} #{o['oid']}" + (" · CIPV" if is_cipv else "")
    out = [foot, _lines("lines", "ai_box", mid, rgb, OBJ_ALPHA, wire, 0.05),
           _solid("arrow", "ai_arrow", mid, rgb, OBJ_ALPHA, (x, y, z + hh / 2), yaw, (o["length"], 0.15, 0.2)),
           _text("ai_label", mid, (x, y, z + hh + 0.8), 0.6, f"{label}\n{line2}", rgb)]
    if speed is not None and speed > PRED_MIN_V:
        steps = np.arange(0.0, PRED_HORIZON_S + 1e-9, PRED_STEP_S)
        pts = [(x + vel[0] * t, y + vel[1] * t, z + 0.1) for t in steps]
        out.append(_lines("line", "ai_pred", mid, rgb, PRED_ALPHA, pts, 0.06))
        out.append(_spec("points", "ai_pred_pt", mid, rgb, PRED_ALPHA, scale=(0.2, 0.2, 0.0),
                         points=pts))
    return out


def ai_specs(h, ego, tracker):
    """(specs, cipv): AI objects, or the NO DATA text near the ego when the AI is off or absent."""
    if not _ego_ok(ego):
        return [], None
    z = float(ego[2])
    objs = h.get("ai_objects")
    perc = h.get("ai_perception")
    if not isinstance(objs, list) or (isinstance(perc, dict) and perc.get("backend") == "off"):
        c, s = math.cos(ego[3]), math.sin(ego[3])
        # Side banner cleanly right of the lane (ego-local fwd=12.0, left=-7.5, up=3.2) so it never overlaps HUD text
        pos = (ego[0] + 12.0 * c + 7.5 * s, ego[1] + 12.0 * s - 7.5 * c, z + 3.2)
        return [_text("ai_status", 0, pos, 0.65, NO_AI_TEXT, (1.0, 0.45, 0.4))], None
    objs = _parse_objects(objs)
    for o in objs:
        o["d"] = math.hypot(o["x"] - ego[0], o["y"] - ego[1])
    objs = sorted(objs, key=lambda o: o["d"])[:MAX_OBJECTS]
    vel = tracker.update(h.get("t"), {o["mid"]: (o["x"], o["y"]) for o in objs}) if tracker else {}
    cipv = _find_cipv(objs, ego, path_ahead(h))
    out = []
    for o in objs:
        out += _object_specs(o, vel.get(o["mid"]), cipv is not None and o["mid"] == cipv["mid"], z)
    return out, cipv


# -- decision fences, traffic ------------------------------------------------------------------------------
def _fence(i, kind, centre, along, z, text):
    """A translucent wall across the lane at centre (x, y), its width along the unit vector `along`."""
    rgb = _rgb(FENCE_COLOR[kind])
    x, y = float(centre[0]), float(centre[1])
    yaw = math.atan2(along[1], along[0]) - math.pi / 2
    hw = FENCE_WIDTH_M / 2
    gnd = [(x - hw * along[0], y - hw * along[1], z + 0.05), (x + hw * along[0], y + hw * along[1], z + 0.05)]
    return [_solid("cube", "fence", i, rgb, FENCE_ALPHA, (x, y, z + FENCE_HEIGHT_M / 2), yaw,
                   (0.05, FENCE_WIDTH_M, FENCE_HEIGHT_M)),
            _lines("line", "fence_line", i, rgb, 1.0, gnd, 0.12),
            _text("fence_txt", i, (x, y, z + FENCE_HEIGHT_M + 0.4), 0.7, text, rgb)]


def cipv_fence_specs(h, ego, cipv):
    """STOP at the CIPV rear on AEB, else FOLLOW at the CIPV rear. Nothing without a CIPV."""
    if cipv is None or not _ego_ok(ego):
        return []
    values = h.get("values") if isinstance(h.get("values"), dict) else {}
    t = cipv["tangent"]
    rear = (cipv["x"] - cipv["length"] / 2 * t[0], cipv["y"] - cipv["length"] / 2 * t[1])
    along = (-t[1], t[0])
    if _on(values.get("aeb")):
        return _fence(0, "STOP", rear, along, float(ego[2]), f"STOP · AEB {_fmt(cipv['d'])} m")
    gap = values.get("gap") if _num(values.get("gap")) else cipv["d"]
    return _fence(1, "FOLLOW", rear, along, float(ego[2]), f"FOLLOW {_fmt(gap)} m")


def _stop_line(h):
    sig = h.get("signal")
    a = _poly(sig.get("stop_line")) if isinstance(sig, dict) else None
    return None if a is None or np.hypot(*(a[1] - a[0])) < 1e-6 else a[:2]


def signal_specs(h, ego):
    """Stop line coloured by the light, a pole with a three-lamp head facing the ego, and the STOP fence
    on RED or YELLOW."""
    line = _stop_line(h)
    if line is None or not _ego_ok(ego):
        return []
    z = float(ego[2])
    color = str(h["signal"].get("color", "")).upper()
    (x0, y0), (x1, y1) = line
    d = _unit(np.array([x1 - x0, y1 - y0]))
    out = [_lines("line", "stop", 0, LIGHT_COLOR.get(color, (0.6, 0.6, 0.6)), 1.0,
                  [(x0, y0, z + 0.08), (x1, y1, z + 0.08)], 0.5)]
    base = np.array([x1, y1]) + d              # one metre outside the lane, at the line's far end
    face = math.atan2(ego[1] - base[1], ego[0] - base[0])
    fx, fy = math.cos(face), math.sin(face)

    def at(up, lift=0.0):
        return (base[0] + lift * fx, base[1] + lift * fy, z + up)
    out += [_solid("cyl", "signal", 0, (0.3, 0.3, 0.33), 1.0, at(2.25), face, (0.15, 0.15, 4.5)),
            _solid("cube", "signal", 1, (0.08, 0.08, 0.09), 1.0, at(4.7), face, (0.4, 0.5, 1.5))]
    for k, name in enumerate(LIGHT_ORDER):
        out.append(_solid("sphere", "signal", 2 + k, LIGHT_COLOR[name] if name == color else OFF_LAMP, 1.0,
                          at(5.15 - 0.45 * k, 0.25), face, (0.35, 0.35, 0.35)))
    if color in ("RED", "YELLOW"):
        gap = h["signal"].get("gap")
        out += _fence(0, "STOP", (line[0] + line[1]) / 2, d, z, f"STOP · {color}" + (f" {gap:.1f} m" if _num(gap) else ""))
    return out


def sign_specs(h, z):
    """A red octagon above each header 'stop_signs' point."""
    out = []
    signs = h.get("stop_signs")
    for i, p in enumerate(signs if isinstance(signs, list) else ()):
        if isinstance(p, (list, tuple)) and len(p) >= 2 and _num(p[0]) and _num(p[1]):
            pts = [(p[0] + 0.5 * math.cos(a), -p[1], z + 2.5 + 0.5 * math.sin(a))
                   for a in (k * math.pi / 4 + math.pi / 8 for k in range(8))]
            out.append(_lines("line", "stop_sign", i, STOP_RED, 1.0, pts, 0.08, closed=True))
    return out


def truth_specs(h, z, enabled):
    """Thin grey outlines of simulator truth, only when enabled ('/truth (sim)')."""
    if not enabled:
        return []
    out = []
    actors = h.get("actors")
    for i, box in enumerate(actors if isinstance(actors, list) else ()):
        a = _poly(box)
        if a is not None and len(a) >= 3:
            out.append(_lines("line", "truth", i, TRUTH_GREY, 1.0, [(p, q, z) for p, q in a], 0.05, closed=True))
    return out


# -- lidar -------------------------------------------------------------------------------------------------
def height_rgb(h):
    """(n,3) uint8: cyan at the ground, green, yellow, red as points get higher (NaN: cyan)."""
    h = np.nan_to_num(np.asarray(h, float), nan=0.0)
    xs = [s[0] for s in HEIGHT_STOPS]
    return np.stack([np.interp(h, xs, [s[1][c] for s in HEIGHT_STOPS]) for c in range(3)], 1).round().astype(np.uint8)


def pack_rgb(rgb):
    """(n,3) uint8 -> (n,) float32 holding 0x00RRGGBB, the PointCloud2 'rgb' convention."""
    c = rgb.astype(np.uint32)
    return ((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).view(np.float32)
