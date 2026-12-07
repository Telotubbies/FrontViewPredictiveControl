"""Command-center panels drawn with Pillow only (no ROS): HUD, rules, trends, table, events.

Each draw_* returns an RGB PIL image of a fixed size (matching its RViz dock) and records every text
it drew in `im.info["texts"]` as (text, x, y, width, size) so tests can check content and overflow.
A missing value shows "-"; a missing header key shows "no data". On-screen text is English.
Colour carries meaning (green normal, amber attention, red danger, blue information) and always comes
with a word or a shape. Thresholds shown are PROPOSED; the light colour is simulator truth.
"""
from __future__ import annotations

import functools
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import labels
except ImportError:
    from . import labels

HUD_SIZE, RULES_SIZE, EVENTS_SIZE = (730, 190), (480, 290), (480, 270)
GAME_SIZE = (260, 90)
ROUTE_MAP_SIZE = (440, 680)
STALE_S = 1.2            # PROPOSED: no message for this long shows NO SIGNAL
TABLE_HZ = 2.0           # the table has ~100 rows; redrawing it faster only burns CPU
STRAIGHT_RADIUS_M = 2000.0   # PROPOSED: a bend wider than this reads "straight"
CURVATURE_KEYS = frozenset(("kappa", "lane_kappa_m", "cam_kappa"))
TRENDS_SIZE, TABLE_SIZE = (640, 230), (640, 620)
HISTORY_S = 30.0
BG, SURFACE, GRID = (16, 18, 22), (28, 31, 38), (58, 63, 74)
TEXT, MUTED = (230, 232, 235), (160, 168, 180)
GREEN, AMBER, RED, BLUE = (76, 195, 138), (245, 181, 68), (255, 122, 114), (108, 149, 255)
DIM_LAMP = (48, 52, 60)
LEVEL = {"OK": (GREEN, "OK"), "WARN": (AMBER, "WARNING"), "VIOLATION": (RED, "VIOLATION"),
         "NA": (MUTED, "N/A"), "INFO": (BLUE, "INFO")}
STATE = {"ENGAGED": ("ADAS ON", "OK"), "STANDBY": ("ADAS READY", "INFO"),
         "DEGRADED": ("ADAS LIMITED", "WARN"), "MRM": ("TAKE OVER: STOPPING", "VIOLATION"),
         "SAFE_STOP": ("STOPPED: TAKE OVER", "VIOLATION"), "FAULT": ("ADAS FAULT", "VIOLATION")}
FONTS = {False: ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf", "arial.ttf"),
         True: ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf",
                "arialbd.ttf")}
TABLE_ROW_PX, TABLE_COL_PX = 19, 320
# internals and duplicates: still on the /adas/num and /adas/str topics, left off the screen table
HIDDEN_IN_TABLE = frozenset(("state_pre", "tr", "wall", "x", "y", "psi", "writes", "lane_ey_m",
                             "lane_epsi_m", "lane_kappa_m", "v_m", "r_m", "v_y_rear", "beh_lane", "beh_dir",
                             "cam_ms", "cam_kappa", "fcw", "lane_age", "s_est", "e_y_est", "v_y",
                             "acc_gap_short", "cam_ey", "cam_epsi", "loc_var_s", "driver_torque"))
LAMPS = (("RED", RED), ("YELLOW", AMBER), ("GREEN", GREEN))
ALERT_VALUES = {"ldw": ("WARN",), "aeb": ("PARTIAL", "FULL", "HOLD")}


@functools.lru_cache(maxsize=64)
def font(size, bold=False):
    for name in FONTS[bold]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def fit(s, f, maxw):
    """s cut with '...' so that it is at most maxw pixels wide."""
    s = str(s)
    if f.getlength(s) <= maxw:
        return s
    while s and f.getlength(s + "...") > maxw:
        s = s[:-1]
    return s + "..."


class _Canvas:
    def __init__(self, size):
        self.im = Image.new("RGB", size, BG)
        self.d = ImageDraw.Draw(self.im)
        self.im.info["texts"] = []

    def text(self, x, y, s, size=14, fill=TEXT, bold=False, maxw=None, right=False):
        """Draw s at x (or ending at x when right), clipped to maxw; returns the drawn width."""
        f = font(size, bold)
        room = maxw if maxw else (x if right else self.im.width - x) - 4
        s = fit(s, f, room)
        w = f.getlength(s)
        x0 = x - w if right else x
        self.d.text((x0, y), s, fill=fill, font=f)
        self.im.info["texts"].append((s, x0, y, w, size))
        return w

    def icon(self, level, cx, cy, r=10):
        """Shape per level so the colour is never alone: tick, triangle, diamond, ring, dash."""
        col, d = LEVEL.get(level, LEVEL["NA"])[0], self.d
        dark = BG
        if level == "OK":
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
            d.line((cx - r // 2, cy, cx - 1, cy + r // 2, cx + r // 2, cy - r // 2), fill=dark, width=3)
        elif level == "WARN":
            d.polygon((cx, cy - r, cx + r, cy + r, cx - r, cy + r), fill=col)
            d.line((cx, cy - 2, cx, cy + r // 3), fill=dark, width=3)
        elif level == "VIOLATION":
            d.polygon((cx, cy - r, cx + r, cy, cx, cy + r, cx - r, cy), fill=col)
            d.line((cx - 4, cy - 4, cx + 4, cy + 4), fill=dark, width=3)
            d.line((cx - 4, cy + 4, cx + 4, cy - 4), fill=dark, width=3)
        elif level == "INFO":
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=col, width=3)
            d.line((cx, cy - 1, cx, cy + r // 2), fill=col, width=3)
        else:
            d.line((cx - r // 2, cy, cx + r // 2, cy), fill=col, width=3)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _value(values, key, scale=1.0):
    """Finite number scaled, else None."""
    v = values.get(key)
    return v * scale if _num(v) else None


def _fmt_num(x):
    return f"{x:.0f}" if abs(x) >= 1000 else f"{x:.1f}" if abs(x) >= 100 else f"{x:.2f}"


def is_stale(last_rx, now, limit=STALE_S):
    """True when a message was received before but none for more than limit seconds."""
    return last_rx is not None and now - last_rx > limit


def rate_due(last, t, hz):
    """(due, new_last): due when t is >= 1/hz after last; always for no last, a bad t, or t gone back."""
    if not _num(t):
        return True, last
    if last is not None and 0 <= t - last < 1.0 / hz - 1e-9:
        return False, last
    return True, t


def safe_draw(draw, arg, size):
    """draw(arg), or a dash card of that size when drawing raises, so the frame is still published."""
    try:
        return draw(arg)
    except Exception:
        c = _Canvas(size)
        c.text(16, 16, "-", 28, MUTED)
        return c.im


def _curvature_text(k):
    if not _num(k):
        return "-"
    return "straight" if abs(k) * STRAIGHT_RADIUS_M < 1.0 else f"R {1.0 / abs(k):.0f} m"


def format_value(key, v):
    """Table text of one value: scaled number with unit, yes/no, text, or '-'."""
    if key in CURVATURE_KEYS and isinstance(v, (int, float)) and not isinstance(v, bool):
        return _curvature_text(v)
    _, _, unit, scale = labels.LABELS.get(key, ("", "", "", 1.0))
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        if not math.isfinite(v):
            return "-"
        text = str(v) if isinstance(v, int) and scale == 1.0 else _fmt_num(v * scale)
        return f"{text} {unit}".strip()
    return "-" if v in (None, "") else str(v)


def _wrap(s, f, maxw, lines):
    words, out, cur = str(s).split(), [], ""
    for w in words:
        if f.getlength((cur + " " + w).strip()) <= maxw or not cur:
            cur = (cur + " " + w).strip()
        else:
            out.append(cur)
            cur = w
    out.append(cur)
    return [fit(x, f, maxw) for x in out[:lines]]


# -- HUD -----------------------------------------------------------------------------------------
def _light_info(header):
    """(colour name, detail, stopping) or None when the stream carries no light information."""
    values = header.get("values") or {}
    if "signal" in header:
        sig = header["signal"]
        if not sig:
            return "NONE", "No light ahead", False
        gap, color = sig.get("gap"), str(sig.get("color", "UNKNOWN"))
    elif "sig_color" in values:
        gap, color = values.get("sig_gap"), str(values["sig_color"] or "NONE")
        if color == "NONE":
            return color, "No light ahead", False
    else:
        return None
    detail = f"Stop line {gap:.0f} m" if _num(gap) else "Stop line -"
    stop = values.get("sig_stop")      # a station (m) or a flag: stopping only while the light is not green
    return color, detail, (_num(stop) or stop is True) and color != "GREEN"


def _draw_limit(c, cx, cy, limit):
    c.d.ellipse((cx - 44, cy - 44, cx + 44, cy + 44), fill=TEXT)
    c.d.ellipse((cx - 36, cy - 36, cx + 36, cy + 36), fill=BG)
    f = font(36, True)
    s = "-" if limit is None else f"{limit:.0f}"
    c.text(cx - f.getlength(s) / 2, cy - 22, s, 36, TEXT, True)
    c.text(cx - font(14).getlength("LIMIT") / 2, cy + 50, "LIMIT", 14, MUTED)


def _draw_light(c, x, info):
    if info is None:
        c.text(x, 50, "Traffic light", 16, MUTED)
        c.text(x, 76, "no data", 18, MUTED)
        return
    color, detail, stopping = info
    for i, (name, rgb) in enumerate(LAMPS):
        cy = 24 + i * 40
        lit = color == name
        c.d.ellipse((x, cy - 15, x + 30, cy + 15), fill=rgb if lit else DIM_LAMP,
                    outline=TEXT if lit else GRID, width=2)
    c.text(x + 44, 30, color, 26, MUTED if color == "NONE" else TEXT, True, maxw=125)  # detail says why
    c.text(x + 44, 66, detail, 16, TEXT, maxw=125)
    if stopping:
        c.text(x + 44, 90, "STOPPING", 16, AMBER, True, maxw=125)


def draw_hud(header, stale=False):
    c = _Canvas(HUD_SIZE)
    if stale:
        c.icon("NA", 40, 95, 14)
        c.text(70, 70, "NO SIGNAL", 44, MUTED, True)
        c.text(72, 128, "no data from the car", 16, MUTED)
        return c.im
    values = header.get("values")
    if not isinstance(values, dict):
        c.text(16, 80, "no data", 28, MUTED)
        return c.im
    v = _value(values, "v", 3.6)
    c.text(12, 2, "-" if v is None else f"{v:.0f}", 84, TEXT, True, maxw=170)
    c.text(14, 100, "km/h", 20, MUTED)
    _draw_limit(c, 232, 62, _value(values, "v_limit", 3.6))
    _draw_light(c, 318, _light_info(header))
    word, level = STATE.get(str(values.get("state")), (str(values.get("state", "-")), "NA"))
    c.icon(level, 540, 26, 11)
    for i, line in enumerate(_wrap(word, font(20, True), 160, 2)):
        c.text(560, 14 + i * 26, line, 20, LEVEL[level][0], True, maxw=165)
    c.text(530, 70, f"State {values.get('state', '-')}", 14, MUTED, maxw=190)
    _draw_cluster(c, header.get("cluster"))
    return c.im


def _draw_cluster(c, messages):
    c.d.line((10, 134, HUD_SIZE[0] - 10, 134), fill=GRID, width=1)
    if not messages:
        c.text(16, 148, "Driver messages: no data" if messages is None else "No driver messages",
               16, MUTED)
        return
    for i, (text, rgb) in enumerate(messages[:3]):
        col = tuple(rgb)
        c.d.ellipse((16, 148 + i * 18 - 1, 26, 148 + i * 18 + 9), fill=col)
        c.text(36, 140 + i * 18, text, 16, col, True, maxw=HUD_SIZE[0] - 50)


# -- rules ---------------------------------------------------------------------------------------
def draw_rules(header):
    c = _Canvas(RULES_SIZE)
    c.text(14, 6, "DRIVING RULES", 18, TEXT, True)
    c.text(14, 30, "limits PROPOSED, light is simulator truth", 14, MUTED, maxw=450)
    rules = header.get("rules")
    if not rules:
        c.text(14, 110, "no data", 20, MUTED)
        return c.im
    for i, row in enumerate(list(rules)[:5]):
        rule, level, text = row if isinstance(row, (list, tuple)) and len(row) == 3 else ("-", "NA", "-")
        y = 56 + i * 46
        level = level if level in LEVEL else "NA"
        col, word = LEVEL[level]
        c.d.rectangle((6, y - 2, RULES_SIZE[0] - 6, y + 42), fill=SURFACE)
        c.icon(level, 24, y + 20, 10)
        c.text(46, y, rule, 18, TEXT, True, maxw=250)
        c.text(RULES_SIZE[0] - 14, y + 2, word, 16, col, True, right=True)
        c.text(46, y + 22, text, 16, MUTED if level == "NA" else TEXT, maxw=RULES_SIZE[0] - 60)
    return c.im


# -- trends --------------------------------------------------------------------------------------
def _window(history):
    ts = [r.get("t") for r in history if _num(r.get("t"))]
    return (max(ts) - HISTORY_S, max(ts)) if ts else (0.0, HISTORY_S)


def _series(history, key, scale, t0):
    return [(r["t"], _value(r, key, scale)) for r in history if _num(r.get("t")) and r["t"] >= t0]


def _dashed(d, p, q, fill):
    n = max(1, int(math.dist(p, q) // 8))
    for i in range(0, n, 2):
        a, b = i / n, min(1.0, (i + 1) / n)
        d.line((p[0] + (q[0] - p[0]) * a, p[1], p[0] + (q[0] - p[0]) * b, q[1]), fill=fill, width=1)


def _plot(c, box, title, pts, win, refs, floor):
    x0, y0, w, h = box
    c.text(x0 + 6, y0 + 4, title, 14, MUTED, maxw=w - 100)
    vals = [v for _, v in pts if v is not None]
    if not vals:
        c.text(x0 + w // 2 - 30, y0 + h // 2, "no data", 16, MUTED)
        return
    lo = min(vals + [r[0] for r in refs] + [floor[0]])
    hi = max(vals + [r[0] for r in refs] + [floor[1]])
    px0, px1, py0, py1 = x0 + 48, x0 + w - 8, y0 + 30, y0 + h - 10
    ymap = lambda v: py1 - (v - lo) / ((hi - lo) or 1.0) * (py1 - py0)  # noqa: E731
    xmap = lambda t: px0 + (t - win[0]) / (win[1] - win[0] or 1.0) * (px1 - px0)  # noqa: E731
    for v in (lo, hi):
        c.d.line((px0, ymap(v), px1, ymap(v)), fill=GRID, width=1)
        c.text(px0 - 4, ymap(v) - 8, f"{v:.1f}" if hi - lo < 20 else f"{v:.0f}", 14, MUTED, right=True)
    for v, label, col in refs:
        _dashed(c.d, (px0, ymap(v)), (px1, ymap(v)), col)
        c.text(px1 - 2, ymap(v) + 1, label, 14, col, right=True)
    run = []
    for t, v in pts + [(0, None)]:
        if v is None:
            if len(run) > 1:
                c.d.line(run, fill=BLUE, width=2)
            run = []
        else:
            run.append((xmap(t), ymap(v)))
    last = next(((t, v) for t, v in reversed(pts) if v is not None), None)
    if last:
        c.d.ellipse((xmap(last[0]) - 3, ymap(last[1]) - 3, xmap(last[0]) + 3, ymap(last[1]) + 3), fill=BLUE)
        c.text(x0 + w - 6, y0 + 3, f"{last[1]:.1f}", 16, TEXT, True, right=True)


def draw_trends(history):
    c = _Canvas(TRENDS_SIZE)
    history = [r for r in (history or ()) if isinstance(r, dict)]
    win = _window(history)
    w, h = TRENDS_SIZE[0] // 2, TRENDS_SIZE[1] // 2
    lim = _series(history, "v_limit", 3.6, win[0])
    limit = [(max([v for _, v in lim if v is not None] or [0]), "limit", AMBER)]
    specs = (("Speed, km/h", "v", 3.6, limit if lim and limit[0][0] else [], (0.0, 10.0)),
             ("Offset from lane centre, m", "e_y", 1.0,
              [(0.4, "0.4", AMBER), (-0.4, "-0.4", AMBER)], (-0.5, 0.5)),
             ("Gap to vehicle ahead, m", "gap", 1.0, [], (0.0, 20.0)),
             ("Acceleration, m/s2", "a", 1.0, [], (-1.0, 1.0)))
    for i, (title, key, scale, refs, floor) in enumerate(specs):
        pts = [(t, None if v is not None and key == "gap" and v > 100 else v)
               for t, v in _series(history, key, scale, win[0])]
        _plot(c, ((i % 2) * w, (i // 2) * h, w, h), title, pts, win, refs, floor)
    c.d.line((w, 8, w, TRENDS_SIZE[1] - 8), fill=GRID)
    c.d.line((8, h, TRENDS_SIZE[0] - 8, h), fill=GRID)
    return c.im


# -- table ---------------------------------------------------------------------------------------
def table_lines(values):
    """[(is_header, text, value)] grouped by label group, then by LABELS order."""
    by_group = {g: [] for g in labels.GROUPS}
    for key in labels.LABELS:
        if key in values and key not in HIDDEN_IN_TABLE:
            by_group[labels.LABELS[key][0]].append((labels.LABELS[key][1], format_value(key, values[key]), key))
    for key, v in values.items():
        if key not in labels.LABELS and key not in HIDDEN_IN_TABLE and not isinstance(v, (list, dict, tuple)):
            by_group["SYSTEM"].append((str(key), format_value(key, v), key))
    out = []
    for g, rows in by_group.items():
        if rows:
            out.append((True, g, ""))
            out += [(False, label, (text, key)) for label, text, key in rows]
    return out


def draw_table(values):
    c = _Canvas(TABLE_SIZE)
    if not values:
        c.text(16, 20, "no data", 20, MUTED)
        return c.im
    per_col = (TABLE_SIZE[1] - 10) // TABLE_ROW_PX
    lines = table_lines(values)
    if len(lines) > 2 * per_col:
        lines = lines[:2 * per_col - 1] + [(True, f"+{len(lines) - 2 * per_col + 1} more", "")]
    return _fill_table(c, lines, per_col)


def _fill_table(c, lines, per_col):
    col = row = 0
    for is_header, label, val in lines:
        if is_header and row >= per_col - 1:
            col, row = col + 1, 0
        if col >= 2:
            break
        x, y = col * TABLE_COL_PX + 8, 6 + row * TABLE_ROW_PX
        if is_header:
            c.d.line((x, y + 20, x + TABLE_COL_PX - 22, y + 20), fill=GRID)
            c.text(x, y, label, 14, BLUE, True)
        else:
            text, key = val
            alert = text in ALERT_VALUES.get(key, ()) or (key in ("sig_ran_red", "collided") and text == "yes")
            c.text(x, y, label, 14, TEXT, maxw=212)
            c.text(x + TABLE_COL_PX - 14, y, text, 14, RED if alert else MUTED if text == "-" else TEXT,
                   True, right=True, maxw=96)
        row += 1
        if row >= per_col:
            col, row = col + 1, 0
    return c.im


# -- events --------------------------------------------------------------------------------------
_RED_WORDS, _AMBER_WORDS = ("violation", "AEB", "Collision"), ("Red light", "warning", "alert")


def event_level(e):
    """Stopping is normal driving, so 'Stopped' is information, not a violation."""
    return "VIOLATION" if any(w in e for w in _RED_WORDS) else "WARN" if any(w in e for w in _AMBER_WORDS) else "INFO"


def draw_game(header):
    """Small 'Game' table for the left column: simulation time and frame number."""
    c = _Canvas(GAME_SIZE)
    c.text(10, 4, "Game", 18, TEXT, True)
    t, seq = header.get("t"), header.get("seq")
    for i, (label, val) in enumerate((("Time", f"{t:.1f} s" if _num(t) else "-"),
                                      ("Frame", str(seq) if isinstance(seq, int) else "-"))):
        c.text(10, 30 + i * 24, label, 16, MUTED)
        c.text(GAME_SIZE[0] - 10, 30 + i * 24, val, 16, TEXT, True, right=True)
    return c.im


def draw_events(events):
    c = _Canvas(EVENTS_SIZE)
    c.text(14, 6, "EVENTS", 18, TEXT, True)
    if not events:
        c.text(14, 44, "no events yet", 16, MUTED)
        return c.im
    rows = (EVENTS_SIZE[1] - 40) // 22
    for i, e in enumerate(list(events)[:rows]):
        level = event_level(e)
        y = 38 + i * 22
        c.icon(level, 22, y + 10, 7)
        c.text(40, y, e, 15, TEXT, maxw=EVENTS_SIZE[0] - 50)
    return c.im


def event_step(prev, header):
    """Events between two headers, each starting with the time. No previous header: nothing."""
    if not isinstance(prev, dict):
        return []
    old, new = prev.get("values") or {}, header.get("values") or {}
    t = header.get("t", new.get("t"))
    stamp = f"{t:.1f} s  " if _num(t) else "?  "
    out = []

    def changed(key, now_ok):
        return key in old and key in new and now_ok(new[key]) and not now_ok(old[key])

    if "state" in old and "state" in new and old["state"] != new["state"]:
        out.append(f"State {old['state']} -> {new['state']}")
    if changed("aeb", lambda x: x in ("PARTIAL", "FULL")):
        out.append(f"AEB braking ({new['aeb']})")
    out += _light_events(prev, header)
    if "v" in old and "v" in new and _num(old["v"]) and _num(new["v"]) and old["v"] >= 0.1 > new["v"]:
        out.append("Stopped")
    old_rules = {r[0]: r[1] for r in prev.get("rules") or ()}
    out += [f"Rule violation: {r[0]} ({r[2]})" for r in header.get("rules") or ()
            if r[1] == "VIOLATION" and old_rules.get(r[0]) != "VIOLATION"]
    if changed("fcw_on", bool):
        out.append("Collision warning")
    if changed("ldw", lambda x: x == "WARN"):
        out.append("Lane departure warning")
    if changed("hmi_level", lambda x: x not in ("NONE", "", None)):
        out.append(f"Driver alert: {new['hmi_level']}")
    return [stamp + e for e in out]


def _light_events(prev, header):
    was = (prev.get("signal") or {}).get("color")
    sig = header.get("signal") or {}
    if sig.get("color") == "RED" and was != "RED":
        gap = sig.get("gap")
        return ["Red light seen" + (f", {gap:.0f} m ahead" if _num(gap) else "")]
    return []


# -- bird's-eye A -> B route map -----------------------------------------------------------------
_MAP_BG = (18, 22, 30)            # #12161E dark slate
_MAP_CARD = (24, 30, 41)          # #181E29 header / bottom HUD strip
_MAP_BORDER = (42, 51, 66)        # #2A3342 subtle divider
_MAP_GRID = (30, 37, 50)          # #1E2532 background grid
_MAP_CASING = (10, 13, 18)        # dark route outline for contrast
_MAP_DRIVEN = (78, 86, 102)       # dimmed grey for already-driven route
_MAP_GREEN = (56, 217, 130)       # Forza fast / straight
_MAP_YELLOW = (248, 198, 58)      # Forza moderate curve
_MAP_RED = (245, 78, 78)          # Forza sharp curve / braking zone
_MAP_START = (46, 204, 113)       # Point A bright green
_MAP_GOAL = (242, 88, 58)         # Point B bright red/orange
_MAP_CYAN = (0, 224, 255)         # live ego marker + progress accent
_MAP_TRACK = (36, 44, 58)         # progress bar trough


def _lerp_rgb(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * t)),
        int(round(c0[1] + (c1[1] - c0[1]) * t)),
        int(round(c0[2] + (c1[2] - c0[2]) * t)),
    )


def _risk_color(risk: float) -> tuple[int, int, int]:
    if risk <= 0.30:
        return _MAP_GREEN
    if risk <= 0.70:
        return _lerp_rgb(_MAP_GREEN, _MAP_YELLOW, (risk - 0.30) / 0.40)
    if risk <= 1.00:
        return _lerp_rgb(_MAP_YELLOW, _MAP_RED, (risk - 0.70) / 0.30)
    return _MAP_RED


def _clean_route_points(route_xy: list[tuple[float, float]] | np.ndarray | None) -> np.ndarray:
    if route_xy is None:
        return np.empty((0, 2), dtype=np.float64)
    try:
        arr = np.asarray(route_xy, dtype=np.float64)
    except (TypeError, ValueError):
        return np.empty((0, 2), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    pts = arr[:, :2]
    mask = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1])
    return pts[mask]


def _route_curvature_colors(
    pts: np.ndarray,
    arc_s: np.ndarray,
    v_ego: float,
) -> list[tuple[int, int, int]]:
    """Compute Forza-style curve speed risk RGB color for each segment of pts."""
    n = len(pts)
    kappa = np.zeros(n, dtype=np.float64)
    if n >= 3:
        for i in range(1, n - 1):
            j = i - 1
            while j > 0 and arc_s[i] - arc_s[j] < 4.0:
                j -= 1
            k = i + 1
            while k < n - 1 and arc_s[k] - arc_s[i] < 4.0:
                k += 1
            v1 = pts[i] - pts[j]
            v2 = pts[k] - pts[i]
            v3 = pts[k] - pts[j]
            d1 = float(math.hypot(v1[0], v1[1]))
            d2 = float(math.hypot(v2[0], v2[1]))
            d3 = float(math.hypot(v3[0], v3[1]))
            denom = d1 * d2 * d3
            if denom > 1e-6:
                cross = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
                kappa[i] = 2.0 * cross / denom
        kappa[0] = kappa[1]
        kappa[-1] = kappa[-2]
        smooth = kappa.copy()
        smooth[1:-1] = 0.25 * kappa[:-2] + 0.50 * kappa[1:-1] + 0.25 * kappa[2:]
        kappa = smooth

    v_pos = float(v_ego) if _num(v_ego) and v_ego > 0.0 else 0.0
    colors: list[tuple[int, int, int]] = []
    for i in range(n - 1):
        k_seg = float(max(kappa[i], kappa[i + 1]))
        risk = k_seg / 0.025
        if v_pos > 0.0:
            risk = max(risk, (v_pos * v_pos * k_seg) / 4.0)
        colors.append(_risk_color(risk))
    return colors


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    fnt: ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=fnt)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((cx - tw / 2.0 - bbox[0], cy - th / 2.0 - bbox[1]), text, fill=fill, font=fnt)


def _draw_map_grid(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int, step: int = 48) -> None:
    for gx in range(x0 + step, x1, step):
        draw.line((gx, y0, gx, y1), fill=_MAP_GRID, width=1)
    for gy in range(y0 + step, y1, step):
        draw.line((x0, gy, x1, gy), fill=_MAP_GRID, width=1)


def _draw_compass(draw: ImageDraw.ImageDraw, cx: int, cy: int, r: int = 16) -> None:
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=_MAP_CARD, outline=(62, 74, 96), width=2)
    draw.polygon([(cx, cy - r - 4), (cx - 4, cy - r + 4), (cx + 4, cy - r + 4)], fill=_MAP_RED)
    _draw_centered_text(draw, cx, cy + 1, "N", font(13, True), TEXT)


def _draw_endpoint_marker(
    draw: ImageDraw.ImageDraw,
    px: float,
    py: float,
    label: str,
    fill: tuple[int, int, int],
) -> None:
    r = 12
    draw.ellipse((px - r - 2, py - r - 2, px + r + 2, py + r + 2), fill=_MAP_CASING)
    draw.ellipse((px - r, py - r, px + r, py + r), fill=fill, outline=(245, 248, 252), width=2)
    _draw_centered_text(draw, px, py, label, font(13, True), (12, 16, 22))


def _draw_ego_marker(im: Image.Image, ex: float, ey: float, ego_yaw: float) -> Image.Image:
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse((ex - 20, ey - 20, ex + 20, ey + 20), fill=(0, 224, 255, 42))
    od.ellipse((ex - 13, ey - 13, ex + 13, ey + 13), fill=(0, 224, 255, 88))
    im = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(im)

    yaw = float(ego_yaw) if _num(ego_yaw) else 0.0
    # World +x -> right (+px), +y -> up (-py), so heading vector on screen is (cos(yaw), -sin(yaw)).
    fx, fy = math.cos(yaw), -math.sin(yaw)
    lx, ly = -fy, fx  # left perpendicular in screen coords
    poly = [
        (ex + 13.0 * fx, ey + 13.0 * fy),
        (ex - 9.0 * fx + 8.0 * lx, ey - 9.0 * fy + 8.0 * ly),
        (ex - 4.0 * fx, ey - 4.0 * fy),
        (ex - 9.0 * fx - 8.0 * lx, ey - 9.0 * fy - 8.0 * ly),
    ]
    draw.polygon(poly, fill=_MAP_CYAN, outline=(255, 255, 255))
    return im


def _draw_route_hud(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    hud_h: int,
    s_disp: float,
    len_disp: float,
    v_ego: float,
) -> None:
    y0 = height - hud_h
    draw.rectangle((0, y0, width, height), fill=_MAP_CARD)
    draw.line((0, y0, width, y0), fill=_MAP_BORDER, width=1)

    pct = max(0.0, min(1.0, s_disp / len_disp)) if len_disp > 1e-3 else 0.0
    bar_x0, bar_x1 = 16, max(40, width - 66)
    bar_y0, bar_y1 = y0 + 12, y0 + 24
    draw.rounded_rectangle((bar_x0, bar_y0, bar_x1, bar_y1), radius=5, fill=_MAP_TRACK)
    fill_w = int(round((bar_x1 - bar_x0) * pct))
    if fill_w >= 4:
        bar_col = _MAP_GREEN if pct >= 0.99 else _MAP_CYAN
        draw.rounded_rectangle((bar_x0, bar_y0, bar_x0 + fill_w, bar_y1), radius=5, fill=bar_col)
    pct_str = f"{pct * 100.0:.0f}%"
    f_pct = font(14, True)
    draw.text((width - 16 - f_pct.getlength(pct_str), y0 + 9), pct_str, fill=TEXT, font=f_pct)

    f_metric = font(14, False)
    f_speed = font(14, True)
    half_w = max(60, width // 2 - 20)
    dist_str = fit(f"Dist: {s_disp:.0f} / {len_disp:.0f} m", f_metric, half_w)
    v_kmh = (float(v_ego) * 3.6) if _num(v_ego) else 0.0
    speed_str = fit(f"Speed: {v_kmh:.1f} km/h", f_speed, half_w)
    draw.text((16, y0 + 35), dist_str, fill=TEXT, font=f_metric)
    draw.text((width - 16 - f_speed.getlength(speed_str), y0 + 35), speed_str, fill=_MAP_CYAN, font=f_speed)

    div_y = y0 + 62
    draw.line((16, div_y, width - 16, div_y), fill=_MAP_BORDER, width=1)

    legend_items = ((_MAP_GREEN, "Green=Go"), (_MAP_YELLOW, "Yellow=Coast"), (_MAP_RED, "Red=Brake"))
    f_leg = font(12, False)
    slot_w = (width - 32) / 3.0
    leg_y = y0 + 75
    for idx, (col, label) in enumerate(legend_items):
        text_w = f_leg.getlength(label)
        item_w = 14 + text_w
        ix = 16 + idx * slot_w + max(0.0, (slot_w - item_w) / 2.0)
        draw.ellipse((ix, leg_y + 2, ix + 9, leg_y + 11), fill=col)
        draw.text((ix + 14, leg_y), fit(label, f_leg, max(20, slot_w - 16)), fill=MUTED, font=f_leg)


def render_route_map(
    route_xy: list[tuple[float, float]] | np.ndarray,
    ego_xy: tuple[float, float] | None,
    ego_yaw: float = 0.0,
    v_ego: float = 0.0,
    s_progress: float = 0.0,
    route_len_m: float = 0.0,
    width: int = 440,
    height: int = 680,
) -> np.ndarray:
    """Render a Tesla/Forza Bird's-Eye A -> B navigation route map as an RGB uint8 array (H, W, 3)."""
    w, h = max(160, int(width)), max(220, int(height))
    header_h, hud_h = 44, 102
    im = Image.new("RGB", (w, h), _MAP_BG)
    draw = ImageDraw.Draw(im)

    # Map viewport grid
    _draw_map_grid(draw, 0, header_h, w, h - hud_h)

    # Header bar
    draw.rectangle((0, 0, w, header_h), fill=_MAP_CARD)
    draw.line((0, header_h, w, header_h), fill=_MAP_BORDER, width=1)
    f_hdr = font(16, True)
    draw.text((16, 12), fit("ROUTE MAP  A -> B", f_hdr, w - 32), fill=TEXT, font=f_hdr)

    # Compass N badge in top-right of map area
    _draw_compass(draw, w - 30, header_h + 28)

    pts = _clean_route_points(route_xy)
    ego_valid = (
        ego_xy is not None
        and len(ego_xy) >= 2
        and _num(ego_xy[0])
        and _num(ego_xy[1])
    )
    ego_pt = (float(ego_xy[0]), float(ego_xy[1])) if ego_valid else None

    if len(pts) < 2:
        # Graceful waiting placeholder
        cy = header_h + (h - header_h - hud_h) // 2
        box_w = min(w - 40, 300)
        bx0, bx1 = (w - box_w) // 2, (w + box_w) // 2
        draw.rounded_rectangle((bx0, cy - 26, bx1, cy + 26), radius=10, fill=_MAP_CARD, outline=_MAP_BORDER, width=2)
        _draw_centered_text(draw, w / 2.0, cy, fit("WAITING FOR ROUTE A -> B", font(14, True), box_w - 20),
                            font(14, True), MUTED)
        len_disp = float(route_len_m) if _num(route_len_m) and route_len_m > 0.0 else 0.0
        s_disp = float(s_progress) if _num(s_progress) and s_progress > 0.0 else 0.0
        _draw_route_hud(draw, w, h, hud_h, s_disp, len_disp, v_ego)
        return np.asarray(im, dtype=np.uint8)

    # Cumulative arc length along route
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_arc = float(arc_s[-1])
    len_disp = float(route_len_m) if _num(route_len_m) and route_len_m > 0.0 else total_arc

    # Find ego progress index along route
    ego_idx = 0
    if ego_pt is not None:
        d2 = (pts[:, 0] - ego_pt[0]) ** 2 + (pts[:, 1] - ego_pt[1]) ** 2
        ego_idx = int(np.argmin(d2))

    if _num(s_progress) and s_progress > 0.0:
        s_disp = float(s_progress)
    elif ego_pt is not None:
        s_disp = float(arc_s[ego_idx])
    else:
        s_disp = 0.0

    # Auto-fit entire route into map viewport with generous margin (extra top clearance for compass)
    pad_x, pad_top, pad_bot = 38, 56, 36
    vx0, vy0 = pad_x, header_h + pad_top
    vx1, vy1 = w - pad_x, h - hud_h - pad_bot
    avail_w = max(20.0, float(vx1 - vx0))
    avail_h = max(20.0, float(vy1 - vy0))

    xs, ys = pts[:, 0], pts[:, 1]
    min_x, max_x = float(np.min(xs)), float(np.max(xs))
    min_y, max_y = float(np.min(ys)), float(np.max(ys))
    span_x = max(max_x - min_x, 20.0)
    span_y = max(max_y - min_y, 20.0)
    scale = min(avail_w / span_x, avail_h / span_y)
    mid_x = 0.5 * (min_x + max_x)
    mid_y = 0.5 * (min_y + max_y)
    cx_view = 0.5 * (vx0 + vx1)
    cy_view = 0.5 * (vy0 + vy1)

    def to_screen(wx: float, wy: float) -> tuple[float, float]:
        return (cx_view + (wx - mid_x) * scale, cy_view - (wy - mid_y) * scale)

    screen_pts = [to_screen(float(p[0]), float(p[1])) for p in pts]

    # 1) Dark outer casing along full route for clean contrast
    draw.line(screen_pts, fill=_MAP_CASING, width=9, joint="curve")

    # 2) Dimmed already-driven portion behind ego_xy
    if ego_pt is not None and ego_idx > 0:
        driven_pts = screen_pts[: ego_idx + 1]
        if len(driven_pts) >= 2:
            draw.line(driven_pts, fill=_MAP_DRIVEN, width=4, joint="curve")

    # 3) Upcoming Forza 6 curve-risk colored segments
    seg_colors = _route_curvature_colors(pts, arc_s, v_ego)
    start_seg = ego_idx if ego_pt is not None else 0
    for i in range(start_seg, len(screen_pts) - 1):
        col = seg_colors[i]
        p0, p1 = screen_pts[i], screen_pts[i + 1]
        draw.line((p0, p1), fill=col, width=5)
        draw.ellipse((p1[0] - 2, p1[1] - 2, p1[0] + 2, p1[1] + 2), fill=col)

    # 4) Point A (Start) and Point B (Goal) markers
    _draw_endpoint_marker(draw, screen_pts[0][0], screen_pts[0][1], "A", _MAP_START)
    _draw_endpoint_marker(draw, screen_pts[-1][0], screen_pts[-1][1], "B", _MAP_GOAL)

    # 5) Live ego arrow with subtle cyan halo
    if ego_pt is not None:
        ex, ey = to_screen(ego_pt[0], ego_pt[1])
        ex = max(14.0, min(w - 14.0, ex))
        ey = max(header_h + 14.0, min(h - hud_h - 14.0, ey))
        im = _draw_ego_marker(im, ex, ey, ego_yaw)
        draw = ImageDraw.Draw(im)

    # 6) Bottom HUD strip
    _draw_route_hud(draw, w, h, hud_h, s_disp, len_disp, v_ego)
    return np.asarray(im, dtype=np.uint8)
