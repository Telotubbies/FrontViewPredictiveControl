"""Dial gauges for the LiDAR HUD, drawn with Pillow only (no ROS), like panels.py.

draw_gauge returns a 220x180 RGB image: arc, needle, big value. The image carries
info["texts"] (as panels), info["center"], info["radius"] and info["needle"] (tip pixel, None when
the value is missing). A missing or non-finite value draws a dash and no needle.
"""
import math

from PIL import Image, ImageDraw

import panels

GAUGE_SIZE = (220, 180)
BG, ARC, ARC_VALUE, NEEDLE, TEXT, MUTED = ((30, 30, 30), (70, 74, 82), (60, 190, 210),
                                           (255, 255, 255), (235, 235, 235), (160, 168, 180))
START_DEG, SWEEP_DEG = 210.0, 240.0       # math angles, y up: 210 deg is lower left, mid is straight up
CENTER, RADIUS, ARC_WIDTH = (110, 118), 80, 8


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _point(frac, r):
    a = math.radians(START_DEG - SWEEP_DEG * frac)
    return CENTER[0] + r * math.cos(a), CENTER[1] - r * math.sin(a)


def draw_gauge(title, value, unit, lo, hi):
    im = Image.new("RGB", GAUGE_SIZE, BG)
    d = ImageDraw.Draw(im)
    im.info.update(texts=[], center=CENTER, radius=RADIUS, needle=None)
    cx, cy = CENTER
    box = (cx - RADIUS, cy - RADIUS, cx + RADIUS, cy + RADIUS)
    # PIL arcs run clockwise from 3 o'clock, with y down: math angle a is PIL angle -a
    d.arc(box, -START_DEG, -(START_DEG - SWEEP_DEG), fill=ARC, width=ARC_WIDTH)
    ok = _finite(value) and hi > lo
    if ok:
        frac = min(1.0, max(0.0, (value - lo) / (hi - lo)))
        if frac > 0:
            d.arc(box, -START_DEG, -(START_DEG - SWEEP_DEG * frac), fill=ARC_VALUE, width=ARC_WIDTH)
        tip = _point(frac, RADIUS)
        d.line((cx, cy, *tip), fill=NEEDLE, width=4)
        d.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=NEEDLE)
        im.info["needle"] = (round(tip[0]), round(tip[1]))
    for frac, v in ((0.0, lo), (1.0, hi)):
        x, y = _point(frac, RADIUS - 16)
        s = f"{v:g}"
        w = panels.font(12).getlength(s)
        d.text((x - w / 2, y - 6), s, fill=MUTED, font=panels.font(12))
        im.info["texts"].append((s, x - w / 2, y - 6, w, 12))
    _text(im, 8, 4, title, 16, TEXT, True)
    _text(im, cx, 134, f"{value:.2f}" if ok else "-", 28, TEXT, True, center=True)
    _text(im, cx, 162, unit, 14, MUTED, center=True)
    return im


def _text(im, x, y, s, size, fill, bold=False, center=False):
    f = panels.font(size, bold)
    s = panels.fit(s, f, GAUGE_SIZE[0] - 8)
    w = f.getlength(s)
    x0 = x - w / 2 if center else x
    ImageDraw.Draw(im).text((x0, y), s, fill=fill, font=f)
    im.info["texts"].append((s, x0, y, w, size))
