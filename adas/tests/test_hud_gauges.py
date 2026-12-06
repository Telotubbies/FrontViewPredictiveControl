"""V5 HUD: dial gauges (pure Python, no ROS). The 3D marker specs are in test_scene3d."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros"))
import hud_gauges  # noqa: E402


def _px(im, p):
    return im.getpixel((int(round(p[0])), int(round(p[1]))))


def test_gauge_size_and_texts():
    im = hud_gauges.draw_gauge("Speed", 4.67, "m/s", 0.0, 40.0)
    assert im.size == hud_gauges.GAUGE_SIZE == (220, 180) and im.mode == "RGB"
    t = [x[0] for x in im.info["texts"]]
    assert "4.67" in t and "m/s" in t and "Speed" in t


def test_gauge_needle_at_mid_value():
    lo, hi = -4.0, 4.0
    im = hud_gauges.draw_gauge("Acceleration", (lo + hi) / 2, "m/s^2", lo, hi)
    cx, cy = im.info["center"]
    r = im.info["radius"]
    tip = (cx, cy - r + 4)                       # mid-scale points straight up, on the arc
    assert _px(im, tip) == hud_gauges.NEEDLE
    assert im.info["needle"] == (cx, cy - r)
    assert _px(im, (cx + 40, cy - r + 4)) != hud_gauges.NEEDLE


def test_gauge_needle_follows_value_and_clamps():
    lo_im = hud_gauges.draw_gauge("x", -99.0, "u", 0.0, 10.0)
    hi_im = hud_gauges.draw_gauge("x", 99.0, "u", 0.0, 10.0)
    assert lo_im.info["needle"][0] < lo_im.info["center"][0] < hi_im.info["needle"][0]
    assert lo_im.info["needle"] == hud_gauges.draw_gauge("x", 0.0, "u", 0.0, 10.0).info["needle"]


def test_gauge_nan_draws_dash():
    for bad in (math.nan, math.inf, None, "x", object()):
        im = hud_gauges.draw_gauge("Speed", bad, "m/s", 0.0, 40.0)
        assert "-" in [x[0] for x in im.info["texts"]]
        assert im.info["needle"] is None and im.size == hud_gauges.GAUGE_SIZE
