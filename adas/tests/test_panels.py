"""RViz command-center panels: label coverage, every panel on full/old/empty headers, no overflow."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros"))
import labels  # noqa: E402
import panels  # noqa: E402

TASK23_COLUMNS = ("sig_color", "sig_gap", "sig_id", "sig_stop", "sig_ran_red", "solid_left",
                  "solid_right", "cam_sig_color", "cam_sig_conf")
OLD_VALUES = {"t": 1.0, "state": "ENGAGED", "e_y": -0.03, "e_psi": 0.0, "v": 11.0,
              "v_target": math.nan, "v_limit": math.nan, "delta_cmd": 0.02, "a": 0.1,
              "aeb": "OFF", "ldw": "OFF", "tlc": math.inf, "gap": math.inf, "fcw_on": False,
              "loc_nis": 1.9, "reasons": ""}
FULL_VALUES = dict(OLD_VALUES, v_limit=13.9, gap=30.0, sig_color="RED", sig_gap=23.0, sig_id="727",
                   sig_stop=True, sig_ran_red=False, solid_left=False, solid_right=True,
                   cam_sig_color="RED", cam_sig_conf=0.9, e_y_ref=0.0, a_cmd=-1.0)
RULES = [["SPEED LIMIT", "OK", "40 / 50 km/h"], ["TRAFFIC LIGHT", "WARN", "RED, stop in 23 m"],
         ["FOLLOWING GAP", "VIOLATION", "0.6 s"], ["LANE KEEPING", "NA", "no lane data"],
         ["SOLID LINE", "OK", "0.4 m"]]
FULL = {"t": 12.3, "ego": [0, 0, 0, 0], "values": FULL_VALUES, "rules": RULES,
        "cluster": [["ADAS ON", [40, 190, 90]], ["LANE DEPARTURE", [255, 176, 0]]],
        "signal": {"color": "RED", "gap": 23.0, "id": "727", "cam_color": "RED",
                   "stop_line": [[20, -1.7], [20, 1.7]]},
        "objects": [{"id": 1, "box": [[0, 0]] * 4, "speed": 5.0, "lead": True, "vru": False}],
        "path_ahead": [[0, 0], [2, 0]]}
OLD = {"t": 1.0, "ego": [0, 0, 0, 0], "values": OLD_VALUES}
ONE = [(panels.draw_hud, FULL, OLD), (panels.draw_rules, FULL, OLD)]


def texts(im):
    return [t[0] for t in im.info["texts"]]


def test_labels_cover_every_log_column():
    from adas.carla_bridge.lane_eye import CAM_COLUMNS
    from adas.carla_bridge.run_carla import COLUMNS
    names = (set(COLUMNS) | set(CAM_COLUMNS) | set(TASK23_COLUMNS)) - {"actors", "lm_obs"}
    assert sorted(n for n in names if n not in labels.LABELS) == []
    for group, label, unit, scale in labels.LABELS.values():
        assert group in labels.GROUPS and label and scale > 0


@pytest.mark.parametrize("draw,full,old", ONE)
def test_header_panels_draw_for_full_old_and_empty(draw, full, old):
    for header in (full, old, {}):
        im = draw(header)
        assert im.mode == "RGB" and im.size == draw({}).size
    assert "no data" in texts(draw({}))


def test_table_events_trends_draw_for_full_old_and_empty():
    size = panels.draw_table(FULL_VALUES).size
    for values in (FULL_VALUES, OLD_VALUES, {}, None):
        assert panels.draw_table(values).size == size
    assert "no data" in texts(panels.draw_table({}))
    assert "no data" in texts(panels.draw_trends([]))
    hist = [dict(OLD_VALUES, t=i * 0.1, v=i * 0.2) for i in range(80)]
    assert panels.draw_trends(hist).size == panels.draw_trends([]).size
    assert panels.draw_events([]).size == panels.draw_events(["12.3 s  AEB braking"]).size
    assert any("no events" in t for t in texts(panels.draw_events([])))


def test_old_header_hud_shows_dash_and_no_data_for_missing_pieces():
    t = texts(panels.draw_hud(OLD))
    assert "-" in t                       # v_limit is NaN
    assert "no data" in t                 # no light information in an old stream
    assert "40" in t and "ENGAGED" in " ".join(t)


def test_text_sizes_speed_big_and_nothing_under_14px():
    hud = panels.draw_hud(FULL)
    speed = [s for s in hud.info["texts"] if s[0] == "40"]
    assert speed and speed[0][4] >= 64
    for draw, arg in ((panels.draw_hud, FULL), (panels.draw_rules, FULL),
                      (panels.draw_table, FULL_VALUES), (panels.draw_events, ["a"])):
        assert min(s[4] for s in draw(arg).info["texts"]) >= 14


def test_longest_label_and_value_stay_inside_the_image():
    longest = max((v[1] for v in labels.LABELS.values()), key=len)
    vals = dict(FULL_VALUES, state="X" * 80, reasons="Y" * 200)
    vals[next(k for k, v in labels.LABELS.items() if v[1] == longest)] = "Z" * 80
    rules = [["SPEED LIMIT", "WARN", "W" * 120]] * 5
    for im in (panels.draw_table(vals), panels.draw_rules(dict(FULL, rules=rules)),
               panels.draw_hud(dict(FULL, values=vals)),
               panels.draw_events(["12.3 s  " + "E" * 200] * 40)):
        for text, x, y, w, size in im.info["texts"]:
            assert 0 <= x and x + w <= im.width and y + size <= im.height + 2, (text[:20], x, w)


def test_fit_truncates_to_width():
    font = panels.font(14)
    s = panels.fit("A very long label indeed " * 5, font, 120)
    assert font.getlength(s) <= 120 and s.endswith("...")
    assert panels.fit("ok", font, 120) == "ok"


def test_event_step_reports_state_aeb_red_stop_violation_warning():
    a = {"t": 5.0, "values": dict(OLD_VALUES, v=5.0), "signal": None, "rules": RULES[:1]}
    b = {"t": 5.1, "values": dict(OLD_VALUES, state="MRM", aeb="FULL", v=0.0, fcw_on=True,
                                  ldw="WARN"),
         "signal": {"color": "RED", "gap": 20.0}, "rules": [["SPEED LIMIT", "VIOLATION", "x"]]}
    ev = " | ".join(panels.event_step(a, dict(b, values=dict(b["values"], state="MRM"))))
    for word in ("5.1 s", "ENGAGED", "MRM", "AEB", "Red light", "Stopped", "SPEED LIMIT",
                 "Collision warning", "Lane departure"):
        assert word in ev, (word, ev)
    assert panels.event_step(b, b) == []
    assert panels.event_step(None, {}) == []
    assert panels.event_step({}, OLD) == []   # old header: no crash, nothing invented


# -- V1 fixes -------------------------------------------------------------------------------------
def test_stale_hud():
    assert panels.is_stale(10.0, 11.3) and not panels.is_stale(10.0, 11.0)
    assert panels.is_stale(None, 11.0) is False       # nothing received yet is not "stale"
    im = panels.draw_hud(FULL, stale=True)
    assert "NO SIGNAL" in texts(im) and "40" not in texts(im)
    assert im.size == panels.draw_hud(FULL).size
    used = {c for _, c in im.getcolors(1 << 20)}      # grey state: no green, amber or red pixels
    assert not used & {panels.GREEN, panels.AMBER, panels.RED}


def test_bad_field_draws_dash():
    bad = dict(FULL, rules={"ldw": object()})
    im = panels.draw_rules(bad)
    assert im.size == panels.RULES_SIZE and "-" in texts(im)
    hud = panels.draw_hud(dict(FULL, values=dict(FULL_VALUES, v=object(), v_limit="x")))
    assert "-" in texts(hud)
    tbl = panels.draw_table(dict(FULL_VALUES, ldw=object()))
    assert tbl.size == panels.TABLE_SIZE
    calls = []
    out = panels.safe_draw(lambda h: calls.append(h) or 1 / 0, {}, panels.EVENTS_SIZE)
    assert out.size == panels.EVENTS_SIZE and calls


def test_stopped_is_info():
    assert panels.event_level("5.1 s  Stopped") == "INFO"
    assert panels.event_level("5.1 s  AEB braking (FULL)") == "VIOLATION"
    assert panels.event_level("5.1 s  Red light seen") == "WARN"


def test_curvature_as_radius():
    assert panels.format_value("kappa", 0.004) == "R 250 m"
    assert panels.format_value("kappa", -0.004) == "R 250 m"
    assert panels.format_value("kappa", 1e-4) == "straight"
    assert panels.format_value("kappa", math.nan) == "-"


def test_table_redraw_rate():
    last, n = None, 0
    for i in range(200):                      # 10 s at 20 Hz
        t = i * 0.05
        due, last2 = panels.rate_due(last, t, panels.TABLE_HZ)
        if due:
            n, last = n + 1, last2
    assert panels.TABLE_HZ <= 2.0 and n <= 2 * 10 + 1
    assert panels.rate_due(5.0, 1.0, 2.0)[0]          # time went back: due again
    assert panels.rate_due(None, math.nan, 2.0)[0]    # no usable t: always due


def test_game_table_and_ai_off_hud():
    im = panels.draw_game({"t": 12.34, "seq": 77})
    t = " ".join(texts(im))
    assert "Game" in t and "12.3" in t and "77" in t and im.size == panels.GAME_SIZE
    assert "-" in texts(panels.draw_game({}))


def test_stopping_only_for_finite_sig_stop_and_not_green():
    def stopping(color, stop):
        h = {"values": {"sig_color": color, "sig_gap": 80.0, "sig_stop": stop}}
        return panels._light_info(h)[2]
    assert stopping("GREEN", 80.0) is False
    assert stopping("RED", 80.0) is True and stopping("YELLOW", 80.0) is True
    assert stopping("RED", math.nan) is False and stopping("RED", None) is False


def _live_node_pure():
    """live_node imports rclpy at module level, so compile only its ROS-free helpers."""
    import ast
    src = (Path(__file__).resolve().parents[1] / "ros" / "live_node.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("band_tail_colors", "overlay_text")]
    ns = {"math": math, "STOP_RED": (1.0, 0.1, 0.1), "STOP_LEAD_M": 3.0}
    exec(compile(ast.Module(keep, []), "live_node_pure", "exec"), ns)
    return ns


def test_plan_band_red_tail_at_stop():
    f = _live_node_pure()["band_tail_colors"]
    green = (0.3, 0.76, 0.54, 0.5)
    dists = [float(d) for d in range(31)]
    out = f([green] * 31, dists, 20.0)
    assert all(c[:3] == (1.0, 0.1, 0.1) and c[3] == 0.5 for d, c in zip(dists, out) if d >= 17)
    assert all(c == green for d, c in zip(dists, out) if d < 17)
    assert f([green] * 31, dists, None) == [green] * 31


def test_overlay_texts():
    t = _live_node_pure()["overlay_text"]({"delta": math.radians(3.0), "v": 10.0, "v_limit": 13.9})
    assert "deg" in t and "km/h" in t and "limit" in t and "36.0" in t
    t = _live_node_pure()["overlay_text"]({})
    assert "deg" in t and "km/h" in t and "limit" in t
