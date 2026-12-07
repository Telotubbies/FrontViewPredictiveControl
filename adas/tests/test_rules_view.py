import math

import pytest

from adas.hmi.rules_view import rules_status

KMH = 1 / 3.6
NAMES = ("SPEED LIMIT", "TRAFFIC LIGHT", "FOLLOWING GAP", "LANE KEEPING", "SOLID LINE")


def _lv(row):
    return {r.rule: r for r in rules_status(row)}


def test_empty_row_gives_five_na():
    got = rules_status({})
    assert tuple(r.rule for r in got) == NAMES and {r.level for r in got} == {"NA"}


@pytest.mark.parametrize("kmh,level", [(50.5, "OK"), (54, "WARN"), (56, "VIOLATION")])
def test_speed_limit_levels(kmh, level):
    r = _lv({"v": kmh * KMH, "v_limit": 50 * KMH})["SPEED LIMIT"]
    assert r.level == level and r.text.endswith("/ 50 km/h")


def test_speed_limit_nan_is_na():
    assert _lv({"v": 5.0, "v_limit": math.nan})["SPEED LIMIT"].level == "NA"


def test_light_levels_and_text():
    base = {"sig_color": "RED", "sig_gap": 23.0, "sig_stop": 100.0, "sig_ran_red": False,
            "v": 10.0}
    assert _lv({**base, "lon_src": "SIGNAL"})["TRAFFIC LIGHT"].level == "OK"
    r = _lv({**base, "lon_src": "ACC"})["TRAFFIC LIGHT"]
    assert r.level == "WARN" and r.text == "RED, stop in 23 m"
    assert _lv({**base, "sig_ran_red": True})["TRAFFIC LIGHT"].level == "VIOLATION"
    assert _lv({**base, "sig_color": "GREEN"})["TRAFFIC LIGHT"].level == "OK"
    assert _lv({"sig_color": ""})["TRAFFIC LIGHT"].level == "NA"


@pytest.mark.parametrize("gap,level", [(30.0, "OK"), (15.0, "WARN"), (8.0, "VIOLATION")])
def test_following_gap(gap, level):
    assert _lv({"gap": gap, "v": 10.0})["FOLLOWING GAP"].level == level


@pytest.mark.parametrize("row", [{"gap": math.nan, "v": 10}, {"gap": 120, "v": 10},
                                 {"gap": 5, "v": 0.5}])
def test_following_gap_na(row):
    assert _lv(row)["FOLLOWING GAP"].level == "NA"


@pytest.mark.parametrize("ey,level", [(0.3, "OK"), (-0.5, "WARN"), (0.9, "VIOLATION")])
def test_lane_keeping(ey, level):
    assert _lv({"e_y": ey + 1.0, "e_y_ref": 1.0})["LANE KEEPING"].level == level


def test_solid_line():
    row = {"e_y": 0.9, "e_y_ref": 0.0, "solid_right": True, "solid_left": False}
    assert _lv(row)["SOLID LINE"].level == "VIOLATION"          # 0.8 - 0.9 < 0
    assert _lv({**row, "e_y": 0.2})["SOLID LINE"].level == "OK"
    assert _lv({**row, "e_y": -0.9})["SOLID LINE"].level == "OK"  # left side is not solid
    assert _lv({"e_y": 0.0})["SOLID LINE"].level == "NA"


def test_light_ran_red_checked_before_unknown_colour():
    r = _lv({"sig_color": "", "sig_ran_red": True})["TRAFFIC LIGHT"]
    assert r.level == "VIOLATION"
    assert _lv({"sig_color": "", "ran_red_hold": True})["TRAFFIC LIGHT"].level == "VIOLATION"
    for falsy in (math.nan, "False", None, False):
        assert _lv({"sig_color": "", "sig_ran_red": falsy})["TRAFFIC LIGHT"].level == "NA"


def test_green_text_has_no_stop():
    r = _lv({"sig_color": "GREEN", "sig_gap": 30.0})["TRAFFIC LIGHT"]
    assert r.text == "GREEN, 30 m" and r.level == "OK"


def test_light_warns_only_when_decel_needed_is_high():
    base = {"sig_color": "RED", "lon_src": "ACC", "v": 10.0}
    assert _lv({**base, "sig_gap": 200.0})["TRAFFIC LIGHT"].level == "OK"   # 0.25 m/s^2
    assert _lv({**base, "sig_gap": 20.0})["TRAFFIC LIGHT"].level == "WARN"  # 2.5 m/s^2
    assert _lv({**base, "sig_gap": math.nan})["TRAFFIC LIGHT"].level == "WARN"


def test_solid_line_uses_occupied_lane_not_e_y_ref():
    # mid lane change: e_y_ref has moved to the next lane, the car is still in lane 0
    row = {"e_y": 0.9, "e_y_ref": 3.5, "solid_right": True, "solid_left": False}
    assert _lv(row)["SOLID LINE"].level == "VIOLATION"
    assert _lv({**row, "e_y": 0.2})["SOLID LINE"].level == "OK"


def test_solid_line_nan_relevant_side_is_na():
    row = {"e_y": 0.9, "e_y_ref": 0.0, "solid_right": math.nan, "solid_left": True}
    assert _lv(row)["SOLID LINE"].level == "NA"


def test_flag_accepts_numpy_bool_and_one_rejects_nan_none():
    import numpy as np
    from adas.hmi.rules_view import _flag
    assert all(_flag(x) for x in (np.True_, 1, 1.0, True, "true"))
    assert not any(_flag(x) for x in (np.False_, 0, float("nan"), None, "False"))
