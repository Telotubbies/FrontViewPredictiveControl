"""Dreamview-style 3D scene specs (pure Python, no ROS)."""
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros"))
import scene3d  # noqa: E402

EGO = (0.0, 0.0, 0.0, 0.0)                                   # ROS frame, facing +x
PATH = [[2.0 * i, 0.0] for i in range(31)]                   # CARLA frame, 60 m straight ahead


def _car(i, x, y, **kw):
    return dict({"id": i, "x": x, "y": y, "length": 4.0, "width": 1.8, "cls": "car"}, **kw)


def _ai(objs, **h):
    return scene3d.ai_specs(dict({"ai_objects": objs, "path_ahead": PATH, "t": 0.0}, **h), EGO, scene3d.ObjectTracker())


def _ns(specs, ns):
    return [s for s in specs if s["ns"] == ns]


def _yaw(q):
    return 2 * math.atan2(q[2], q[3])


def test_class_colours_are_case_insensitive():
    for cls in ("car", "TRUCK", "Bus", "vehicle", "motorcycle"):
        assert scene3d.cls_kind(cls) == "VEHICLE"
    assert [scene3d.cls_kind(c) for c in ("Person", "pedestrian", "Cyclist", "BIKE", "bicycle", "dog", None, 5)] == \
        ["PEDESTRIAN", "PEDESTRIAN", "BICYCLE", "BICYCLE", "BICYCLE", "UNKNOWN", "UNKNOWN", "UNKNOWN"]
    assert scene3d.KIND_COLOR == {"VEHICLE": 0x00FF3C, "PEDESTRIAN": 0xFFEA00, "BICYCLE": 0x00DCEB, "UNKNOWN": 0xA020F0}
    assert scene3d.CIPV_COLOR == 0xFF9966 and scene3d.FENCE_COLOR == {"STOP": 0xFF3030, "FOLLOW": 0x1AD061, "YIELD": 0xFF30F7}
    specs, _ = _ai([_car(1, 20, 5, cls="Person")])
    assert _ns(specs, "ai_box")[0]["rgb"] == scene3d._rgb(0xFFEA00)
    assert max(s["pos"][2] for s in _ns(specs, "ai_label")) > 1.8, "label above the 1.8 m pedestrian box"


def test_object_parts_and_label():
    specs, cipv = _ai([_car(7, 20, 0)])
    assert len(_ns(specs, "ai_box")[0]["points"]) == 24 and _ns(specs, "ai_foot")[0]["alpha"] == 0.25
    arrow = _ns(specs, "ai_arrow")[0]
    assert arrow["scale"][0] == 4.0 and cipv["mid"] == 7
    assert _ns(specs, "ai_label")[0]["text"] == "VEHICLE #7 \u00b7 CIPV\n- m/s \u00b7 20.0 m"
    assert _ns(specs, "ai_box")[0]["rgb"] == scene3d._rgb(0xFF9966)


def test_cipv_prefers_in_path_over_nearer_off_path():
    specs, cipv = _ai([_car(1, 10, 6), _car(2, 30, 0.5)])
    assert cipv["mid"] == 2
    colour = {s["id"]: s["rgb"] for s in _ns(specs, "ai_box")}
    assert colour[2] == scene3d._rgb(0xFF9966) and colour[1] == scene3d._rgb(0x00FF3C)


def test_cipv_none_when_nothing_ahead_or_in_path():
    assert _ai([_car(1, -10, 0)])[1] is None            # behind
    assert _ai([_car(2, 20, 5)])[1] is None             # off path
    assert _ai([_car(3, 20, 0)], path_ahead=None)[1] is None
    assert _ai([])[1] is None


def test_tracker_velocity_ema_prune_and_reset():
    tr = scene3d.ObjectTracker()
    assert tr.update(0.0, {1: (0.0, 0.0)}) == {1: None}
    assert tr.update(1.0, {1: (2.0, 0.0)}) == {1: (2.0, 0.0)}
    vx, _ = tr.update(2.0, {1: (6.0, 0.0)})[1]
    assert vx == 3.0                                    # 0.5 * 4 + 0.5 * 2
    assert tr.update(3.5, {1: (6.0, 0.0)}) == {1: None}  # unseen for over 1 s: forgotten
    assert tr.update(4.0, {1: (7.0, 0.0)})[1] == (2.0, 0.0)
    assert tr.update(0.0, {1: (0.0, 0.0)}) == {1: None}  # t went back: reset
    assert tr.update(None, {1: (0.0, 0.0)}) == {1: None}


def test_prediction_only_when_moving():
    tr = scene3d.ObjectTracker()
    h = {"ai_objects": [_car(1, 20, 0)], "path_ahead": PATH}
    scene3d.ai_specs(dict(h, t=0.0), EGO, tr)
    slow, _ = scene3d.ai_specs(dict(h, t=1.0, ai_objects=[_car(1, 20.3, 0)]), EGO, tr)
    assert not _ns(slow, "ai_pred") and "0.3 m/s" in _ns(slow, "ai_label")[0]["text"]
    tr = scene3d.ObjectTracker()
    scene3d.ai_specs(dict(h, t=0.0), EGO, tr)
    fast, _ = scene3d.ai_specs(dict(h, t=1.0, ai_objects=[_car(1, 22.0, 0)]), EGO, tr)
    pred = _ns(fast, "ai_pred")[0]
    assert len(pred["points"]) == 7 and pred["points"][-1][0] == 22.0 + 2.0 * 3.0 and pred["alpha"] == 0.6


def test_fences_stop_on_red_follow_with_cipv_stop_on_aeb():
    sig = {"color": "RED", "gap": 23.4, "stop_line": [[30, -1.75], [30, 1.75]]}
    out = scene3d.signal_specs({"signal": sig}, EGO)
    assert _ns(out, "fence_txt")[0]["text"] == "STOP \u00b7 RED 23.4 m"
    wall = _ns(out, "fence")[0]
    assert wall["alpha"] == 0.35 and wall["scale"] == (0.05, 3.5, 1.5) and wall["rgb"] == scene3d._rgb(0xFF3030)
    assert not _ns(scene3d.signal_specs({"signal": dict(sig, color="GREEN")}, EGO), "fence")
    assert _ns(scene3d.signal_specs({"signal": dict(sig, color="yellow")}, EGO), "fence")
    _, cipv = _ai([_car(1, 20, 0)])
    follow = scene3d.cipv_fence_specs({"values": {"gap": 17.5}}, EGO, cipv)
    assert _ns(follow, "fence_txt")[0]["text"] == "FOLLOW 17.5 m" and _ns(follow, "fence")[0]["rgb"] == scene3d._rgb(0x1AD061)
    assert _ns(scene3d.cipv_fence_specs({"values": {}}, EGO, cipv), "fence_txt")[0]["text"] == "FOLLOW 20.0 m"
    stop = scene3d.cipv_fence_specs({"values": {"aeb": True}}, EGO, cipv)
    assert _ns(stop, "fence_txt")[0]["text"].startswith("STOP") and _ns(stop, "fence")[0]["rgb"] == scene3d._rgb(0xFF3030)
    assert abs(_ns(stop, "fence")[0]["pos"][0] - 18.0) < 1e-6, "at the CIPV rear"
    assert scene3d.cipv_fence_specs({}, EGO, None) == []


def test_front_wheels_yaw_against_carla_delta():
    wheels = {s["id"]: s for s in _ns(scene3d.ego_specs(EGO, {"delta": 0.2}), "ego_wheel")}
    assert len(wheels) == 4 and all(w["type"] == "cyl" and w["scale"] == (0.66, 0.66, 0.22) for w in wheels.values())
    assert _yaw(wheels[0]["quat"]) < 0 and _yaw(wheels[1]["quat"]) < 0                # CARLA right -> ROS negative
    assert abs(_yaw(wheels[2]["quat"])) < 1e-9 and abs(_yaw(wheels[3]["quat"])) < 1e-9
    left = _ns(scene3d.ego_specs(EGO, {"delta_cmd": -0.2}), "ego_wheel")[0]
    assert _yaw(left["quat"]) > 0


def test_tail_lights_bright_on_braking():
    def tails(values):
        return {s["rgb"] for s in _ns(scene3d.ego_specs(EGO, values), "ego_tail")}
    assert tails({"a": -2.0}) == tails({"aeb": 1}) == {scene3d.TAIL_BRIGHT}
    assert tails({"a": 0.0}) == tails({}) == tails({"a": float("nan"), "aeb": float("nan")}) == {scene3d.TAIL_DIM}
    assert len(_ns(scene3d.ego_specs(EGO, {}), "ego_head")) == 2


def test_band_alpha_fades_and_has_centre_chevrons_ticks_rings():
    specs = scene3d.plan_specs({"path_ahead": PATH, "values": {"state": "ENGAGED"}}, EGO, 0.0)
    band = _ns(specs, "band")[0]
    a = [c[3] for c in band["colors"]]
    assert abs(a[0] - 0.85) < 1e-9 and abs(min(a) - 0.25) < 1e-9 and len(a) == len(band["points"]) == 180
    assert max(abs(p[1]) for p in band["points"]) == 1.0                               # 2.0 m wide
    assert _ns(specs, "plan_centre") and len(_ns(specs, "plan_chevron")[0]["points"]) == 4 * 11
    assert [s["text"] for s in _ns(specs, "plan_tick")] == [f"{d} m" for d in range(10, 70, 10)][:6]
    assert [s["text"] for s in _ns(specs, "ring_txt")] == ["10 m", "20 m", "30 m", "40 m"]
    right = _ns(specs, "ring_txt")[0]["pos"]
    assert right[1] < 0, "ring labels on the right (ROS -y)"
    assert _ns(specs, "ring")[0]["alpha"] == 0.5


def test_malformed_input_never_raises():
    nan = float("nan")
    bad = [None, nan, "x", 5, [], [[1]], [[nan, nan]], [[0, 0]], {}, [None], [["a", "b"]], object()]
    tr = scene3d.ObjectTracker()
    for v in bad:
        h = {"path_ahead": v, "road": v, "ai_objects": v, "signal": v, "actors": v, "stop_signs": v,
             "values": v, "t": v, "ai_perception": v}
        scene3d.ego_specs(EGO, v)
        scene3d.ego_specs(v, v)
        scene3d.plan_specs(h, EGO, 0.0)
        scene3d.plan_specs(h, v, 0.0)
        specs, cipv = scene3d.ai_specs(h, EGO, tr)
        scene3d.ai_specs(h, v, tr)
        scene3d.cipv_fence_specs(h, EGO, cipv)
        scene3d.signal_specs(h, EGO)
        scene3d.sign_specs(h, 0.0)
        scene3d.truth_specs(h, 0.0, True)
        scene3d.ego_label(v)
    junk = [None, 3, "s", {"id": 1}, {"id": 2, "x": "a", "y": 1}, {"x": nan, "y": 0}, {"x": 1, "y": 2, "cls": 7, "length": "L",
            "yaw": nan, "id": "abc"}, _car(5, 20, 0)]
    specs, _ = scene3d.ai_specs({"ai_objects": junk, "path_ahead": [[0, 0], [nan, 1], [10, 0]]}, EGO, tr)
    assert len(_ns(specs, "ai_label")) == 2
    assert "nan" not in " ".join(s.get("text", "") for s in specs).lower()
    assert scene3d.ego_label({"v": nan}) == "-, -, -"
    assert scene3d.ego_label({"v": 4.67, "delta": 0.02, "a": 0.1}) == "4.67, 0.02, 0.10"


def test_no_ai_says_no_data_and_truth_only_when_asked():
    for h in ({}, {"ai_objects": None}, {"ai_objects": [], "ai_perception": {"backend": "off"}}):
        specs, cipv = scene3d.ai_specs(h, EGO, scene3d.ObjectTracker())
        assert [s["text"] for s in specs] == ["AI PERCEPTION: NO DATA"] and cipv is None
    assert scene3d.ai_specs({"ai_objects": []}, EGO, scene3d.ObjectTracker())[0] == []
    truth = {"actors": [[[0, 0], [4, 0], [4, 2], [0, 2]]]}
    assert scene3d.truth_specs(truth, 0.0, False) == []
    on = scene3d.truth_specs(truth, 0.0, True)
    assert len(on) == 1 and on[0]["closed"] and on[0]["rgb"][0] == on[0]["rgb"][1] and on[0]["points"][1] == (4.0, 0.0, 0.0)


def test_ids_unique_per_ns_and_object_cap():
    objs = [_car(i % 70, 5 + i, (i % 7) - 3) for i in range(150)] + [_car(3, 9, 9)]    # duplicates, over the cap
    h = {"ai_objects": objs, "path_ahead": PATH, "t": 0.0, "values": {"aeb": True},
         "signal": {"color": "RED", "gap": 5, "stop_line": [[30, -2], [30, 2]]}}
    ai, cipv = scene3d.ai_specs(h, EGO, scene3d.ObjectTracker())
    everything = (ai + scene3d.ego_specs(EGO, h["values"]) + scene3d.plan_specs(h, EGO, 0.0)
                  + scene3d.cipv_fence_specs(h, EGO, cipv) + scene3d.signal_specs(h, EGO))
    for part in (ai, scene3d.ego_specs(EGO, h["values"]), scene3d.plan_specs(h, EGO, 0.0), scene3d.signal_specs(h, EGO)):
        assert max(Counter((s["ns"], s["id"]) for s in part).values()) == 1
    assert len(_ns(ai, "ai_box")) == scene3d.MAX_OBJECTS == 64
    assert len(ai) <= 64 * 6 and len(everything) <= 64 * 6 + 60, len(everything)
    kept = {int(s["text"].split("#")[1].split()[0]) for s in _ns(ai, "ai_label")}
    assert len(kept) == 64                                                             # nearest 64 distinct ids


def test_lidar_height_colors_rainbow_cyan_to_red():
    c = scene3d.height_rgb(np.array([0.0, 1.0, 2.0, 5.0]))
    assert c.shape == (4, 3) and c.dtype == np.uint8
    assert tuple(c[0]) == (0, 255, 255) and tuple(c[1]) == (0, 255, 0)
    assert c[2][0] > 200 and c[2][1] > 200 and c[2][2] < 60 and tuple(c[3]) == (255, 0, 0)
    assert scene3d.pack_rgb(c).dtype == np.float32
