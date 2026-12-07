"""QA test suite for Forza 6 braking line, Bird's-Eye A -> B route map, 3D text separation, and RViz layout."""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from adas.road.path import Path as RoadPath
from adas.ros import fsd_scene, panels, scene3d
from adas.viz import live_link

REPO_ROOT = Path(__file__).resolve().parents[2]
ROS_DIR = REPO_ROOT / "adas" / "ros"


def _ns(specs: list[dict], ns: str) -> list[dict]:
    return [s for s in specs if s.get("ns") == ns]


def _load_live_node_stubbed(monkeypatch: pytest.MonkeyPatch):
    """Import adas/ros/live_node.py with minimal ROS 2 stubs so pure/layout helpers can be tested in venv."""

    class _DummyMsg:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    class _DummyNode:
        def __init__(self, *_a, **_kw):
            pass

    def _make_mod(name: str, attrs: dict) -> types.ModuleType:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        return m

    stubs = {
        "rclpy": _make_mod("rclpy", {}),
        "rclpy.node": _make_mod("rclpy.node", {"Node": _DummyNode}),
        "rclpy.qos": _make_mod("rclpy.qos", {"QoSProfile": lambda **_kw: None}),
        "geometry_msgs": _make_mod("geometry_msgs", {}),
        "geometry_msgs.msg": _make_mod(
            "geometry_msgs.msg", {"Point": _DummyMsg, "TransformStamped": _DummyMsg}
        ),
        "sensor_msgs": _make_mod("sensor_msgs", {}),
        "sensor_msgs.msg": _make_mod(
            "sensor_msgs.msg",
            {"Image": _DummyMsg, "PointCloud2": _DummyMsg, "PointField": _DummyMsg},
        ),
        "std_msgs": _make_mod("std_msgs", {}),
        "std_msgs.msg": _make_mod(
            "std_msgs.msg", {"ColorRGBA": _DummyMsg, "Float64": _DummyMsg, "String": _DummyMsg}
        ),
        "tf2_msgs": _make_mod("tf2_msgs", {}),
        "tf2_msgs.msg": _make_mod("tf2_msgs.msg", {"TFMessage": _DummyMsg}),
        "visualization_msgs": _make_mod("visualization_msgs", {}),
        "visualization_msgs.msg": _make_mod(
            "visualization_msgs.msg",
            {
                "Marker": type(
                    "Marker",
                    (_DummyMsg,),
                    {
                        "CUBE": 1,
                        "CYLINDER": 3,
                        "SPHERE": 2,
                        "ARROW": 0,
                        "TEXT_VIEW_FACING": 9,
                        "LINE_STRIP": 4,
                        "LINE_LIST": 5,
                        "TRIANGLE_LIST": 11,
                        "POINTS": 8,
                        "DELETE": 2,
                    },
                ),
                "MarkerArray": _DummyMsg,
            },
        ),
    }
    for mod_name, mod_obj in stubs.items():
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)
    monkeypatch.syspath_prepend(str(ROS_DIR))

    spec = importlib.util.spec_from_file_location("_live_node_qa", ROS_DIR / "live_node.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _s_bend_route(n: int = 80) -> list[tuple[float, float]]:
    xs = np.linspace(0.0, 140.0, n)
    ys = 18.0 * np.sin(xs / 22.0) + 6.0 * np.cos(xs / 14.0) - 6.0
    return [(float(x), float(y)) for x, y in zip(xs, ys)]


# 1. Forza 6 Dynamic Braking Line Physics Tests
def test_forza_chevron_color_straight_low_speed_is_green() -> None:
    col = scene3d.forza_chevron_color(v_ego=5.0, kappa=0.0, dist_ahead=15.0, v_limit=30.0)
    assert col == pytest.approx(scene3d.FORZA_GREEN)


def test_forza_chevron_color_approaching_curve_is_yellow_orange() -> None:
    # kappa = 0.02 -> v_curve = sqrt(2.5 / 0.02) = 11.180 m/s; 0.85 * v_curve < v_ego <= v_curve
    kappa = 0.02
    v_curve = math.sqrt(2.5 / kappa)
    col = scene3d.forza_chevron_color(
        v_ego=0.95 * v_curve, kappa=kappa, dist_ahead=10.0, v_limit=30.0
    )
    assert col != scene3d.FORZA_GREEN
    assert col != scene3d.FORZA_RED
    # Interpolated between FORZA_GREEN and FORZA_YELLOW
    assert col[0] > 0.5 and col[1] > 0.7 and col[2] < 0.3


def test_forza_chevron_color_overspeed_tight_curve_is_red() -> None:
    # Sharp curve: kappa = 0.08 -> v_curve = sqrt(2.5 / 0.08) = 5.59 m/s, approaching at 18 m/s
    col = scene3d.forza_chevron_color(v_ego=18.0, kappa=0.08, dist_ahead=10.0, v_limit=30.0)
    assert col == pytest.approx(scene3d.FORZA_RED)


def test_forza_chevron_color_lead_obstacle_in_braking_zone_is_red() -> None:
    # Obstacle at gap=22 m with v=14 m/s (d_stop ~ 32.7 m -> obs_red_start = 0.0)
    col_in_zone = scene3d.forza_chevron_color(
        v_ego=14.0, kappa=0.0, dist_ahead=18.0, v_limit=30.0, gap_ahead=22.0
    )
    assert col_in_zone == pytest.approx(scene3d.FORZA_RED)
    # Far upstream of a distant obstacle at low speed stays green
    col_clear = scene3d.forza_chevron_color(
        v_ego=5.0, kappa=0.0, dist_ahead=5.0, v_limit=30.0, gap_ahead=60.0
    )
    assert col_clear == pytest.approx(scene3d.FORZA_GREEN)


def test_forza_chevron_color_handles_nan_and_bad_inputs() -> None:
    col = scene3d.forza_chevron_color(
        v_ego=float("nan"), kappa=float("inf"), dist_ahead=-5.0, v_limit=-1.0
    )
    assert len(col) == 3 and all(0.0 <= c <= 1.0 for c in col)


def test_plan_specs_builds_colored_forza_chevrons_and_centerline() -> None:
    ego = (0.0, 0.0, 0.0, 0.0)
    straight = [[2.0 * i, 0.0] for i in range(25)]
    h_slow = {"path_ahead": straight, "values": {"v": 6.0, "v_limit": 30.0, "state": "ENGAGED"}}
    specs_slow = scene3d.plan_specs(h_slow, ego, 0.0)
    chev_slow = _ns(specs_slow, "plan_chevron")[0]
    centre_slow = _ns(specs_slow, "plan_centre")[0]
    assert chev_slow["rgb"] != scene3d.WHITE
    assert chev_slow["rgb"] == pytest.approx(scene3d.FORZA_GREEN)
    assert len(chev_slow["colors"]) == len(chev_slow["points"])
    assert len(centre_slow["colors"]) == len(centre_slow["points"])

    # Tight curved path at high speed -> Forza Red / Yellow chevrons
    s_bend = [[float(x), float(12.0 * math.sin(x / 10.0))] for x in np.linspace(0.0, 50.0, 40)]
    h_fast = {"path_ahead": s_bend, "values": {"v": 20.0, "v_limit": 30.0, "state": "ENGAGED"}}
    specs_fast = scene3d.plan_specs(h_fast, ego, 0.0)
    chev_fast = _ns(specs_fast, "plan_chevron")[0]
    centre_fast = _ns(specs_fast, "plan_centre")[0]
    chevron_rgbs = {tuple(round(c, 3) for c in col[:3]) for col in chev_fast["colors"]}
    centre_rgbs = {tuple(round(c, 3) for c in col[:3]) for col in centre_fast["colors"]}
    red_key = tuple(round(c, 3) for c in scene3d.FORZA_RED)
    assert red_key in chevron_rgbs
    assert red_key in centre_rgbs
    assert (1.0, 1.0, 1.0) not in chevron_rgbs


# 2. Bird's-Eye A -> B Route Map Tests
def test_render_route_map_s_bend_shape_dtype_and_preview(tmp_path: Path) -> None:
    route = _s_bend_route()
    ego_xy = route[28]
    dx = route[29][0] - route[28][0]
    dy = route[29][1] - route[28][1]
    ego_yaw = math.atan2(dy, dx)

    img = panels.render_route_map(
        route_xy=route,
        ego_xy=ego_xy,
        ego_yaw=ego_yaw,
        v_ego=16.5,
        s_progress=52.0,
        route_len_m=165.0,
        width=440,
        height=680,
    )
    assert isinstance(img, np.ndarray)
    assert img.shape == (680, 440, 3)
    assert img.dtype == np.uint8
    assert float(img.std()) > 5.0
    assert len(np.unique(img.reshape(-1, 3), axis=0)) > 20

    out_png = tmp_path / "birdeye_route_map_preview.png"
    Image.fromarray(img, mode="RGB").save(out_png)
    assert out_png.is_file() and out_png.stat().st_size > 1000


@pytest.mark.parametrize(
    "bad_route",
    [
        [],
        [(0.0, 0.0)],
        [(float("nan"), 0.0), (1.0, float("inf"))],
    ],
)
def test_render_route_map_handles_empty_or_invalid_routes(
    bad_route: list[tuple[float, float]],
) -> None:
    img = panels.render_route_map(bad_route, ego_xy=None, v_ego=0.0)
    assert isinstance(img, np.ndarray)
    assert img.shape == (680, 440, 3)
    assert img.dtype == np.uint8


# 3. 3D Text Anti-Overlap, Live Link AI Fix, & RViz Layout Tests
@pytest.mark.parametrize("yaw", [0.0, 0.65, math.pi / 2, -2.1])
def test_3d_text_markers_minimum_separation(monkeypatch: pytest.MonkeyPatch, yaw: float) -> None:
    live_node = _load_live_node_stubbed(monkeypatch)
    ego = (12.0, -4.5, 0.4, yaw)
    h = {
        "values": {"v": 12.5, "v_limit": 20.0, "delta": 0.08, "a": 0.2},
        "fsd": {"banner": {"state": "ENGAGED", "text": "FSD ENGAGED"}},
    }

    ai_out, _ = scene3d.ai_specs(h, ego, scene3d.ObjectTracker())
    no_ai = _ns(ai_out, "ai_status")
    assert len(no_ai) == 1 and no_ai[0]["text"] == scene3d.NO_AI_TEXT

    ego_out = scene3d.ego_specs(ego, h["values"])
    ego_txt = _ns(ego_out, "ego_txt")
    assert len(ego_txt) == 1

    fsd_out = fsd_scene.fsd_specs(h, ego)
    fsd_banner = _ns(fsd_out, "fsd_banner")
    assert len(fsd_banner) == 1

    sent: list[list[dict]] = []

    class _FakeNode:
        @staticmethod
        def _specs(specs, _now):
            return specs

        @staticmethod
        def _send(_name, specs):
            sent.append(specs)

    live_node.LiveNode._overlay(_FakeNode(), h, None, ego)
    assert len(sent) == 1 and len(sent[0]) == 2
    overlay_speed, overlay_steer = sent[0]

    positions = {
        "NO_AI_TEXT": np.array(no_ai[0]["pos"], float),
        "fsd_banner": np.array(fsd_banner[0]["pos"], float),
        "ego_txt": np.array(ego_txt[0]["pos"], float),
        "overlay_speed": np.array(overlay_speed["pos"], float),
        "overlay_steer": np.array(overlay_steer["pos"], float),
    }
    names = list(positions)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            dist = float(np.linalg.norm(positions[names[i]] - positions[names[j]]))
            assert dist >= 2.0, f"{names[i]} and {names[j]} too close ({dist:.2f} m < 2.0 m)"


def test_live_link_real_mode_populates_ai_objects_and_route_xy() -> None:
    path = RoadPath.from_curvature(lambda _s: 0.0, 60.0)
    row = {
        "t": 1.0,
        "s": 10.0,
        "e_y": 0.0,
        "v": 8.0,
        "v_limit": 15.0,
        "actors": [(42, 24.0, 0.2, 4.5, 1.9, 5.0)],
    }
    head = live_link.build_header(seq=0, row=row, ego=(10.0, 0.0, 0.0, 0.0), path=path, twin=None)
    assert head.get("ai_active") is True
    assert isinstance(head.get("ai_objects"), list) and len(head["ai_objects"]) == 1
    assert head["ai_objects"][0]["id"] == 42

    # scene3d must render real perceived object instead of NO_AI_TEXT
    ai_out, cipv = scene3d.ai_specs(head, (10.0, 0.0, 0.0, 0.0), scene3d.ObjectTracker())
    assert not _ns(ai_out, "ai_status")
    assert _ns(ai_out, "ai_box")
    assert cipv is not None

    route_xy = live_link._route_xy(path)
    assert len(route_xy) >= 2 and route_xy[0] == [0.0, 0.0] and route_xy[-1] == [60.0, 0.0]


def test_adas_rviz_valid_yaml_and_contains_route_map() -> None:
    rviz_path = ROS_DIR / "adas.rviz"
    assert rviz_path.is_file()
    data = yaml.safe_load(rviz_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)

    displays = data["Visualization Manager"]["Displays"]
    route_disp = [
        d for d in displays if isinstance(d, dict) and d.get("Name") == "Route Map (A -> B)"
    ]
    assert len(route_disp) == 1
    disp = route_disp[0]
    assert disp["Class"] == "rviz_default_plugins/Image"
    assert disp["Enabled"] is True
    assert disp["Topic"]["Value"] == "/adas/route_map"
    assert disp["Topic"]["Reliability Policy"] == "Reliable"
    assert disp["Topic"]["History Policy"] == "Keep Last"
    assert disp["Topic"]["Depth"] == 5
