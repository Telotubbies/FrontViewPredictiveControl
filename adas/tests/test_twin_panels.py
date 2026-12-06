"""Tests for RViz2 Digital Twin command-center panels (CAN/ECU and Perception Comparison)."""
import ast
import math
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros"))
import twin_panels  # noqa: E402

ROS_DIR = Path(__file__).resolve().parents[1] / "ros"

FULL_CAN_OK = {
    "can": {
        "healthy": True, "alive_cnt": 42, "bus_load_pct": 34.5,
        "drop_count": 0, "crc_err_count": 0, "stale_count": 0,
        "latency_ms": 2.4, "dtc_mask": 0,
    },
    "shield": {"intervened": False, "mrm_required": False, "reason": ""},
}

FULL_CAN_FAULT = {
    "can": {
        "healthy": False, "alive_cnt": 42, "bus_load_pct": 88.0,
        "drop_count": 5, "crc_err_count": 2, "stale_count": 3,
        "latency_ms": 48.0, "dtc_mask": 0x05,
    },
    "shield": {"intervened": True, "mrm_required": True, "reason": "CAN_TIMEOUT"},
}

FULL_CAN_WARN = {
    "can": dict(FULL_CAN_OK["can"]),
    "shield": {"intervened": True, "mrm_required": False, "reason": "STEER_CLAMP"},
}

FULL_PERCEPTION = {
    "ai_perception": {
        "backend": "yolov8n", "latency_ms": 18.5, "objects_count": 4,
        "vru_count": 1, "light_color": "GREEN",
        "shadow": {"precision": 0.92, "recall": 0.85, "pos_rmse_m": 0.34, "tp": 3, "fp": 1, "fn": 1},
    },
    "objects": [
        {"id": 1, "vru": False}, {"id": 2, "vru": True},
        {"id": 3, "vru": False}, {"id": 4, "vru": False},
    ],
}


def _texts(im):
    return [t[0] for t in im.info.get("texts", [])]


def _assert_valid_image(im, size):
    assert isinstance(im, Image.Image)
    assert im.mode == "RGB"
    assert im.size == size
    assert any(lo < hi for lo, hi in im.getextrema())
    for text, x, y, w, sz in im.info.get("texts", []):
        assert 0 <= x and x + w <= im.width and y + sz <= im.height + 2, (text, x, w, y, sz)


def test_draw_can_ecu_full_and_custom_size():
    im = twin_panels.draw_can_ecu(FULL_CAN_OK)
    _assert_valid_image(im, (460, 260))
    joined = " ".join(_texts(im))
    assert "HEALTHY" in joined and "34.5 %" in joined and "2.4 ms" in joined
    assert "PASS-THROUGH" in joined and "Alive #42" in joined

    im_custom = twin_panels.draw_can_ecu(FULL_CAN_OK, size=(520, 300))
    _assert_valid_image(im_custom, (520, 300))


def test_draw_perception_cmp_full_and_custom_size():
    im = twin_panels.draw_perception_cmp(FULL_PERCEPTION)
    _assert_valid_image(im, (460, 260))
    joined = " ".join(_texts(im))
    assert "yolov8n" in joined and "simulator truth" in joined.lower()
    assert "92%" in joined and "85%" in joined and "0.34 m" in joined

    im_custom = twin_panels.draw_perception_cmp(FULL_PERCEPTION, size=(520, 300))
    _assert_valid_image(im_custom, (520, 300))


def test_empty_and_nan_headers_render_cleanly():
    for fn in (twin_panels.draw_can_ecu, twin_panels.draw_perception_cmp):
        im_empty = fn({})
        _assert_valid_image(im_empty, (460, 260))
        assert "no data" in " ".join(_texts(im_empty)).lower()

    nan_can = {
        "can": {
            "healthy": True, "alive_cnt": None, "bus_load_pct": math.nan,
            "drop_count": math.inf, "crc_err_count": 0, "stale_count": 0,
            "latency_ms": -math.inf, "dtc_mask": None,
        },
        "shield": None,
    }
    im_nan_can = twin_panels.draw_can_ecu(nan_can)
    _assert_valid_image(im_nan_can, (460, 260))
    t_can = _texts(im_nan_can)
    assert "-" in " ".join(t_can)
    assert "no data" in " ".join(t_can).lower()

    nan_perc = {
        "ai_perception": {
            "backend": "onnx", "latency_ms": math.nan, "objects_count": None,
            "vru_count": math.inf, "light_color": None,
            "shadow": {"precision": math.nan, "recall": math.inf, "pos_rmse_m": None,
                       "tp": None, "fp": 0, "fn": 0},
        },
        "objects": None,
    }
    im_nan_perc = twin_panels.draw_perception_cmp(nan_perc)
    _assert_valid_image(im_nan_perc, (460, 260))
    t_perc = _texts(im_nan_perc)
    assert "-" in " ".join(t_perc)
    assert "no data" in " ".join(t_perc).lower()


def test_can_fault_and_warn_visually_distinct_from_ok():
    im_ok = twin_panels.draw_can_ecu(FULL_CAN_OK)
    im_warn = twin_panels.draw_can_ecu(FULL_CAN_WARN)
    im_fault = twin_panels.draw_can_ecu(FULL_CAN_FAULT)

    assert im_ok.tobytes() != im_warn.tobytes()
    assert im_ok.tobytes() != im_fault.tobytes()
    assert im_warn.tobytes() != im_fault.tobytes()

    # Red badge color (255, 122, 114) should appear in fault/MRM but not in healthy OK.
    red = (255, 122, 114)
    fault_cols = {c for _, c in im_fault.getcolors(maxcolors=200000)}
    ok_cols = {c for _, c in im_ok.getcolors(maxcolors=200000)}
    assert red in fault_cols and red not in ok_cols


def test_twin_panels_has_no_adas_or_ros_imports():
    src = (ROS_DIR / "twin_panels.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("adas")
                assert not alias.name.startswith("rclpy")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("adas")
            assert not node.module.startswith("rclpy")


def test_live_node_syntax_no_adas_import_and_twin_wiring():
    raw = (ROS_DIR / "live_node.py").read_bytes()
    assert b"\r" not in raw, "live_node.py must use LF endings"
    src = raw.decode("utf-8")
    assert len(src.splitlines()) <= 800
    tree = ast.parse(src)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("adas")
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("adas")
            imports.add(node.module)
    assert "twin_panels" in imports
    for topic_key in ('"can_ecu"', '"perception_cmp"', '"ai_objects"'):
        assert topic_key in src


def test_adas_rviz_has_twin_displays_and_lf():
    raw = (ROS_DIR / "adas.rviz").read_bytes()
    assert b"\r" not in raw, "adas.rviz must use LF endings"
    txt = raw.decode("utf-8")
    for topic in ("/adas/can_ecu", "/adas/perception_cmp", "/adas/ai_objects"):
        assert topic in txt
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(txt)
        def walk(ds):   # displays nest inside rviz_common/Group entries
            for d in ds or ():
                if isinstance(d, dict):
                    yield d
                    yield from walk(d.get("Displays"))
        topics = {d["Topic"].get("Value") for d in walk(data["Visualization Manager"]["Displays"])
                  if isinstance(d.get("Topic"), dict)}
        assert {"/adas/can_ecu", "/adas/perception_cmp", "/adas/ai_objects"} <= topics
    except ImportError:
        pass


def test_panel_ai_off_draws_no_data():
    im = twin_panels.draw_perception_cmp({"ai_perception": {"backend": "off"}, "objects": []})
    texts = _texts(im)
    assert texts.count("NO DATA") >= 2 or "NO DATA" in texts
    assert not any("0%" in t or "0 %" in t for t in texts)
