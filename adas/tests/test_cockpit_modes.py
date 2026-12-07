"""Tests for the 4-mode RViz2 cockpit layouts and Top-Bar mode switcher."""

from __future__ import annotations

import yaml

from adas.ros.cockpit_bar import MODES, mode_config_path


def test_all_four_rviz_mode_configs_exist_and_parse() -> None:
    assert len(MODES) == 4
    for key, _label, _accent in MODES:
        path = mode_config_path(key)
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        vm = data["Visualization Manager"]
        wg = data["Window Geometry"]
        assert wg["Width"] == 1920
        assert wg["Height"] == 1020
        assert wg["Y"] == 48
        topics = [
            d.get("Topic", {}).get("Value")
            for d in vm["Displays"]
            if d.get("Class") == "rviz_default_plugins/Image"
        ]
        assert "/adas/route_map" in topics


def test_birdeye_mode_uses_topdown_ortho_camera() -> None:
    data = yaml.safe_load(mode_config_path("birdeye_nav").read_text(encoding="utf-8"))
    view = data["Visualization Manager"]["Views"]["Current"]
    assert view["Class"] == "rviz_default_plugins/TopDownOrtho"


def test_forza_mode_uses_low_chase_cam() -> None:
    data = yaml.safe_load(mode_config_path("forza_racing").read_text(encoding="utf-8"))
    view = data["Visualization Manager"]["Views"]["Current"]
    assert view["Class"] == "rviz_default_plugins/ThirdPersonFollower"
    assert view["Distance"] <= 18
