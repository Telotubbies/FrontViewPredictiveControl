"""Visualisation helpers: frame conventions and the Rerun exporter (writes to tmp_path only)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from adas.road import tracks
from adas.viz.scene import box_corners, offset_point, to_chase


def test_offset_point_right_is_plus_y_on_straight_road():
    x, y, psi = offset_point(tracks.straight(100.0), 10.0, 1.5)
    assert (x, y, psi) == pytest.approx((10.0, 1.5, 0.0), abs=1e-9)


def test_chase_view_puts_heading_up_and_right_side_right():
    psi = math.radians(30.0)
    ahead = [5.0 * math.cos(psi), 5.0 * math.sin(psi)]
    right = [-2.0 * math.sin(psi), 2.0 * math.cos(psi)]
    out = to_chase(np.array([ahead, right]), 0.0, 0.0, psi)
    assert out == pytest.approx(np.array([[0.0, 5.0], [2.0, 0.0]]), abs=1e-9)


def test_box_corners_have_requested_size():
    c = box_corners(0.0, 0.0, 0.4, 4.0, 2.0)
    assert np.linalg.norm(c[0] - c[3]) == pytest.approx(4.0)
    assert np.linalg.norm(c[0] - c[1]) == pytest.approx(2.0)


def test_export_rerun_writes_recording_and_rejects_empty_log(tmp_path):
    pytest.importorskip("rerun")
    from adas.sim.runner import RunLog, run_scenario
    from adas.sim.scenario import catalogue
    from adas.viz.rerun_export import export_rerun

    sc = next(s for s in catalogue() if s.name == "ACC-cut-in-60")
    sc = type(sc)(**{**{f: getattr(sc, f) for f in sc.__dataclass_fields__}, "t_end": 2.0})
    out = export_rerun(run_scenario(sc), sc.road(), tmp_path / "run.rrd")
    assert out.exists() and out.stat().st_size > 1000
    with pytest.raises(ValueError):
        export_rerun(RunLog("empty", 0, 0.05), sc.road(), tmp_path / "empty.rrd")
