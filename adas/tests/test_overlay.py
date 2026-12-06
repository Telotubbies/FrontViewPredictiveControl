import numpy as np
import pytest
from PIL import Image

from adas.road import tracks
from adas.viz.camera_math import intrinsics, project_polyline, world_to_optical
from adas.viz.overlay import draw_overlay


def test_point_on_axis_hits_image_centre():
    K = intrinsics(800, 600, 90.0)
    seg = project_polyline(world_to_optical(np.array([[10., 0, 0], [20., 0, 0]]), np.eye(4)), K)
    assert seg[0] == pytest.approx(np.array([[400., 300.], [400., 300.]]))


def test_right_and_up_in_carla_are_right_and_up_in_the_image():
    K = intrinsics(800, 600, 90.0)
    seg = project_polyline(world_to_optical(np.array([[10., 1., 1.], [10., 2., 1.]]), np.eye(4)), K)
    assert seg[0] == pytest.approx(np.array([[440., 260.], [480., 260.]]))


def test_segment_crossing_the_camera_plane_is_clipped_not_mirrored():
    K = intrinsics(800, 600, 90.0)
    seg = project_polyline(world_to_optical(np.array([[-5., 1., 0], [5., 1., 0]]), np.eye(4)), K)
    assert len(seg) == 1 and np.all(seg[0][:, 0] > 400.0)


def test_segment_fully_behind_is_dropped():
    pts = world_to_optical(np.array([[-5., 0, 0], [-1., 0, 0]]), np.eye(4))
    assert project_polyline(pts, intrinsics(800, 600, 90.0)) == []


def _cam_and_row():
    cam = np.eye(4)
    cam[:3, 3] = [1.5, 0.0, 1.6]
    row = dict(state="ENGAGED", v=20.0, v_target=22.0, e_y=0.1, delta_cmd=0.01, a_cmd=0.5,
               gap=float("nan"), aeb="NONE", acc=True, ldw=False,
               actors=[(1, 20.0, 0.0, 4.5, 1.8, 15.0), (2, 12.0, 3.5, 4.5, 1.8, 15.0)])
    return cam, row


def test_draw_overlay_changes_pixels_and_keeps_input():
    img = Image.new("RGB", (800, 600))
    cam, row = _cam_and_row()
    out = draw_overlay(img, intrinsics(800, 600, 90.0), cam, row, tracks.straight(100.0), 0.0)
    assert out is not img and np.asarray(img).max() == 0 and np.asarray(out).max() > 0


def test_overlay_uses_the_station_hint_where_the_route_overlaps_itself(monkeypatch):
    path, seen = tracks.straight(100.0), []
    real = type(path).project
    monkeypatch.setattr(type(path), "project",
                        lambda self, x, y, psi, s_hint=None: seen.append(s_hint) or real(self, x, y, psi, s_hint))
    draw_overlay(Image.new("RGB", (80, 60)), intrinsics(80, 60, 90.0), np.eye(4), {"s": 5.0}, path, 0.0)
    assert seen == [5.0]
