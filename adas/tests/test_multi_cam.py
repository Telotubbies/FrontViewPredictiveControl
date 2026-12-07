"""Surround camera rig (mock CARLA) and the 2x2 mosaic panel (pure Pillow)."""

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros"))
import multi_cam_panel as mcp  # noqa: E402
from panels import AMBER, RED  # noqa: E402

from adas.carla_bridge.multi_cam import (  # noqa: E402
    CAMERA_NAMES,
    CameraSpec,
    SurroundCamConfig,
    SurroundCamRig,
    SurroundFrame,
    default_camera_specs,
)

PREVIEW = Path(
    "/home/supawich/.gemini/antigravity/brain/377543db-f59e-448d-b6f2-92646590119a/"
    "multicam_mosaic_preview.png"
)


# ---------------------------------------------------------------- mock CARLA
class _Bp:
    def __init__(self, type_id):
        self.type_id, self.attrs = type_id, {}

    def set_attribute(self, k, v):
        self.attrs[k] = v


class _Lib:
    def find(self, type_id):
        return _Bp(type_id)


class _Tf:
    def __init__(self, location=None, rotation=None):
        self.location, self.rotation = location, rotation

    def get_matrix(self):
        m = np.eye(4)
        m[0, 3], m[1, 3], m[2, 3] = self.location.x, self.location.y, self.location.z
        return m.tolist()


class _Actor:
    next_id = 0

    def __init__(self, bp, tf, parent, stop_raises=False):
        _Actor.next_id += 1
        self.id, self.bp, self.tf, self.parent = _Actor.next_id, bp, tf, parent
        self.callback, self.stopped, self.destroyed = None, False, False
        self.stop_raises = stop_raises

    def listen(self, cb):
        self.callback = cb

    def stop(self):
        self.stopped = True
        if self.stop_raises:
            raise RuntimeError("stop failed")

    def destroy(self):
        self.destroyed = True

    def emit(self, frame, h=36, w=64, value=0):
        bgra = np.zeros((h, w, 4), np.uint8)
        bgra[:, :, 0], bgra[:, :, 2] = 10, value  # B=10, R=value
        img = SimpleNamespace(
            raw_data=bgra.tobytes(), height=h, width=w, frame=frame, transform=self.tf
        )
        self.callback(img)


class _World:
    def __init__(self, fail_at=None, stop_raises=False):
        self.actors, self.fail_at, self.stop_raises = [], fail_at, stop_raises

    def get_blueprint_library(self):
        return _Lib()

    def spawn_actor(self, bp, tf, attach_to=None):
        if self.fail_at is not None and len(self.actors) == self.fail_at:
            raise RuntimeError("spawn failed")
        a = _Actor(bp, tf, attach_to, self.stop_raises)
        self.actors.append(a)
        return a


def _carla():
    loc = lambda x=0.0, y=0.0, z=0.0: SimpleNamespace(x=x, y=y, z=z)  # noqa: E731
    rot = lambda pitch=0.0, yaw=0.0, roll=0.0: SimpleNamespace(pitch=pitch, yaw=yaw, roll=roll)  # noqa: E731
    return SimpleNamespace(Transform=_Tf, Location=loc, Rotation=rot)


def _sess(world):
    return SimpleNamespace(_carla=_carla(), world=world, vehicle=object())


def _rig(**kw):
    world = _World(**kw)
    sess = _sess(world)
    return SurroundCamRig(sess, SurroundCamConfig(width=64, height=36, timeout_s=0.2)), world, sess


# ---------------------------------------------------------------- extrinsics
def test_default_specs_match_tesla_layout():
    specs = {s.name: s for s in default_camera_specs()}
    assert tuple(specs) == CAMERA_NAMES
    assert (specs["front"].x, specs["front"].y, specs["front"].z) == (1.5, 0.0, 1.6)
    assert (specs["front"].yaw, specs["front"].fov) == (0.0, 90.0)
    assert (specs["rear"].x, specs["rear"].z, specs["rear"].yaw, specs["rear"].fov) == (
        -2.1,
        1.2,
        180.0,
        120.0,
    )
    left, right = specs["left_repeater"], specs["right_repeater"]
    assert (left.x, left.y, left.z, left.yaw, left.fov) == (0.6, -0.95, 1.1, -130.0, 90.0)
    assert (right.x, right.y, right.z, right.yaw, right.fov) == (0.6, 0.95, 1.1, 130.0, 90.0)


def test_repeaters_are_mirror_symmetric_and_look_backwards():
    specs = {s.name: s for s in default_camera_specs()}
    left, right = specs["left_repeater"], specs["right_repeater"]
    assert left.x == right.x and left.z == right.z and left.y == -right.y
    assert left.yaw == -right.yaw
    for s in (left, right):  # optical axis has a rearward component
        assert np.cos(np.radians(s.yaw)) < 0.0
    assert left.y < 0 < right.y  # CARLA: y right


def test_default_specs_is_pure_and_frozen():
    a, b = default_camera_specs(), default_camera_specs()
    assert a == b
    with pytest.raises(Exception):
        a[0].x = 9.0


# ---------------------------------------------------------------- rig
def test_rig_spawns_four_attached_cameras_with_extrinsics():
    rig, world, sess = _rig()
    assert rig.names == CAMERA_NAMES
    assert len(world.actors) == 4
    for actor, spec in zip(world.actors, default_camera_specs()):
        assert actor.bp.type_id == "sensor.camera.rgb"
        assert actor.parent is sess.vehicle
        assert actor.callback is not None
        assert (actor.tf.location.x, actor.tf.location.y, actor.tf.location.z) == (
            spec.x,
            spec.y,
            spec.z,
        )
        assert actor.tf.rotation.yaw == spec.yaw
        assert actor.bp.attrs["fov"] == str(spec.fov)
        assert actor.bp.attrs["image_size_x"] == "64" and actor.bp.attrs["image_size_y"] == "36"
    assert rig.close() == ()


def test_take_returns_synchronized_surround_frame():
    rig, world, _ = _rig()
    for i, a in enumerate(world.actors):
        a.emit(7, value=10 * (i + 1))
        a.emit(8, value=99)
    sf = rig.take(7)
    assert isinstance(sf, SurroundFrame) and sf.frame == 7
    assert set(sf.rgb) == set(sf.cam_to_world) == set(CAMERA_NAMES)
    for i, name in enumerate(CAMERA_NAMES):
        assert sf.rgb[name].shape == (36, 64, 3) and sf.rgb[name].dtype == np.uint8
        assert sf.rgb[name][0, 0, 0] == 10 * (i + 1)  # R channel from BGRA
        assert sf.rgb[name][0, 0, 2] == 10  # B channel
        assert sf.cam_to_world[name].shape == (4, 4)
    assert sf.cam_to_world["rear"][0, 3] == -2.1
    assert sf.cam_to_world["left_repeater"][1, 3] == -0.95
    assert rig.take(8).rgb["front"][0, 0, 0] == 99
    rig.close()


def test_take_returns_none_if_any_camera_misses_the_frame():
    rig, world, _ = _rig()
    for a in world.actors[:3]:
        a.emit(5)
    assert rig.take(5) is None
    rig.close()


def test_take_waits_for_late_callback_thread():
    rig, world, _ = _rig()
    for a in world.actors[:3]:
        a.emit(3)
    t = threading.Timer(0.05, world.actors[3].emit, args=(3,))
    t.start()
    sf = rig.take(3)
    t.join()
    assert sf is not None and set(sf.rgb) == set(CAMERA_NAMES)
    rig.close()


@pytest.mark.parametrize("fail_at", [0, 1, 2, 3])
def test_partial_spawn_failure_cleans_up(fail_at):
    world = _World(fail_at=fail_at)
    with pytest.raises(RuntimeError, match="spawn failed"):
        SurroundCamRig(_sess(world))
    assert len(world.actors) == fail_at
    assert all(a.stopped and a.destroyed for a in world.actors)


def test_close_is_idempotent_and_destroys_even_if_stop_fails():
    rig, world, _ = _rig(stop_raises=True)
    errors = rig.close()
    assert len(errors) == 4 and all("stop failed" in e for e in errors)
    assert all(a.destroyed for a in world.actors)
    assert rig.close() == ()


def test_duplicate_camera_names_rejected():
    spec = CameraSpec("front", 0, 0, 1, 0, 90)
    with pytest.raises(ValueError):
        SurroundCamRig(_sess(_World()), SurroundCamConfig(specs=(spec, spec)))


# ---------------------------------------------------------------- mosaic
def _frames():
    h, w = 180, 320
    yy, xx = np.mgrid[0:h, 0:w]
    out = {}
    for i, name in enumerate(CAMERA_NAMES):
        img = np.zeros((h, w, 3), np.uint8)
        img[:, :, 0] = (xx * 255 // w).astype(np.uint8)
        img[:, :, 1] = (yy * 255 // h).astype(np.uint8)
        img[:, :, 2] = 60 * (i + 1)
        img[h // 2 :, :, :] //= 2  # road-ish lower half
        out[name] = img
    return out


def _center(name, width=960, height=540):
    x0, y0, x1, y1 = mcp.tile_boxes(width, height)[name]
    return (x0 + x1) // 2, (y0 + mcp.HEADER_PX + y1) // 2


def test_mosaic_shape_and_layout():
    img = mcp.render_surround_mosaic(_frames())
    assert img.shape == (540, 960, 3) and img.dtype == np.uint8
    boxes = mcp.tile_boxes(960, 540)
    assert boxes["front"][0] < boxes["rear"][0] and boxes["front"][1] == boxes["rear"][1]
    assert boxes["left_repeater"][1] > boxes["front"][1]
    assert boxes["left_repeater"][0] < boxes["right_repeater"][0]
    for i, name in enumerate(CAMERA_NAMES):  # upper body shows that camera's blue tint
        cx, cy = _center(name)
        assert abs(int(img[cy - 30, cx, 2]) - 60 * (i + 1)) <= 3


def test_mosaic_tiles_differ_per_camera():
    img = mcp.render_surround_mosaic(_frames())
    blues = [int(img[_center(n)[1] - 30, _center(n)[0], 2]) for n in CAMERA_NAMES]
    assert blues == sorted(blues) and len(set(blues)) == 4


def test_mosaic_no_signal_for_missing_and_empty():
    frames = _frames()
    frames["rear"] = None
    del frames["right_repeater"]
    img = mcp.render_surround_mosaic(frames)
    x0, y0, x1, y1 = mcp.tile_boxes(960, 540)["rear"]
    body = img[y0 + mcp.HEADER_PX + 4 : y1 - 4, x0 + 4 : x1 - 4]
    assert body.std() < 40  # flat surface + a little text
    assert (body.max(axis=2) > 120).any()  # "NO SIGNAL" text visible
    empty = mcp.render_surround_mosaic({})
    assert empty.shape == (540, 960, 3)
    assert np.array_equal(
        mcp.render_surround_mosaic({}), mcp.render_surround_mosaic({n: None for n in CAMERA_NAMES})
    )


def test_mosaic_accepts_odd_inputs():
    frames = {
        "front": np.full((10, 10), 200, np.uint8),  # grayscale
        "rear": np.full((20, 30, 4), 50.0),  # float RGBA
        "left_repeater": np.zeros((0, 0, 3), np.uint8),
    }  # empty -> NO SIGNAL
    img = mcp.render_surround_mosaic(frames, width=640, height=360)
    assert img.shape == (360, 640, 3)
    cx, cy = _center("front", 640, 360)
    assert tuple(img[cy, cx]) == (200, 200, 200)


@pytest.mark.parametrize("left,right", [(True, False), (False, True), (True, True)])
def test_bsw_borders(left, right):
    img = mcp.render_surround_mosaic(_frames(), bsw_left=left, bsw_right=right)
    for name, on in (("left_repeater", left), ("right_repeater", right)):
        x0, y0, x1, y1 = mcp.tile_boxes(960, 540)[name]
        mid_y = (y0 + y1) // 2
        edge = tuple(img[mid_y, x0 + 1])
        inner = tuple(img[mid_y, x0 + mcp.BSW_BORDER_PX])
        if on:
            assert edge == RED and inner == AMBER
        else:
            assert edge != RED
    for name in ("front", "rear"):  # never on front/rear
        x0, y0, x1, y1 = mcp.tile_boxes(960, 540)[name]
        assert tuple(img[(y0 + y1) // 2, x0 + 1]) != RED


def test_bsw_off_matches_default():
    assert np.array_equal(
        mcp.render_surround_mosaic(_frames()),
        mcp.render_surround_mosaic(_frames(), bsw_left=False, bsw_right=False),
    )


def test_save_preview_png():
    from PIL import Image

    frames = _frames()
    frames["rear"] = None
    img = mcp.render_surround_mosaic(frames, bsw_left=True)
    PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(PREVIEW)
    assert PREVIEW.exists() and PREVIEW.stat().st_size > 1000
