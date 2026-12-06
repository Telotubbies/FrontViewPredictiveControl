import numpy as np
import pytest

from adas.perception.light_cam import classify_light, head_box, pick_head
from adas.planning.signals import LightColor
from adas.viz.camera_math import intrinsics

RGB = {"RED": (255, 30, 30), "YELLOW": (255, 200, 20), "GREEN": (30, 255, 60)}


def head_img(size, color, bg=(10, 10, 10), noise=0.0, seed=0):
    img = np.full((60, 80, 3), bg, np.uint8)
    img[20:20 + size, 30:30 + size] = (25, 25, 25)
    if color:
        c, r = 20 + size // 2, 30 + size // 2
        rad = max(1, size // 5)
        img[c - rad:c + rad + 1, r - rad:r + rad + 1] = RGB[color]
    if noise:
        n = np.random.default_rng(seed).normal(0, noise, img.shape)
        img = np.clip(img + n, 0, 255).astype(np.uint8)
    return img


@pytest.mark.parametrize("color", ["RED", "YELLOW", "GREEN"])
@pytest.mark.parametrize("size", [4, 20])
@pytest.mark.parametrize("bg", [(10, 10, 10), (90, 160, 255)])
def test_lit_disc_colour(color, size, bg):
    img = head_img(size, color, bg, noise=5.0)
    box = (30, 20, 30 + size, 20 + size)
    col, conf = classify_light(img, box)
    assert col is LightColor[color] and 0.5 < conf <= 1.0


def test_unlit_head_unknown():
    assert classify_light(head_img(20, None), (30, 20, 50, 40)) == (LightColor.UNKNOWN, 0.0)


def test_bad_boxes_unknown():
    img = head_img(20, "RED")
    for box in [(30, 20, 32, 40), (200, 200, 220, 220), (30, 20, 30, 20), (-50, -50, -10, -10)]:
        assert classify_light(img, box) == (LightColor.UNKNOWN, 0.0)


def cam_at_origin():
    c2w = np.eye(4)
    c2w[2, 3] = 5.0  # camera 5 m up, looking along +x
    return c2w, intrinsics(800, 600, 90.0)


def corners(x, y, z, hx=0.2, hy=0.2, hz=0.5):
    return np.array([[x + a, y + b, z + c] for a in (-hx, hx) for b in (-hy, hy) for c in (-hz, hz)])


def test_head_box_30m_ahead():
    c2w, K = cam_at_origin()
    # f = 400; centre z world 5 -> v=300; x=30 -> depth 30. y +-0.2 -> u = 400 +- 400*0.2/30
    box = head_box(corners(30, 0, 5), c2w, K, 800, 600)
    # depth varies 29.8..30.2 across corners; widest at nearest depth
    assert box[0] == pytest.approx(400 - 400 * 0.2 / 29.8, abs=1e-6)
    assert box[2] == pytest.approx(400 + 400 * 0.2 / 29.8, abs=1e-6)
    assert box[1] == pytest.approx(300 - 400 * 0.5 / 29.8, abs=1e-6)
    assert box[3] == pytest.approx(300 + 400 * 0.5 / 29.8, abs=1e-6)


def test_head_box_behind_or_off_image():
    c2w, K = cam_at_origin()
    assert head_box(corners(-30, 0, 5), c2w, K, 800, 600) is None
    assert head_box(corners(30, 60, 5), c2w, K, 800, 600) is None


def test_pick_head_facing_and_central():
    c2w, K = cam_at_origin()
    ahead = corners(30, 0.5, 5, hx=0.1)
    side = corners(30, -3, 5, hx=0.1)
    cross = corners(30, 0, 5, hx=0.5, hy=0.2)  # face normal along y, not facing an x-travelling ego
    assert pick_head([side, ahead], c2w, K, 800, 600) == 1
    assert pick_head([cross], c2w, K, 800, 600) is None
    assert pick_head([corners(-30, 0, 5)], c2w, K, 800, 600) is None
    assert pick_head([], c2w, K, 800, 600) is None


def scene(bg, head=(30, 20, 20, 40), lamps=(), box=(24, 12, 54, 58)):
    """Head (x, y, w, h) dark housing on bg; lamps = (cx, cy, rad, rgb); loose box around it."""
    img = np.full((60, 80, 3), bg, np.uint8)
    x, y, w, h = head
    img[y:y + h, x:x + w] = (25, 25, 25)
    for cx, cy, rad, rgb in lamps:
        img[cy - rad:cy + rad + 1, cx - rad:cx + rad + 1] = rgb
    return img, box


def foliage(seed=1):
    rng = np.random.default_rng(seed)
    g = np.stack([rng.integers(40, 90, (60, 80)), rng.integers(190, 255, (60, 80)),
                  rng.integers(30, 80, (60, 80))], axis=2)
    return g.astype(np.uint8)


@pytest.mark.parametrize("name,rgb,cy", [("RED", RGB["RED"], 26), ("YELLOW", RGB["YELLOW"], 40),
                                         ("GREEN", RGB["GREEN"], 54)])
def test_lit_lamp_in_loose_box_on_sky(name, rgb, cy):
    img, box = scene((90, 160, 255), head=(30, 20, 14, 40), lamps=[(37, cy, 3, rgb)])
    assert classify_light(img, box)[0] is LightColor[name]


def test_red_lamp_in_foliage_never_green():
    img, box = scene((0, 0, 0), head=(30, 20, 14, 40), lamps=[(37, 26, 3, RGB["RED"])])
    f = foliage()
    img = np.where((img == 0).all(axis=2, keepdims=True), f, img)
    assert classify_light(img, box)[0] in (LightColor.RED, LightColor.UNKNOWN)


def test_foliage_only_is_unknown():
    img, box = scene((0, 0, 0), head=(30, 20, 14, 40))
    img = np.where((img == 0).all(axis=2, keepdims=True), foliage(), img)
    assert classify_light(img, box)[0] is LightColor.UNKNOWN


def test_lamp_position_must_agree_with_hue():
    top_green, box = scene((10, 10, 10), head=(30, 20, 14, 40), lamps=[(37, 26, 3, RGB["GREEN"])])
    assert classify_light(top_green, box)[0] is LightColor.UNKNOWN
    left_green, wbox = scene((10, 10, 10), head=(10, 20, 40, 14), lamps=[(16, 27, 3, RGB["GREEN"])],
                             box=(5, 10, 60, 45))
    assert classify_light(left_green, wbox)[0] is LightColor.UNKNOWN
    left_red, wbox = scene((10, 10, 10), head=(10, 20, 40, 14), lamps=[(16, 27, 3, RGB["RED"])],
                           box=(5, 10, 60, 45))
    assert classify_light(left_red, wbox)[0] is LightColor.RED


def test_amber_reads_yellow():
    img, box = scene((10, 10, 10), head=(30, 20, 14, 40), lamps=[(37, 40, 3, (255, 140, 0))])
    assert classify_light(img, box)[0] is LightColor.YELLOW


def test_overexposed_core_with_clear_halo():
    img, box = scene((10, 10, 10), head=(30, 20, 14, 40), lamps=[(37, 26, 3, RGB["RED"]),
                                                                 (37, 26, 1, (255, 255, 255))])
    assert classify_light(img, box)[0] is LightColor.RED
    img, box = scene((10, 10, 10), head=(30, 20, 14, 40), lamps=[(37, 26, 2, (255, 255, 255))])
    assert classify_light(img, box)[0] is LightColor.UNKNOWN


def test_big_box_is_capped_and_fast():
    import time
    img = np.full((700, 700, 3), 10, np.uint8)
    img[50:650, 50:650] = (25, 25, 25)
    img[330:370, 330:370] = RGB["RED"]
    t = time.perf_counter()
    col, _ = classify_light(img, (50, 50, 650, 650))
    assert time.perf_counter() - t < 0.15
    assert col is LightColor.RED


# ------------------------------------------------------------ strip search (haze-robust)

def _fog_image(blobs):
    rgb = np.full((720, 1280, 3), (100, 97, 90), np.uint8)
    for (u, v), colour in blobs:
        rgb[v - 1:v + 2, u - 1:u + 2] = colour
    return rgb


def _strip(rgb, u=640):
    from adas.perception.light_cam import classify_light_strip
    return classify_light_strip(rgb, u, 250, 360, 40, 4.0)[0]


def test_strip_reads_desaturated_lamps_in_fog():
    assert _strip(_fog_image([((650, 330), (208, 124, 117))])) is LightColor.RED
    assert _strip(_fog_image([((650, 330), (177, 235, 183))])) is LightColor.GREEN
    assert _strip(_fog_image([((650, 330), (246, 242, 212))])) is LightColor.YELLOW


def test_strip_ignores_white_lamps_empty_strips_and_conflicts():
    assert _strip(_fog_image([((650, 330), (245, 245, 240))])) is LightColor.UNKNOWN
    assert _strip(_fog_image([])) is LightColor.UNKNOWN
    two = _fog_image([((640, 300), (208, 124, 117)), ((645, 330), (177, 235, 183))])
    assert _strip(two) is LightColor.UNKNOWN
    assert _strip(_fog_image([((900, 330), (208, 124, 117))])) is LightColor.UNKNOWN   # outside the column
