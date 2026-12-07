"""Draw lane lines, actor boxes and a parameter block on a camera frame.

Adapted from PriorEye (navsim/visualization/camera.py, _transform_points_to_image), Apache-2.0,
https://github.com/ori-mrg/PriorEye — licence copy in adas/third_party/PRIOREYE_LICENSE.
Changed: pinhole intrinsics from fov, CARLA-to-optical axes, near-plane clipping of segments,
no cv2/nuplan/navsim dependency, no np.int.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from adas.hmi.cluster import cluster
from adas.road.path import Path
from adas.viz.camera_math import project_polyline, world_to_optical
from adas.viz.scene import BOUNDARY_OFFSETS, actor_box, offset_point

AHEAD_M, DS, BOX_H = 60.0, 1.0, 1.6
TEXT_KEYS = ("state", "v", "v_target", "e_y", "delta_cmd", "a_cmd", "gap", "aeb", "acc", "ldw")


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        return "-" if not np.isfinite(v) else f"{v:.2f}"
    return str(v)


def _lines(d, pts_world, K, cam, color, width, closed=False):
    pts = np.vstack([pts_world, pts_world[:1]]) if closed else pts_world
    for seg in project_polyline(world_to_optical(pts, cam), K):
        d.line([tuple(seg[0]), tuple(seg[1])], fill=color, width=width)


def draw_cluster(img: Image.Image, row: dict) -> None:
    """Cluster messages, most urgent on top, centred on img (drawn in place)."""
    d, font = ImageDraw.Draw(img), ImageFont.load_default(size=max(12, img.height // 24))
    y = img.height // 20
    for text, color in cluster(row).messages:
        x0, y0, x1, y1 = d.textbbox((img.width // 2, y), text, font=font, anchor="ma")
        d.rectangle((x0 - 8, y0 - 4, x1 + 8, y1 + 4), fill=(0, 0, 0), outline=color)
        d.text((img.width // 2, y), text, fill=color, font=font, anchor="ma")
        y = y1 + 12


def draw_overlay(img: Image.Image, K, cam_to_world, row: dict, path: Path, ground_z: float) -> Image.Image:
    out = img.convert("RGB")  # new image; input untouched
    d = ImageDraw.Draw(out)
    cx, cy = cam_to_world[0, 3], cam_to_world[1, 3]
    # shortcut: road drawn flat at ground_z, use map heights when slopes matter
    s0 = path.project(cx, cy, 0.0, row.get("s")).s  # hint: a looping route is ambiguous without it
    stations = np.arange(s0, min(path.length, s0 + AHEAD_M), DS)
    for l, color in zip((*BOUNDARY_OFFSETS, 0.0), ((255, 255, 255),) * 3 + ((255, 200, 0),)):
        xy = np.array([offset_point(path, s, l)[:2] for s in stations])
        if len(xy) > 1:
            _lines(d, np.c_[xy, np.full(len(xy), ground_z)], K, cam_to_world, color, 3)
    for _id, s_rear, l, length, width, _v in row.get("actors", ()):
        c = actor_box(path, s_rear, l, length, width)
        lo, hi = (np.c_[c, np.full(4, z)] for z in (ground_z, ground_z + BOX_H))
        for ring in (lo, hi):
            _lines(d, ring, K, cam_to_world, (255, 60, 60), 2, closed=True)
        for i in range(4):
            _lines(d, np.stack([lo[i], hi[i]]), K, cam_to_world, (255, 60, 60), 2)
    d.multiline_text((10, 10), "\n".join(f"{k}: {_fmt(row[k])}" for k in TEXT_KEYS if k in row),
                     fill=(255, 255, 255))
    draw_cluster(out, row)
    return out
