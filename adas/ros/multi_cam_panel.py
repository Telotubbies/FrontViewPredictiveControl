"""2x2 surround camera mosaic drawn with Pillow only (no ROS).

Layout: FRONT top-left, REAR top-right, LEFT REPEATER bottom-left, RIGHT REPEATER bottom-right.
A missing camera shows "NO SIGNAL". A blind-spot warning draws a thick red border with an amber
inner line around the matching repeater tile plus a "BSW" tag, so colour always comes with a word.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

try:
    from panels import AMBER, BG, GRID, MUTED, RED, SURFACE, TEXT, fit, font
except ImportError:
    from .panels import AMBER, BG, GRID, MUTED, RED, SURFACE, TEXT, fit, font

TILES = (
    ("front", "FRONT"),
    ("rear", "REAR"),
    ("left_repeater", "LEFT REPEATER"),
    ("right_repeater", "RIGHT REPEATER"),
)
GAP, HEADER_PX, BSW_BORDER_PX = 4, 22, 6


def tile_boxes(width: int, height: int) -> dict[str, tuple[int, int, int, int]]:
    """name -> (x0, y0, x1, y1) of each tile (header included), exclusive x1/y1."""
    tw, th = (width - 3 * GAP) // 2, (height - 3 * GAP) // 2
    boxes = {}
    for i, (name, _) in enumerate(TILES):
        x0, y0 = GAP + (i % 2) * (tw + GAP), GAP + (i // 2) * (th + GAP)
        boxes[name] = (x0, y0, x0 + tw, y0 + th)
    return boxes


def _to_image(arr: np.ndarray, size: tuple[int, int]) -> Image.Image | None:
    a = np.asarray(arr)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    if a.ndim != 3 or a.shape[2] < 3 or a.shape[0] == 0 or a.shape[1] == 0:
        return None
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(np.ascontiguousarray(a[:, :, :3]), "RGB").resize(size, Image.BILINEAR)


def render_surround_mosaic(
    frames: dict[str, np.ndarray | None],
    bsw_left: bool = False,
    bsw_right: bool = False,
    width: int = 960,
    height: int = 540,
) -> np.ndarray:
    """(height, width, 3) uint8 RGB mosaic of the four surround cameras."""
    im = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(im)
    alerts = {"left_repeater": bsw_left, "right_repeater": bsw_right}
    hf, nf = font(13, bold=True), font(18, bold=True)
    for (name, label), (x0, y0, x1, y1) in zip(TILES, tile_boxes(width, height).values()):
        tw, th = x1 - x0, y1 - y0
        d.rectangle((x0, y0, x1 - 1, y1 - 1), fill=SURFACE)
        vy0 = y0 + HEADER_PX
        frame = frames.get(name) if frames else None
        img = _to_image(frame, (tw, max(1, th - HEADER_PX))) if frame is not None else None
        if img is not None:
            im.paste(img, (x0, vy0))
        else:
            msg = "NO SIGNAL"
            mw = nf.getlength(msg)
            cy = vy0 + (th - HEADER_PX) // 2
            d.text((x0 + (tw - mw) / 2, cy - 11), msg, font=nf, fill=MUTED)
        alert = alerts.get(name, False)
        d.rectangle((x0, y0, x1 - 1, vy0 - 1), fill=(60, 18, 18) if alert else BG)
        d.line((x0, vy0 - 1, x1 - 1, vy0 - 1), fill=GRID)
        lx = x0 + 8 + (BSW_BORDER_PX if alert else 0)
        d.text((lx, y0 + 4), fit(label, hf, tw - 80), font=hf, fill=TEXT)
        if alert:
            tag = "BSW"
            tag_w = hf.getlength(tag)
            tx1 = x1 - 4 - BSW_BORDER_PX
            d.rectangle((tx1 - tag_w - 12, y0 + BSW_BORDER_PX + 1, tx1, vy0 - 2), fill=RED)
            d.text((tx1 - tag_w - 6, y0 + 4), tag, font=hf, fill=(255, 255, 255))
            d.rectangle((x0, y0, x1 - 1, y1 - 1), outline=RED, width=BSW_BORDER_PX)
            d.rectangle(
                (
                    x0 + BSW_BORDER_PX,
                    y0 + BSW_BORDER_PX,
                    x1 - 1 - BSW_BORDER_PX,
                    y1 - 1 - BSW_BORDER_PX,
                ),
                outline=AMBER,
                width=1,
            )
        else:
            d.rectangle((x0, y0, x1 - 1, y1 - 1), outline=GRID, width=1)
    return np.asarray(im, dtype=np.uint8).copy()
