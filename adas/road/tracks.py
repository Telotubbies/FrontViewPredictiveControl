"""Reference-track generators (piecewise-linear curvature profiles)."""
from __future__ import annotations

from typing import Sequence

from adas.road.path import Path

DEFAULT_DS = 0.5
Piece = tuple[float, float, float]  # (length [m], kappa_start, kappa_end)


def _piecewise(pieces: Sequence[Piece]):
    bounds, acc = [], 0.0
    for length, k0, k1 in pieces:
        if length <= 0:
            raise ValueError("track piece length must be > 0")
        bounds.append((acc, acc + length, k0, k1))
        acc += length

    def kappa(s: float) -> float:
        for a, b, k0, k1 in bounds:
            if s <= b:
                return k0 + (k1 - k0) * (s - a) / (b - a)
        return bounds[-1][3]
    return kappa, acc


def from_pieces(pieces: Sequence[Piece], ds: float = DEFAULT_DS) -> Path:
    kappa, total = _piecewise(pieces)
    return Path.from_curvature(kappa, total, ds=ds)


def straight(length: float, ds: float = DEFAULT_DS) -> Path:
    return from_pieces([(length, 0.0, 0.0)], ds)


def _sign(turn: str) -> float:
    if turn not in ("right", "left"):
        raise ValueError("turn must be right or left")
    return 1.0 if turn == "right" else -1.0


def arc(radius: float, angle: float, turn: str = "right", lead_in: float = 0.0,
        lead_out: float = 0.0, ds: float = DEFAULT_DS) -> Path:
    k = _sign(turn) / radius
    pieces = [(lead_in, 0.0, 0.0)] if lead_in > 0 else []
    pieces += [(radius * angle, k, k)]
    pieces += [(lead_out, 0.0, 0.0)] if lead_out > 0 else []
    return from_pieces(pieces, ds)


def clothoid(kappa_end: float, length: float, lead_in: float = 0.0, hold: float = 0.0,
             ds: float = DEFAULT_DS) -> Path:
    pieces = [(lead_in, 0.0, 0.0)] if lead_in > 0 else []
    pieces += [(length, 0.0, kappa_end)]
    pieces += [(hold, kappa_end, kappa_end)] if hold > 0 else []
    return from_pieces(pieces, ds)


def s_curve(radius: float, angle: float, straight: float, ds: float = DEFAULT_DS) -> Path:
    k, arc_len = 1.0 / radius, radius * angle
    return from_pieces([(straight, 0, 0), (arc_len, k, k), (straight, 0, 0),
                        (arc_len, -k, -k), (straight, 0, 0)], ds)


def country_road(ds: float = DEFAULT_DS) -> Path:
    """Mixed route: clothoid transitions into R=60 (right) and R=40 (left) curves."""
    t = 15.0
    k1, k2 = 1 / 60.0, -1 / 40.0
    return from_pieces([
        (40, 0, 0), (t, 0, k1), (60, k1, k1), (t, k1, 0), (30, 0, 0),
        (t, 0, k2), (45, k2, k2), (t, k2, 0), (60, 0, 0),
    ], ds)
