"""Arc-length reference path built from piecewise-constant curvature segments.

Each segment [s_i, s_{i+1}] is an exact circular arc (or line) with curvature k_i,
so straights and arcs are represented exactly and clothoids to O(ds) in curvature.
Convention: CARLA left-handed frame; psi measured from +x toward +y; kappa > 0 is a
right turn (psi increasing); right normal n = (-sin psi, cos psi); e_y = (p - r).n
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from adas.core.mathutil import require_finite, wrap_angle

_K_EPS = 1e-12
_NEWTON_ITERS = 8
_HINT_WINDOW_M = 25.0


@dataclass(frozen=True, slots=True)
class PathPoint:
    s: float
    x: float
    y: float
    psi: float
    kappa: float


@dataclass(frozen=True, slots=True)
class Frenet:
    s: float
    e_y: float
    e_psi: float
    kappa: float
    psi_ref: float


def _arc(x0: float, y0: float, psi0: float, k: float, d: float) -> tuple[float, float, float]:
    """Exact pose after travelling d along constant curvature k."""
    if abs(k) < _K_EPS:
        return x0 + d * math.cos(psi0), y0 + d * math.sin(psi0), psi0
    psi1 = psi0 + k * d
    return (x0 + (math.sin(psi1) - math.sin(psi0)) / k,
            y0 - (math.cos(psi1) - math.cos(psi0)) / k,
            psi1)


@dataclass(frozen=True)
class Path:
    s: np.ndarray      # node arc lengths, shape (n,)
    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray    # unwrapped node headings
    k: np.ndarray      # segment curvature, shape (n-1,)

    @property
    def length(self) -> float:
        return float(self.s[-1])

    @staticmethod
    def from_curvature(kappa_fn: Callable[[float], float], length: float, ds: float = 0.5,
                       x0: float = 0.0, y0: float = 0.0, psi0: float = 0.0) -> "Path":
        if not (length > 0.0 and ds > 0.0):
            raise ValueError("Path: length and ds must be > 0")
        n_seg = max(1, int(math.ceil(length / ds - 1e-9)))
        s = np.linspace(0.0, length, n_seg + 1)
        k = np.empty(n_seg)
        xs, ys, ps = [x0], [y0], [psi0]
        for i in range(n_seg):
            ki = float(kappa_fn(0.5 * (s[i] + s[i + 1])))
            require_finite("Path curvature", ki)
            k[i] = ki
            xi, yi, pi = _arc(xs[-1], ys[-1], ps[-1], ki, s[i + 1] - s[i])
            xs.append(xi)
            ys.append(yi)
            ps.append(pi)
        arrays = [s, np.array(xs), np.array(ys), np.array(ps), k]
        for a in arrays:
            a.setflags(write=False)
        return Path(*arrays)

    def _seg(self, s: float) -> int:
        return int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.k) - 1))

    def kappa_at(self, s: float) -> float:
        return float(self.k[self._seg(s)])

    def point_at(self, s: float) -> PathPoint:
        s_c = float(np.clip(s, 0.0, self.length))
        i = self._seg(s_c)
        x, y, psi = _arc(self.x[i], self.y[i], self.psi[i], self.k[i], s_c - self.s[i])
        return PathPoint(s_c, x, y, psi, float(self.k[i]))

    def kappa_profile(self, s0: float, ds: float, n: int) -> np.ndarray:
        """Vectorised kappa_at(s0 + j ds), j = 0..n-1 (same segment rule as _seg)."""
        idx = np.searchsorted(self.s, s0 + ds * np.arange(n), side="right") - 1
        return self.k[np.clip(idx, 0, len(self.k) - 1)].astype(float)

    def _project_segment(self, i: int, px: float, py: float) -> tuple[float, float, float, float]:
        """Newton projection onto segment i. Returns (sigma, dist2, e_y, psi_ref)."""
        x0, y0, p0, k = self.x[i], self.y[i], self.psi[i], self.k[i]
        seg_len = self.s[i + 1] - self.s[i]
        sig = float(np.clip((px - x0) * math.cos(p0) + (py - y0) * math.sin(p0), 0.0, seg_len))
        for _ in range(_NEWTON_ITERS):
            rx, ry, ps = _arc(x0, y0, p0, k, sig)
            dx, dy = px - rx, py - ry
            f = dx * math.cos(ps) + dy * math.sin(ps)
            df = -1.0 + k * (-dx * math.sin(ps) + dy * math.cos(ps))
            if abs(df) < 1e-9:
                break
            sig = float(np.clip(sig - f / df, 0.0, seg_len))
        rx, ry, ps = _arc(x0, y0, p0, k, sig)
        dx, dy = px - rx, py - ry
        return sig, dx * dx + dy * dy, -dx * math.sin(ps) + dy * math.cos(ps), ps

    def stations(self, x: float, y: float, tol: float = 4.0) -> tuple[float, ...]:
        """Ascending stations of each pass of the path near (x, y): one per lap.

        A pass is a local minimum of the distance; only those within `tol` of the smallest
        count: one lane width, so a lap driven one lane over is still a pass. Minima closer than _HINT_WINDOW_M
        along s are one pass (nearest kept).
        """
        require_finite("Path.stations", x, y)
        d2 = (self.x - x) ** 2 + (self.y - y) ** 2
        lo = np.concatenate(([np.inf], d2[:-1]))
        hi = np.concatenate((d2[1:], [np.inf]))
        found = []
        for j in np.flatnonzero((d2 <= lo) & (d2 < hi)):
            sig, dist2, i = min(((*self._project_segment(i, x, y)[:2], i)
                                 for i in (j - 1, j) if 0 <= i < len(self.k)),
                                key=lambda t: t[1])
            found.append((float(self.s[i] + sig), dist2))
        passes: list[tuple[float, float]] = []
        for s, dist2 in sorted(found):
            if passes and s - passes[-1][0] < _HINT_WINDOW_M:
                if dist2 < passes[-1][1]:
                    passes[-1] = (s, dist2)
            else:
                passes.append((s, dist2))
        best = min(d for _, d in passes)
        return tuple(s for s, d in passes if math.sqrt(d) <= math.sqrt(best) + tol)

    def project(self, x: float, y: float, psi: float, s_hint: float | None = None) -> Frenet:
        require_finite("Path.project", x, y, psi)
        if s_hint is None:
            lo, hi = 0, len(self.s)
        else:
            lo = int(np.searchsorted(self.s, s_hint - _HINT_WINDOW_M))
            hi = int(np.searchsorted(self.s, s_hint + _HINT_WINDOW_M)) + 1
            lo = min(lo, len(self.s) - 1)
        d2 = (self.x[lo:hi] - x) ** 2 + (self.y[lo:hi] - y) ** 2
        j = lo + int(np.argmin(d2))
        best = None
        for i in (j - 1, j):
            if 0 <= i < len(self.k):
                sig, dist2, e_y, ps = self._project_segment(i, x, y)
                if best is None or dist2 < best[1]:
                    best = (i, dist2, e_y, ps, sig)
        i, _, e_y, ps, sig = best
        return Frenet(float(self.s[i] + sig), e_y, wrap_angle(psi - ps), float(self.k[i]), ps)
