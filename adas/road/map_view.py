"""Curvature-map views used by the map consumers (MPC preview, curve speed envelope) [SIM-SURROGATE].

The consumers need only `kappa_at(s)` and `kappa_profile(s0, ds, n)`. Three views share that
interface:
  * the ground-truth `Path` itself (loc_mode="gt", the regression baseline);
  * `FaultyMap` - a wrong prior map for map-error injection: station offset `ds` (the map places
    every feature `ds` metres later than the road) and curvature scale `kappa_scale`;
  * `ConstantCurvatureMap` - the fallback when the localization/map is NOT trusted: a
    constant-curvature road built from the camera's curvature, so no map preview is consumed.

Station convention: a consumer asks the map at the vehicle's ESTIMATED station.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class CurvatureMap(Protocol):
    def kappa_at(self, s: float) -> float: ...

    def kappa_profile(self, s0: float, ds: float, n: int) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class ConstantCurvatureMap:
    kappa: float

    def kappa_at(self, s: float) -> float:
        return float(self.kappa)

    def kappa_profile(self, s0: float, ds: float, n: int) -> np.ndarray:
        return np.full(int(n), float(self.kappa))


@dataclass(frozen=True, slots=True)
class FaultyMap:
    """Prior map with a static error from station s_from on:
    kappa_map(s) = kappa_road(s) for s < s_from, kappa_scale * kappa_road(s - ds) otherwise."""
    base: CurvatureMap
    ds: float = 0.0
    kappa_scale: float = 1.0
    s_from: float = -np.inf

    def kappa_at(self, s: float) -> float:
        if s < self.s_from:
            return float(self.base.kappa_at(s))
        return self.kappa_scale * self.base.kappa_at(s - self.ds)

    def kappa_profile(self, s0: float, ds: float, n: int) -> np.ndarray:
        good = self.base.kappa_profile(s0, ds, n)
        bad = self.kappa_scale * self.base.kappa_profile(s0 - self.ds, ds, n)
        st = s0 + ds * np.arange(int(n))
        return np.where(st < self.s_from, good, bad)


def map_with_faults(base: CurvatureMap, ds: float, kappa_scale: float,
                    s_from: float = -np.inf) -> CurvatureMap:
    """Return `base` unchanged when there is no fault (keeps GT-mode bit-identical)."""
    if ds == 0.0 and kappa_scale == 1.0:
        return base
    return FaultyMap(base, ds, kappa_scale, s_from)
