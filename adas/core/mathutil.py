"""Small numeric helpers. Pure functions, no state."""
from __future__ import annotations

import math


def wrap_angle(a: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def clamp(x: float, lo: float, hi: float) -> float:
    if lo > hi:
        raise ValueError(f"clamp: lo ({lo}) > hi ({hi})")
    return lo if x < lo else hi if x > hi else x


def rate_limit(prev: float, target: float, max_step: float) -> float:
    """Move from prev toward target by at most max_step (max_step >= 0)."""
    if max_step < 0.0:
        raise ValueError("rate_limit: max_step must be >= 0")
    return prev + clamp(target - prev, -max_step, max_step)


def require_finite(name: str, *values: float) -> None:
    for v in values:
        if not math.isfinite(v):
            raise ValueError(f"{name}: non-finite value {v!r}")
