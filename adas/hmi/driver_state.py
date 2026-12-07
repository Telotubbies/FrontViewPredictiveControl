"""Scripted driver signals for the DMS / HMI models [SIM-SURROGATE].

A real driver-monitoring system is a camera (eyes on road) plus a hands-on / steering-torque
sensor. Neither exists in the surrogate, so a scenario feeds `DriverSignals` directly through a
timed script of events. These values are model INPUTS, never measurements of the plant.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class DriverSignals:
    """One DMS sample: hands on the wheel, eyes on the road, wheel torque, responsiveness."""
    hands_on: bool
    eyes_on_road: bool
    torque_nm: float
    responsive: bool


# One scripted event: the field takes `value` on the half-open interval [t_start, t_end).
DriverEvent = tuple[float, float, str, bool | float]
DriverScript = tuple[DriverEvent, ...]

DEFAULT_SIGNALS = DriverSignals(True, True, 0.0, True)


def signals_at(script: DriverScript, t: float) -> DriverSignals:
    """Signals at time t. When event windows overlap, the later event in the tuple wins."""
    sig = DEFAULT_SIGNALS
    for t_start, t_end, field, value in script:
        if t_start <= t < t_end:
            sig = replace(sig, **{field: value})
    return sig
