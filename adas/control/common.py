"""Shared lateral-control input: Frenet errors at rear and front axle, from a plant/estimator state."""
from __future__ import annotations

from dataclasses import dataclass

from adas.core.types import VehicleParams
from adas.road.path import Frenet, Path
from adas.vehicle.plant import PlantState, front_axle_pose, rear_axle_pose


@dataclass(frozen=True, slots=True)
class LateralInput:
    rear: Frenet          # errors of the rear-axle point (kinematic model reference)
    front: Frenet         # errors of the front-axle point (Stanley reference)
    x_rear: float
    y_rear: float
    psi: float
    v: float
    delta_meas: float     # measured road-wheel angle [rad]
    path: Path


def make_lateral_input(s: PlantState, path: Path, p: VehicleParams,
                       s_hint: float | None = None) -> LateralInput:
    xr, yr, psi = rear_axle_pose(s, p)
    xf, yf, _ = front_axle_pose(s, p)
    rear = path.project(xr, yr, psi, s_hint)
    front = path.project(xf, yf, psi, None if s_hint is None else s_hint + p.wheelbase)
    return LateralInput(rear, front, xr, yr, psi, s.v, s.delta, path)
