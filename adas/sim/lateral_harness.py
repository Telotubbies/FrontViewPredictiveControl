"""Minimal closed loop for lateral-controller tests: plant + path + controller + speed hold."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from adas.control.common import LateralInput, make_lateral_input
from adas.core.types import ActuatorCmd, LateralCmd, VehicleParams
from adas.road.path import Path
from adas.vehicle.plant import PlantState, plant_step

LateralFn = Callable[[LateralInput], LateralCmd]
SPEED_HOLD_GAIN = 1.0  # [1/s] proportional speed hold used only by this harness


@dataclass(frozen=True)
class LateralTrace:
    t: np.ndarray
    e_y: np.ndarray
    e_psi: np.ndarray
    delta: np.ndarray
    v: np.ndarray
    s: np.ndarray
    ok: np.ndarray


def initial_state_on_path(path: Path, p: VehicleParams, s0: float, e_y0: float, v0: float,
                          e_psi0: float = 0.0) -> PlantState:
    """Place the REAR AXLE at (s0, e_y0) with heading error e_psi0."""
    pt = path.point_at(s0)
    xr = pt.x - e_y0 * math.sin(pt.psi)
    yr = pt.y + e_y0 * math.cos(pt.psi)
    psi = pt.psi + e_psi0
    return PlantState(x=xr + p.l_r * math.cos(psi), y=yr + p.l_r * math.sin(psi), psi=psi, v=v0)


def run_lateral(controller: LateralFn, path: Path, p: VehicleParams, state: PlantState,
                v_ref: float, t_end: float, dt: float = 0.05) -> LateralTrace:
    rows = []
    s_hint = None
    for _ in range(int(round(t_end / dt))):
        inp = make_lateral_input(state, path, p, s_hint)
        s_hint = inp.rear.s
        if s_hint >= path.length - 1.0:
            break
        cmd = controller(inp)
        rows.append((state.t, inp.rear.e_y, inp.rear.e_psi, state.delta, state.v, s_hint, cmd.ok))
        accel = SPEED_HOLD_GAIN * (v_ref - state.v)
        state = plant_step(state, ActuatorCmd(cmd.delta, accel), p, dt)
    cols = list(zip(*rows))
    return LateralTrace(*(np.array(c) for c in cols))
