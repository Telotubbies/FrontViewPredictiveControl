"""Closed loop for longitudinal tests: ego plant on a straight road + a 1-D scripted lead vehicle."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from adas.core.types import ActuatorCmd, VehicleParams
from adas.vehicle.plant import PlantState, plant_step


@dataclass(frozen=True, slots=True)
class LonObs:
    t: float
    v_ego: float
    a_ego: float
    gap: float | None            # bumper-to-bumper gap to the lead, None if no lead
    v_lead: float
    a_lead: float


LeadAccelFn = Callable[[float, float], float]     # (t, v_lead) -> commanded lead accel
PolicyFn = Callable[[LonObs], float]              # obs -> ego accel command


@dataclass(frozen=True)
class LonTrace:
    t: np.ndarray
    v: np.ndarray
    a_cmd: np.ndarray
    gap: np.ndarray              # nan when no lead
    v_lead: np.ndarray
    collided: bool


def run_longitudinal(policy: PolicyFn, p: VehicleParams, v0: float, t_end: float,
                     lead_gap0: float | None = None, lead_v0: float = 0.0,
                     lead_accel: LeadAccelFn | None = None, dt: float = 0.05) -> LonTrace:
    state = PlantState(x=0.0, y=0.0, psi=0.0, v=v0)
    x_lead = None if lead_gap0 is None else lead_offset_for_gap(p, lead_gap0)  # lead rear bumper
    v_l, a_l = lead_v0, 0.0
    rows, collided = [], False
    for _ in range(int(round(t_end / dt))):
        gap = None if x_lead is None else x_lead - _front_bumper(state, p)
        obs = LonObs(state.t, state.v, state.a, gap, v_l, a_l)
        a_cmd = policy(obs)
        rows.append((state.t, state.v, a_cmd, np.nan if gap is None else gap, v_l))
        if gap is not None and gap <= 0.0:
            collided = True
            break
        state = plant_step(state, ActuatorCmd(0.0, a_cmd), p, dt)
        if x_lead is not None:
            a_l = lead_accel(state.t, v_l) if lead_accel else 0.0
            if v_l + a_l * dt < 0.0:
                a_l = -v_l / dt
            x_lead += v_l * dt + 0.5 * a_l * dt * dt
            v_l = max(0.0, v_l + a_l * dt)
    cols = list(zip(*rows))
    return LonTrace(*(np.array(c) for c in cols), collided=collided)


def _front_bumper(s: PlantState, p: VehicleParams) -> float:
    """Ego front bumper x (state x is the CoG; overhang split evenly beyond the axles)."""
    overhang = 0.5 * (p.length - p.wheelbase)
    return s.x + p.l_f + overhang


def lead_offset_for_gap(p: VehicleParams, gap: float) -> float:
    """CoG x=0 ego -> lead rear-bumper x for a given initial gap."""
    return gap + _front_bumper(PlantState(x=0.0, y=0.0, psi=0.0, v=0.0), p)
