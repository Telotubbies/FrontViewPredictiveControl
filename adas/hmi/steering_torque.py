"""Driver steering-wheel torque from the driver/command angle mismatch, and override detection.

[SIM-SURROGATE] There is no torque sensor in the surrogate: the driver's wheel torque is inferred
from the intended road-wheel angle versus the command that is being applied.

    torque = K_drv * (delta_driver - delta_cmd) * steering_ratio, saturated to +/- torque_max

Sign follows the CARLA-style frame (delta > 0 steers right), so a driver asking for more right
angle than the command yields positive torque. K_drv, the steering ratio, the saturation and the
override hold time are PROPOSED values, not measured.

Override: |torque| >= T_override continuously for >= t_ovr while the system is engaged. Release
is immediate when the torque falls back below T_override (no release hysteresis is modelled).
UN R79 rev4 (as read) bounds the force the driver must apply at the steering control to override
the system at 50 N; with a wheel radius of 0.19 m (PROPOSED) that is 9.5 Nm, so T_override must
stay below it - tests/test_hmi.py asserts this.
"""
from __future__ import annotations

from dataclasses import dataclass

from adas.core.mathutil import clamp


@dataclass(frozen=True, slots=True)
class TorqueConfig:
    k_drv: float = 2.0             # [Nm/rad] PROPOSED
    steering_ratio: float = 15.5   # [-] PROPOSED
    torque_max: float = 6.0        # [Nm] saturation of the estimate, PROPOSED
    t_override: float = 3.0        # [Nm] PROPOSED, must be < 50 N * wheel radius = 9.5 Nm
    t_ovr: float = 0.2             # [s] PROPOSED hold time above t_override
    wheel_radius: float = 0.19     # [m] PROPOSED (converts torque to force at the rim)


@dataclass(frozen=True, slots=True)
class OverrideMemory:
    t_over: float = 0.0            # [s] |torque| continuously >= t_override while engaged


@dataclass(frozen=True, slots=True)
class OverrideOutput:
    torque_nm: float
    override: bool
    t_over: float


def steering_torque(delta_driver: float, delta_cmd: float, cfg: TorqueConfig) -> float:
    """Estimated driver wheel torque [Nm], positive to the right, saturated to +/- torque_max."""
    raw = cfg.k_drv * (delta_driver - delta_cmd) * cfg.steering_ratio
    return clamp(raw, -cfg.torque_max, cfg.torque_max)


def override_detect(torque_nm: float, engaged: bool, mem: OverrideMemory, cfg: TorqueConfig,
                    dt: float) -> tuple[OverrideOutput, OverrideMemory]:
    """Override flag after the torque has stayed above T_override for t_ovr. Pure."""
    if not engaged:
        return OverrideOutput(torque_nm, False, 0.0), OverrideMemory()
    t_over = mem.t_over + dt if abs(torque_nm) >= cfg.t_override else 0.0
    active = t_over >= cfg.t_ovr - 1e-9
    return OverrideOutput(torque_nm, active, t_over), OverrideMemory(t_over)
