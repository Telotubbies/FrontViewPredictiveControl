"""Speed tracking: feed-forward (reference accel + resistance model) + PI with anti-windup (§5.2)."""
from __future__ import annotations

from dataclasses import dataclass

from adas.core.mathutil import clamp, require_finite
from adas.core.types import LongitudinalCmd, LonSource, VehicleParams


@dataclass(frozen=True, slots=True)
class SpeedCtlConfig:
    kp: float = 0.8               # [1/s]
    ki: float = 0.25              # [1/s^2]
    i_max: float = 1.0            # integral contribution bound [m/s^2]
    a_min: float = -3.5           # nominal (comfort) range; arbitration applies the envelope too
    a_max: float = 2.0
    use_resistance_ff: bool = True


@dataclass(frozen=True, slots=True)
class SpeedCtlMemory:
    integral: float = 0.0         # integral term in [m/s^2] (already multiplied by ki)


def resistance_ff(v: float, p: VehicleParams) -> float:
    """Model of drag + rolling resistance (same structure as the plant; parameters may differ)."""
    return p.drag_coeff * v * v + (p.rolling_accel if v > 0.0 else 0.0)


def kinematic_to_command(a_kin: float, v: float, p: VehicleParams) -> float:
    """Feature demands (ACC, AEB, MRM) are KINEMATIC accelerations (dv/dt wanted); the actuator
    command must also overcome resistance. Without this, ACC's steady gap error = resistance/k1
    (measured 0.59 m at 15 m/s). For braking it is conservative to omit (drag helps), so the
    arbiter applies it to every source uniformly and never below the envelope minimum."""
    return a_kin + resistance_ff(v, p)


def speed_step(v_ref: float, a_ref: float, v: float, dt: float, mem: SpeedCtlMemory,
               p: VehicleParams, cfg: SpeedCtlConfig) -> tuple[LongitudinalCmd, SpeedCtlMemory]:
    require_finite("speed_step", v_ref, a_ref, v, dt)
    e = v_ref - v
    ff = a_ref + (resistance_ff(v, p) if cfg.use_resistance_ff else 0.0)
    unsat = ff + cfg.kp * e + mem.integral
    a = clamp(unsat, cfg.a_min, cfg.a_max)
    # conditional integration: freeze when saturated and the error would deepen saturation
    saturated_same_dir = (unsat > cfg.a_max and e > 0.0) or (unsat < cfg.a_min and e < 0.0)
    integral = mem.integral if saturated_same_dir else clamp(mem.integral + cfg.ki * e * dt,
                                                             -cfg.i_max, cfg.i_max)
    if v_ref <= 0.0 and v < 0.1:          # standstill: hold, do not wind up against no-reverse
        integral = 0.0
        a = min(a, -0.5)
    return LongitudinalCmd(a, LonSource.SPEED), SpeedCtlMemory(integral)
