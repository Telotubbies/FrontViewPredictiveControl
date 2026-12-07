"""Control arbiter (STATE_CONTROL_DESIGN §5, ARB-01/02, CTL-07) - the single writer.

Per tick it returns EXACTLY ONE ActuatorCmd (None only in SHUTDOWN). Longitudinal:
    a_nom   = comfort( min(a_speed, cmd(a_acc), cmd(a_signal)) )                (nominal sources only)
    a       = min(a_nom, cmd(a_mrm_ramp), cmd(a_aeb))  over ACTIVE sources
    a       = physical(a)                                        (always last)
Feature demands (ACC, AEB, MRM) are kinematic; cmd(.) = kinematic_to_command. AEB is never
raised by any other source because min() can only lower it and the comfort clamp does not see it.
Lateral: highest-priority available source for the state; output rate-limited from the previous
command (bumpless, |d delta| <= delta_rate_max dt) and magnitude-clamped by delta_limit(v).

States:
  INIT      delta 0, brake a_hold, hand brake
  STANDBY   driver passthrough (delta_driver, a_driver); AEB still min'd in (AEB is orthogonal)
  ENGAGED   lat: MPC > LQR > PP > hold;   lon: speed/ACC/AEB
  DEGRADED  lat: PP > LQR > hold (MPC not trusted); lon: speed/ACC/AEB (v_deg cap upstream)
  MRM       lat: MPC > PP > LQR > hold;   lon: monotone ramp to a_mrm, min with ACC and AEB
  SAFE_STOP hold delta, a_hold, hand brake
  FAULT     hold delta_prev (no steering motion), min(a_fault, AEB) (bypasses comfort), hand brake
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from adas.control.longitudinal import kinematic_to_command
from adas.core.types import ActuatorCmd, LatSource, VehicleParams
from adas.safety.envelope import (EnvelopeConfig, comfort_accel, comfort_delta,
                                  jerk_window_ticks, physical_accel, physical_delta)
from adas.supervisor.statechart import SupState

S = SupState
LAT_PRIORITY: dict[SupState, tuple[LatSource, ...]] = {
    S.ENGAGED: (LatSource.MPC, LatSource.LQR, LatSource.PURE_PURSUIT),
    S.DEGRADED: (LatSource.PURE_PURSUIT, LatSource.LQR),
    S.MRM: (LatSource.MPC, LatSource.PURE_PURSUIT, LatSource.LQR),
}


@dataclass(frozen=True, slots=True)
class ArbiterConfig:
    a_mrm: float = -3.0
    j_mrm: float = 3.0              # [m/s^3] MRM ramp rate
    a_hold: float = -3.0            # standstill / INIT / SAFE_STOP brake
    a_fault: float = -6.0           # FAULT last-resort (bypasses comfort, inside -mu g)


@dataclass(frozen=True, slots=True)
class ArbiterInputs:
    state: SupState
    v: float
    lat: dict[LatSource, float]     # available lateral candidates (finite, ok=True only)
    a_speed: float | None           # speed controller (command space), None if not running
    a_acc_kin: float | None = None
    a_aeb_kin: float | None = None  # None when AEB is not braking
    delta_driver: float = 0.0
    a_driver: float = 0.0
    lat_emergency: bool = False     # emergency steering (EVADE): bypasses the comfort jerk limit
    indicator: str = "NONE"         # lamp requests, passed through to the single command
    hazard: bool = False
    a_signal_kin: float | None = None   # red/yellow stop demand (kinematic), nominal states only


@dataclass(frozen=True, slots=True)
class ArbiterMemory:
    delta_prev: float = 0.0
    accel_prev: float = 0.0
    lat_source: LatSource = LatSource.HOLD
    a_mrm_ramp: float | None = None
    delta_hist: tuple[float, ...] = ()   # applied steering of the last W ticks (oldest first)


@dataclass(frozen=True, slots=True)
class ArbiterOutput:
    cmd: ActuatorCmd | None
    lat_source: LatSource
    lon_source: str
    switched: bool                  # lateral source changed this tick (bumpless init upstream)


def _pick_lat(state: SupState, lat: dict[LatSource, float]) -> tuple[LatSource, float | None]:
    for src in LAT_PRIORITY.get(state, ()):
        d = lat.get(src)
        if d is not None and math.isfinite(d):
            return src, d
    return LatSource.HOLD, None


def _lon(inp: ArbiterInputs, mem: ArbiterMemory, dt: float, p: VehicleParams,
         env: EnvelopeConfig, cfg: ArbiterConfig) -> tuple[float, str, float | None]:
    v = inp.v
    st = inp.state
    aeb = kinematic_to_command(inp.a_aeb_kin, v, p) if inp.a_aeb_kin is not None else None
    if st is S.FAULT:
        if aeb is not None and aeb < cfg.a_fault:   # AEB is never overridden (P3)
            return aeb, "AEB", None
        return cfg.a_fault, "FAULT", None
    if st in (S.INIT, S.SAFE_STOP):
        return min(cfg.a_hold, aeb) if aeb is not None else cfg.a_hold, "HOLD", None
    if st is S.MRM:
        start = mem.a_mrm_ramp if mem.a_mrm_ramp is not None else min(mem.accel_prev, 0.0)
        ramp = max(cfg.a_mrm, start - cfg.j_mrm * dt)   # monotone non-increasing to a_mrm
        a, src = ramp, "MRM"
        if inp.a_acc_kin is not None:                  # never brake LESS than ACC wants
            acc = kinematic_to_command(inp.a_acc_kin, v, p)
            if acc < a:
                a, src = acc, "ACC"
        if aeb is not None and aeb < a:
            a, src = aeb, "AEB"
        return a, src, ramp
    if st is S.STANDBY:
        a, src = inp.a_driver, "DRIVER"
    else:  # ENGAGED / DEGRADED
        nominal = [(inp.a_speed, "SPEED")] if inp.a_speed is not None else []
        if inp.a_acc_kin is not None:
            nominal.append((kinematic_to_command(inp.a_acc_kin, v, p), "ACC"))
        if inp.a_signal_kin is not None:
            nominal.append((kinematic_to_command(inp.a_signal_kin, v, p), "SIGNAL"))
        a, src = min(nominal) if nominal else (cfg.a_hold, "HOLD")
        a = comfort_accel(a, mem.accel_prev, dt, env)
    if aeb is not None and aeb < a:
        a, src = aeb, "AEB"
    return a, src, None


def arbiter_step(inp: ArbiterInputs, mem: ArbiterMemory, dt: float, p: VehicleParams,
                 env: EnvelopeConfig, cfg: ArbiterConfig) -> tuple[ArbiterOutput, ArbiterMemory]:
    if inp.state is S.SHUTDOWN:
        return ArbiterOutput(None, LatSource.HOLD, "NONE", False), mem
    a, lon_src, ramp = _lon(inp, mem, dt, p, env, cfg)
    a = physical_accel(a, p)
    if inp.state is S.FAULT or inp.state is S.SAFE_STOP:
        src, delta = LatSource.HOLD, mem.delta_prev          # hold: no steering motion
    elif inp.state is S.INIT:
        src, delta = LatSource.HOLD, physical_delta(0.0, mem.delta_prev, inp.v, dt, p, env)
    elif inp.state is S.STANDBY:
        src = LatSource.DRIVER
        delta = physical_delta(inp.delta_driver, mem.delta_prev, inp.v, dt, p, env)
    else:
        src, target = _pick_lat(inp.state, inp.lat)
        target = mem.delta_prev if target is None else target
        if inp.state in (S.ENGAGED, S.DEGRADED) and not inp.lat_emergency:
            w = jerk_window_ticks(dt, env)
            start = mem.delta_hist[0] if len(mem.delta_hist) >= w else None
            target = comfort_delta(target, mem.delta_prev, start, inp.v, p, env)
        delta = physical_delta(target, mem.delta_prev, inp.v, dt, p, env)
    hand_brake = inp.state in (S.INIT, S.SAFE_STOP, S.FAULT)
    cmd = ActuatorCmd(delta, a, hand_brake, inp.indicator, inp.hazard)
    switched = src is not mem.lat_source
    return (ArbiterOutput(cmd, src, lon_src, switched),
            ArbiterMemory(delta, a, src, ramp if inp.state is S.MRM else None,
                          (mem.delta_hist + (delta,))[-jerk_window_ticks(dt, env):]))
