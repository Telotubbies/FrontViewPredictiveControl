"""Closed-loop surrogate runner (ADAS_IMPLEMENTATION_PLAN M8) [SIM-SURROGATE].

This module is THE WORLD, not the stack: scenario setup, plant integration (truth), scripted
actor kinematics, truth collision/gap, path-end truncation and logging. One tick here is
  truth -> WorldObs -> pipeline.stack_step -> apply cmd to the plant -> actors -> collision -> log.
The per-tick ADAS stack itself (sensors, lane tracker, localization, features, monitors,
supervisor, arbiter) lives in adas/sim/pipeline.py, so the CARLA bridge drives the same code.

Privileged ground truth is used ONLY in sensors.py (measurements), in the WorldObs built here
for logging/metrics and collision detection (PER-01), and for the plant. Known simplifications
(stated, not hidden):
  * actors are scripted, not reactive; the driver model is a speed hold + scripted steering;
  * the measured wall time is logged as `wall` (the monitor's compute_time is 0 for
    determinism, see pipeline.py);
  * `state` is the POST-transition supervisor state; `state_pre` is the state at the start of
    the tick (before supervisor_step), which is the antecedent metric P6 needs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from adas.control.common import LateralInput, make_lateral_input
from adas.core.types import ActuatorCmd, DriverInput, ObjectKind, VehicleParams
from adas.hmi.driver_state import signals_at
from adas.safety.shield import ShieldInput, shield_step
from adas.sim.lateral_harness import initial_state_on_path
from adas.sim.pipeline import (NO_SIGNAL, StackConfig, StackOutput, StackSetup, WorldObs, stack_init,
                               stack_setup, stack_step)
from adas.sim.scenario import Scenario
from adas.sim.sensors import ActorTruth, rear_lateral_speed
from adas.vehicle.plant import PlantState, plant_step

EGO_S0 = 5.0                 # [m] rear-axle start station
PATH_END_MARGIN = 5.0        # [m]
DRIVER_SPEED_GAIN = 0.5      # [1/s] driver-model speed hold (STANDBY / MANUAL)
LOC_RNG_STREAM = 7           # separate noise stream: GT-mode runs stay bit-identical


@dataclass(frozen=True, slots=True)
class RunConfig(StackConfig):
    """Stack configuration plus the truth-plant fields the stack must not see."""
    plant_p: VehicleParams | None = None      # truth plant (None = same as p; robustness sweep)


@dataclass
class RunLog:
    scenario: str
    seed: int
    dt: float
    rows: dict[str, list] = field(default_factory=dict)
    truncated: bool = False                  # path ended before t_end
    collided: bool = False
    meta: dict[str, object] = field(default_factory=dict)   # run values, e.g. s0_prior

    def add(self, **kw) -> None:
        for k, v in kw.items():
            self.rows.setdefault(k, []).append(v)

    def col(self, name: str) -> np.ndarray:
        return np.asarray(self.rows.get(name, []))


@dataclass
class _Actor:
    track_id: int
    s_rear: float
    v: float
    a: float
    l: float
    spec: object


def _active(intervals: tuple[tuple[float, float], ...], t: float) -> bool:
    return any(t0 <= t < t1 for t0, t1 in intervals)


def _driver_input(sc: Scenario, t: float, dt: float) -> DriverInput:
    flags = {ev.field_name: True for ev in sc.driver
             if ev.t - 1e-9 <= t < ev.t + max(ev.duration, dt) - 1e-9}
    return DriverInput(**flags)


def _bumper_stations(s_rear_axle: float, p: VehicleParams) -> tuple[float, float]:
    overhang = 0.5 * (p.length - p.wheelbase)
    return s_rear_axle + p.wheelbase + overhang, s_rear_axle - overhang


def _truth_gap_and_collision(actors: list[_Actor], s_front: float, s_back: float,
                             ego_l: float, p: VehicleParams) -> tuple[float, bool]:
    gap, hit = math.inf, False
    for a in actors:
        lat_overlap = abs(a.l - ego_l) < 0.5 * (a.spec.width + p.width)
        if not lat_overlap:
            continue
        if a.s_rear < s_front and a.s_rear + a.spec.length > s_back:
            hit = True
        if a.s_rear >= s_front - 1e-9:
            gap = min(gap, a.s_rear - s_front)
        elif a.s_rear + a.spec.length > s_back:
            gap = min(gap, 0.0)
    return gap, hit


def _lateral_rate(lateral, t: float, dt: float) -> float:
    """d l / d t of a scripted actor (central difference over one tick; + = to the right)."""
    return (lateral(t + dt) - lateral(max(t - dt, 0.0))) / (t + dt - max(t - dt, 0.0))


def _world_obs(sc: Scenario, k: int, t: float, dt: float, truth: LateralInput,
               plant: PlantState, plant_p: VehicleParams, actors: list[_Actor],
               collided: bool) -> WorldObs:
    """One tick of world truth, bundled for the stack (privileged data leaves the runner here)."""
    f = sc.faults
    s_front, s_back = _bumper_stations(truth.rear.s, plant_p)
    exc = "perception: injected" if _active(f.exception, t) else None
    return WorldObs(
        t=t, k=k, truth=truth, v=plant.v, r=plant.r, delta=plant.delta,
        pose=(plant.x, plant.y, plant.psi),
        actors=tuple(ActorTruth(a.track_id, a.s_rear, a.l, a.v, a.a, a.spec.length,
                                a.spec.width, ObjectKind(a.spec.kind),
                                v_l=_lateral_rate(a.spec.lateral, t, dt)) for a in actors),
        signs=sc.signs, poles=sc.poles, s_front=s_front, s_back=s_back,
        ego_l=truth.rear.e_y, collided=collided, driver=_driver_input(sc, t, dt),
        delta_driver=sc.manual_steer(t) if sc.manual_steer is not None else 0.0,
        a_driver=DRIVER_SPEED_GAIN * (sc.v0 - plant.v),
        dms=signals_at(sc.driver_script, t),
        stall=_active(f.frame_stall, t), exception=exc,
        lane_dropout=_active(f.lane_dropout, t), solver_fail=_active(f.solver_fail, t),
        landmark_blackout=_active(f.landmark_blackout, t),
        v_y_rear=rear_lateral_speed(plant.v_y, plant.r, plant_p))


def _advance_actors(actors: list[_Actor], t: float, dt: float) -> None:
    """Scripted actor kinematics (the world's, not the stack's)."""
    for a in actors:
        a.a = a.spec.accel(t, a.v)
        a.v = max(0.0, a.v + a.a * dt)
        a.s_rear += a.v * dt
        a.l = a.spec.lateral(t + dt)


def _hmi_log(out: StackOutput) -> tuple[str, str, bool, bool, float, bool]:
    """HMI/override columns of one row.

    The CARLA bridge logs through this writer with a partial stand-in object, so an absent HMI
    block is logged as the all-NONE/zero state instead of failing the row: what is missing is
    reported as missing, never as a warning. The AEB lead flag is read the same way below.
    """
    hmi = getattr(out, "hmi", None)
    ovr = getattr(out, "override", None)
    return (hmi.level.value if hmi is not None else "NONE",
            hmi.reason.value if hmi is not None else "NONE",
            bool(getattr(out, "rmf", False)), bool(getattr(out, "hazard", False)),
            ovr.torque_nm if ovr is not None else 0.0,
            ovr.override if ovr is not None else False)


def _log_tick(log: RunLog, obs: WorldObs, out: StackOutput, plant: PlantState,
              actor_snap: tuple, writes: int, gap: float, collided: bool) -> None:
    """Append one row: world columns from obs/plant (pre/post step as before), stack from out."""
    truth, cmd, loc = obs.truth.rear, out.cmd, out.loc
    hmi_level, hmi_reason, rmf, hazard, torque, override = _hmi_log(out)
    bsw = getattr(out, "bsw", None)
    sig = getattr(out, "signal", NO_SIGNAL)
    log.add(t=obs.t, state=out.state.value, state_pre=out.state_pre.value,
            tr=out.transition.tid if out.transition else "",
            e_y=truth.e_y, e_psi=truth.e_psi, kappa=truth.kappa, s=truth.s, v=obs.v,
            v_target=out.v_target,
            v_limit=out.v_limit if out.v_limit is not None else math.nan,
            delta_cmd=cmd.delta if cmd else math.nan, delta=plant.delta,
            a_cmd=cmd.accel if cmd else math.nan, a=plant.a,
            a_y=plant.v * plant.r, v_y=plant.v_y, r=plant.r,
            lat_src=out.lat_src.value, lon_src=out.lon_src,
            aeb=out.aeb.level.name,
            aeb_a=out.aeb.accel if out.aeb.accel is not None else math.nan,
            fcw=out.aeb.fcw, acc=out.acc.mode.value, ldw=out.ldw.state.value, tlc=out.ldw.tlc,
            gap=gap, writes=writes, lane_age=out.health.lane_age,
            reasons="|".join(out.health.reasons), wall=out.wall,
            x=obs.pose[0], y=obs.pose[1], psi=obs.pose[2], actors=actor_snap,
            collided=collided,
            lane_ey_m=out.lane.e_y if out.lane is not None else math.nan,
            lane_epsi_m=out.lane.e_psi if out.lane is not None else math.nan,
            lane_kappa_m=out.lane.kappa if out.lane is not None else math.nan,
            s_est=loc.s, loc_var_s=loc.var_s, loc_trust=loc.trusted,
            loc_deg=bool(loc.health and loc.health.degraded),
            loc_lost=bool(loc.health and loc.health.lost), loc_nis=loc.nis, n_lm=loc.n_lm,
            lm_obs=loc.lm_obs, v_m=loc.v_m, r_m=loc.r_m,
            v_y_rear=obs.v_y_rear, e_y_est=loc.e_y,
            beh=out.behavior.state.value if out.behavior is not None else "",
            beh_lane=out.behavior.target_lane if out.behavior is not None else 0,
            beh_dir=out.behavior.direction if out.behavior is not None else 0,
            e_y_ref=out.e_y_ref, indicator_cmd=out.indicator,
            hmi_level=hmi_level, hmi_reason=hmi_reason,
            request_rmf=rmf, hazard_lights=hazard,
            driver_torque=torque, override=override,
            fcw_on=out.aeb.fcw,
            lka_active=bool(getattr(out, "lka_active", False)),
            bsw_left=bsw.left_level if bsw else 0, bsw_right=bsw.right_level if bsw else 0,
            acc_gap_short=bool(getattr(out.acc, "gap_below_2s", False)),
            fcw_lead_unavoidable=getattr(out.aeb, "fcw_lead_violated_unavoidable", False),
            v_ref=getattr(out, "v_ref", math.nan),
            sig_color=sig.color.value, sig_gap=sig.gap, sig_id=sig.light_id,
            sig_stop=math.nan if math.isnan(sig.gap) else obs.s_front + sig.gap, sig_ran_red=sig.ran_red,
            solid_left=getattr(obs, "solid_left", False),
            solid_right=getattr(obs, "solid_right", False))


def _shield_cmd(cmd: ActuatorCmd, obs: WorldObs, actors: list[_Actor]) -> tuple[ActuatorCmd, bool]:
    """shield_step on the truth state (independent of perception); returns (applied, changed)."""
    ahead = [a for a in actors if abs(a.l - obs.ego_l) < 1.4 and a.s_rear >= obs.s_front]
    lead = min(ahead, key=lambda a: a.s_rear, default=None)
    out = shield_step(ShieldInput(
        cmd.delta, cmd.accel, obs.v, obs.truth.rear.e_y, obs.truth.rear.kappa,
        obs.solid_left, obs.solid_right,
        lead.s_rear - obs.s_front if lead else math.nan, lead.v - obs.v if lead else 0.0))
    applied = replace(cmd, delta=out.delta_cmd, accel=out.a_cmd)
    return applied, (applied.delta, applied.accel) != (cmd.delta, cmd.accel)


def run_scenario(sc: Scenario, seed: int = 0, cfg: RunConfig = RunConfig()) -> RunLog:
    if sc.t_end <= 0.0 or cfg.dt <= 0.0:
        raise ValueError("t_end and dt must be > 0")
    cfg = replace(cfg, hmi=replace(cfg.hmi, profile=sc.hmi_profile))   # the scenario's profile
    if sc.v_legal_kmh > 0.0:                        # the scenario's own road limit
        cfg = replace(cfg, rules=replace(cfg.rules, v_legal_max=sc.v_legal_kmh))
    rng = np.random.default_rng(seed)
    rng_loc = np.random.default_rng((seed, LOC_RNG_STREAM))
    plant_p, dt = cfg.plant_p or cfg.p, cfg.dt
    path = sc.road()
    plant = initial_state_on_path(path, plant_p, EGO_S0, sc.e_y0, sc.v0, sc.e_psi0)
    actors = [_Actor(a.track_id, a.s0, a.v0, 0.0, a.lateral(0.0), a) for a in sc.actors]
    log = RunLog(sc.name, seed, dt)

    setup: StackSetup = stack_setup(sc, path)
    s0_true = (make_lateral_input(plant, path, plant_p).rear.s
               if cfg.loc_mode == "est" else math.nan)
    mem = stack_init(setup, cfg, rng_loc, s0_true)
    if cfg.loc_mode == "est":
        log.meta["s0_prior"] = mem.s0_prior

    s_hint, collided = None, False
    for k in range(max(1, int(math.floor(sc.t_end / dt + 1e-9)))):
        t = k * dt
        truth = make_lateral_input(plant, path, plant_p, s_hint)
        s_hint = truth.rear.s
        if s_hint >= path.length - PATH_END_MARGIN:
            log.truncated = True
            break
        actor_snap = tuple((a.track_id, a.s_rear, a.l, a.spec.length, a.spec.width, a.v)
                           for a in actors)
        obs = _world_obs(sc, k, t, dt, truth, plant, plant_p, actors, collided)
        out, mem = stack_step(obs, mem, setup, cfg, rng, rng_loc)
        writes = 0
        shield = None
        if out.cmd is not None:
            applied = out.cmd
            if cfg.shield_in_loop:
                applied, changed = _shield_cmd(out.cmd, obs, actors)
                shield = (applied.delta, applied.accel, changed)
            plant = plant_step(plant, applied, plant_p, dt)
            writes = 1
        _advance_actors(actors, t, dt)
        s_front_n, s_back_n = _bumper_stations(s_hint + plant.v * dt, plant_p)
        gap, hit = _truth_gap_and_collision(actors, s_front_n, s_back_n, obs.ego_l, plant_p)
        collided = collided or hit
        _log_tick(log, obs, out, plant, actor_snap, writes, gap, collided)
        if cfg.shield_in_loop:                    # applied == shield output, logged per tick
            log.add(shield_delta=shield[0] if shield else math.nan,
                    shield_a=shield[1] if shield else math.nan,
                    shield_chg=bool(shield and shield[2]))
    log.collided = collided
    return log
