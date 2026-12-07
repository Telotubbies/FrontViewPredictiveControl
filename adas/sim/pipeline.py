"""Per-tick ADAS stack shared by the surrogate runner and the CARLA bridge [SIM-SURROGATE].

stack_setup() describes the run's map, stack_init() creates the immutable memories and
stack_step() advances them by one tick: WorldObs (what the world measured) -> StackOutput
(command + the values the runner logs) + a new StackMemory. The stack owns perception
(lane measurement, lane tracking, localization EKF + M9), all features, the monitors, the
supervisor and the arbiter (the single writer). It knows nothing about the plant or the
actor kinematics: truth goes in as data, the command comes out, the world applies it.
[SIM-SURROGATE] every model, threshold and noise level here is a surrogate assumption.

One tick, in this order (the order is part of the RNG draw contract - the gt-mode regression
baseline is bit-identical to the pre-refactor runner):
  lane measurement -> lane track -> objects/signs -> localization tick (odometry, landmarks,
  EKF, M9) -> lateral candidates -> AEB -> monitors -> DMS escalation + torque override ->
  supervisor -> TSR -> speed -> ACC -> LDW -> arbiter.
The world applies a non-None command outside this module; the MPC memory takes the APPLIED
command from the arbiter, so a world that applies every non-None cmd stays in sync, and a
world that does not (SHUTDOWN: cmd is None) leaves it untouched.

Driver monitoring / HMI (adas/hmi) is OPT-IN through StackConfig.hmi_enabled (default False).
When enabled, one escalation step runs per tick on the scripted DriverSignals of WorldObs and
one torque-override step runs on the driver/command angle mismatch: a risk-mitigation request
drives the supervisor's MRM guard (hmi_rmf) and latches the hazard lamp through MRM/SAFE_STOP,
an R79 deactivation request hands back through the existing driver_disengage path, and an
override is OR'd into the driver takeover. The legal speed cap (StackConfig.legal_speed_cap)
passes adas.planning.rules.RulesConfig.v_legal_max into the speed planner.

Tactical behaviour (adas/planning) is OPT-IN through StackConfig.behavior_enabled (default
False: the default run draws the same RNG numbers and produces the same columns as before).
When enabled, behaviour_step runs once per tick on the measured objects and, for a lane change
or an evade, a quintic e_y_ref plan is created; the MPC/LQR/Pure-Pursuit then track the moving
reference (e_y - e_y_ref, e_psi - e_psi_ref, kappa + kappa_ref) instead of the lane centre.

Known simplifications (stated, not hidden):
  * object lateral offsets use station differences (straight-road approximation on curves);
  * loc_mode="gt" (baseline): the map consumers read the ground-truth map at the true station.
    loc_mode="est": the prior map (possibly faulty) at the EKF station, gated by the map-trust
    flag; when not trusted they read a constant-curvature map from the camera curvature;
    lateral errors always come from the lane tracker;
  * the surrogate camera stamps t_meas = t - t_lat but its values are the CURRENT truth, so the
    EKF is fed the lane measurement stamped at t (the delayed-update path is unit-tested only);
  * compute_time is passed as 0 to the overrun monitor so runs are deterministic (the measured
    wall time is returned separately in StackOutput.wall).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from adas.arbitration.arbiter import (ArbiterConfig, ArbiterInputs, ArbiterMemory,
                                      arbiter_step)
from adas.control.common import LateralInput
from adas.control.geometric import PurePursuitConfig, pure_pursuit_lane
from adas.control.lateral_mpc import MpcConfig, MpcMemory, mpc_step
from adas.control.longitudinal import SpeedCtlConfig, SpeedCtlMemory, speed_step
from adas.control.lqr import LqrConfig, lqr_step
from adas.core.types import (ActuatorCmd, DriverInput, LaneEstimate, LatSource, ObjectKind,
                             ObjectTrack, VehicleParams)
from adas.features.acc import AccConfig, AccMemory, AccOutput, acc_step
from adas.features.aeb import BRAKING, AebConfig, AebMemory, AebOutput, aeb_step
from adas.features.bsw import BswConfig, BswMemory, BswOutput, bsw_step
from adas.features.ldw import (LdwConfig, LdwMemory, LdwOutput, LkaConfig, LkaMemory, Side,
                               ldw_step, lka_step)
from adas.features.vru_caution import CautionConfig, CautionMemory, CautionOutput, caution_speed
from adas.features.speed_planner import (SpeedPlannerConfig, SpeedRef, curve_speed_envelope,
                                         speed_ref_step, target_speed)
from adas.features.target_selection import (TargetConfig, TargetMemory, nearest_in_path,
                                            select_acc_target)
from adas.features.tsr import TsrConfig, TsrMemory, tsr_reset, tsr_step
from adas.hmi.driver_state import DriverSignals
from adas.hmi.escalation import (HmiConfig, HmiLevel, HmiMemory, HmiOutput, HmiReason,
                                 escalation_step)
from adas.hmi.steering_torque import (OverrideMemory, OverrideOutput, TorqueConfig,
                                      override_detect, steering_torque)
from adas.localization.frenet_ekf import (Landmark, LandmarkObs, LaneObs, LocConfig, LocInputs,
                                         LocMemory, loc_init, loc_step)
from adas.planning.behavior import (BehaviorConfig, BehaviorInputs, BehaviorMemory,
                                    BehaviorOutput, BehaviorState, LaneObject, behavior_step)
from adas.planning.lattice import LatticeConfig, ObsMode, Obstacle, State0
from adas.planning.lattice import plan as lattice_plan
from adas.planning.lane_change import (LaneChangePlan, accel_at, offset_at, plan_lane_change,
                                       planned_lc_ay,
                                       rate_at)
from adas.planning.rules import RulesConfig, legal_speed_ms
from adas.safety.light_plausibility import LightPlausConfig, plaus_step
from adas.planning.signals import (LightColor, SignalConfig, SignalMemory, SignalObs, SignalOutput,
                                   signal_step)
from adas.road.map_view import ConstantCurvatureMap, CurvatureMap, map_with_faults
from adas.road.path import Path
from adas.safety.envelope import EnvelopeConfig
from adas.safety.perception_health import HealthConfig, HealthInputs, HealthState, health_step
from adas.safety.loc_monitor import (LocHealth, LocMonitorConfig, LocMonitorInputs,
                                     LocMonitorMemory, loc_monitor_init, loc_monitor_step)
from adas.safety.monitors import (Health, MonitorConfig, MonitorInputs, MonitorMemory,
                                  monitor_step)
from adas.sim.scenario import KMH, Scenario, Sign
from adas.sim.sensors import (ActorTruth, LandmarkSensorConfig, LaneTrack, OdoConfig,
                              SensorConfig, measure_landmarks, measure_lane, measure_objects,
                              measure_odometry, sign_objects, track_lane)
from adas.supervisor.statechart import SupState, Transition
from adas.supervisor.supervisor import (SupervisorConfig, SupervisorInputs, SupervisorMemory,
                                        supervisor_step)

S = SupState
NOMINAL = (S.ENGAGED, S.DEGRADED)
LOC_MODES = ("gt", "est")
NO_SIGNAL = SignalOutput(None, math.nan, LightColor.UNKNOWN, "", False, False)
# ~80 lattice candidates (2.7 ms); d_ends are offsets from the target lane centre, y right
LATTICE_80 = LatticeConfig(d_ends=(-1.0, 0.0, 1.0), horizons=(2.0, 3.0, 4.0, 5.0),
                           speed_fracs=(1.0, 0.5, 0.25))
LATTICE_V_AT = 1.0       # [s] lattice speed that caps v_target
LATTICE_L_AT = 0.5       # [s] lattice lateral offset used as the reference
PH_LATENCY_NOMINAL_MS = 20.0   # nominal compute latency when the run does not measure it
PH_LUMA, PH_VAR = 120.0, 2000.0  # nominal healthy frame statistics


@dataclass(frozen=True, slots=True)
class StackConfig:
    """Everything that parameterises the stack (RunConfig adds only the truth-plant fields)."""
    dt: float = 0.05
    v_deg: float = 40.0 * KMH                 # DEGRADED speed cap (STATE_CONTROL_DESIGN §3.3)
    p: VehicleParams = VehicleParams()        # controller-side model
    sensors: SensorConfig = SensorConfig()
    monitors: MonitorConfig = MonitorConfig()
    supervisor: SupervisorConfig = SupervisorConfig()
    mpc: MpcConfig = MpcConfig()
    lqr: LqrConfig = LqrConfig()
    pp: PurePursuitConfig = PurePursuitConfig()
    speed_planner: SpeedPlannerConfig = SpeedPlannerConfig()
    speed_ctl: SpeedCtlConfig = SpeedCtlConfig()
    acc: AccConfig = AccConfig()
    aeb: AebConfig = AebConfig()
    ldw: LdwConfig = LdwConfig()
    target: TargetConfig = TargetConfig()
    tsr: TsrConfig = TsrConfig()
    envelope: EnvelopeConfig = EnvelopeConfig()
    arbiter: ArbiterConfig = ArbiterConfig()
    loc_mode: str = "gt"                      # "gt" (baseline) | "est" (EKF + map trust + M9)
    odo: OdoConfig = OdoConfig()
    lm_sensor: LandmarkSensorConfig = LandmarkSensorConfig()
    loc: LocConfig = LocConfig()
    loc_monitor: LocMonitorConfig = LocMonitorConfig()
    cam_gate_ey: float = 0.0         # [m] camera lane vs EKF e_y, see _gate_camera; 0 = off
    behavior_enabled: bool = False            # opt-in tactical planner + lane-change reference
    behavior: BehaviorConfig = BehaviorConfig()
    hmi_enabled: bool = False                 # opt-in DMS escalation + torque-override hand-back
    hmi: HmiConfig = HmiConfig()
    torque: TorqueConfig = TorqueConfig()
    legal_speed_cap: bool = False             # opt-in hard cap from RulesConfig.v_legal_max
    rules: RulesConfig = RulesConfig()
    lka_enabled: bool = False                 # opt-in corrective steering overlay in STANDBY
    lka: LkaConfig = LkaConfig()
    bsw_enabled: bool = False                 # opt-in blind-spot inhibit of lane changes
    bsw: BswConfig = BswConfig()
    measure_compute: bool = False             # M5 sees wall time (real runs; not reproducible)
    signals_enabled: bool = False             # opt-in stop at red/yellow (simulator truth)
    signal: SignalConfig = SignalConfig()
    vru_caution: bool = False                 # opt-in speed cap near narrow road users at the lane edge
    caution_after_cap: bool = False           # opt-in: caution a_ff judged after the lattice cap (no standstill deadlock)
    lattice_enabled: bool = False            # opt-in Frenet lattice: v_target cap + evasive offset
    pjso: bool = False                       # opt-in: piecewise-jerk QP smooths the lattice v / l references
    prediction: bool = False                 # opt-in: multi-modal predicted obstacles in the lattice check
    pred_fn: object = None                   # opt-in: callable(actors) -> obstacles replacing the IDM/CTRV predictor (learned)
    lattice: LatticeConfig = LATTICE_80
    health_enabled: bool = False             # opt-in perception health -> degrade / MRM path
    health: HealthConfig = HealthConfig()
    shield_in_loop: bool = False             # opt-in: runner applies shield_step to the command
    light_plausibility: bool = False         # opt-in: temporal colour check on traffic lights
    lp: LightPlausConfig = LightPlausConfig()


@dataclass(frozen=True, slots=True)
class StackSetup:
    """Per-run constants: reference map, speed setpoint, and the localization prior."""
    path: Path
    v0: float                                  # [m/s] start speed (speed-reference init)
    v_set: float                               # [m/s] requested cruise speed
    prior: CurvatureMap | None = None          # map handed to the EKF / M9 (est mode)
    marks: tuple[Landmark, ...] = ()           # mapped landmarks (est mode)


@dataclass(frozen=True, slots=True)
class LocTick:
    """Localization verdict of one tick (the map consumers' view of the station)."""
    s: float                     # station handed to the map consumers
    trusted: bool
    ctl_map: CurvatureMap        # map for the MPC preview + speed envelope
    health: LocHealth | None     # None in GT mode
    var_s: float
    v_m: float
    r_m: float
    n_lm: int
    nis: float
    lm_obs: tuple = ()           # ((rho, beta), ...) logged for offline replay
    e_y: float = math.nan        # EKF lateral estimate (est mode only; logged, not controlled)


@dataclass(frozen=True, slots=True)
class WorldObs:
    """What the world provides for one tick (the stack consumes it, never the reverse)."""
    t: float
    k: int                                   # tick index (frame counter)
    truth: LateralInput                      # privileged truth projection on the map
    v: float                                 # body longitudinal speed [m/s]
    r: float                                 # yaw rate [rad/s], > 0 clockwise
    delta: float                             # ACTUAL road-wheel angle [rad]
    pose: tuple[float, float, float]         # (x, y, psi) of the ego, logging only
    actors: tuple[ActorTruth, ...]
    signs: tuple[Sign, ...]
    poles: tuple[tuple[float, float], ...]   # TRUE landmark positions (sensor truth)
    s_front: float                           # ego front bumper station [m]
    s_back: float                            # ego rear bumper station [m]
    ego_l: float                             # ego lateral offset of the lane centre [m]
    collided: bool                           # collision latched so far
    driver: DriverInput
    delta_driver: float                      # [rad] driver steering input
    a_driver: float                          # [m/s^2] driver-model acceleration demand
    dms: DriverSignals = DriverSignals(True, True, 0.0, True)   # scripted DMS sample
    stall: bool = False                      # no new frame this tick
    exception: str | None = None             # injected perception exception (M6)
    lane_dropout: bool = False
    solver_fail: bool = False
    landmark_blackout: bool = False
    v_y_rear: float = 0.0                    # rear-axle lateral body speed [m/s], > 0 right (ESC)
    solid_left: bool = False                 # solid line on the ego's left / right
    solid_right: bool = False
    camera: bool = False                     # lane_cam replaces the surrogate lane sensor
    lane_cam: LaneEstimate | None = None
    signals: tuple[SignalObs, ...] = ()      # traffic lights of the route (simulator truth)


@dataclass(frozen=True, slots=True)
class StackMemory:
    """All per-tick memories of the stack; immutable, replaced each step."""
    lane_trk: LaneTrack = LaneTrack()
    mpc_mem: MpcMemory = MpcMemory()
    mon_mem: MonitorMemory = MonitorMemory()
    sup_mem: SupervisorMemory = SupervisorMemory()
    arb_mem: ArbiterMemory = ArbiterMemory()
    aeb_mem: AebMemory = AebMemory()
    acc_mem: AccMemory = AccMemory()
    tgt_mem: TargetMemory = TargetMemory()
    ldw_mem: LdwMemory = LdwMemory()
    tsr_mem: TsrMemory = TsrMemory()
    ref: SpeedRef = SpeedRef(0.0, 0.0, 0.0)
    ctl_mem: SpeedCtlMemory = SpeedCtlMemory()
    objs: list[ObjectTrack] = field(default_factory=list)   # held across a frame stall
    last_cmd: ActuatorCmd | None = None
    state: SupState = SupState.INIT
    loc_mem: LocMemory | None = None
    loc_mon_mem: LocMonitorMemory | None = None
    s0_prior: float = math.nan               # EKF initial station (est mode only)
    beh_mem: BehaviorMemory = BehaviorMemory()
    lc_plan: LaneChangePlan | None = None    # active lateral reference (behaviour only)
    hmi_mem: HmiMemory = HmiMemory()
    ovr_mem: OverrideMemory = OverrideMemory()
    rmf_latched: bool = False                # an RMF request is in progress (hazard lamp latched)
    lka_mem: LkaMemory = LkaMemory()
    bsw_mem: BswMemory = BswMemory()
    sig_mem: SignalMemory = SignalMemory()
    caution_mem: CautionMemory = CautionMemory()
    lat_ref: float = 0.0                     # lattice evasive offset for the next tick (y right)
    ph_state: HealthState = HealthState()
    lp_mem: tuple = ()                       # light-plausibility tracks


@dataclass(frozen=True, slots=True)
class StackOutput:
    """One tick's command plus the values the runner logs that come from the stack."""
    cmd: ActuatorCmd | None                  # None only in SHUTDOWN (nothing may be written)
    state: SupState                          # after the supervisor step
    state_pre: SupState                      # at the START of the tick (before the step)
    transition: Transition | None
    lat_src: LatSource
    lon_src: str
    lat: dict[LatSource, float]              # ok-gated lateral candidates
    wall: float                              # lateral-candidate compute time [s]
    lane: LaneEstimate | None                # raw lane measurement (None when dropped)
    loc: LocTick
    aeb: AebOutput
    acc: AccOutput
    ldw: LdwOutput
    health: Health
    v_target: float
    v_limit: float | None
    hmi: HmiOutput                           # DMS ladder (all-NONE when hmi_enabled is False)
    override: OverrideOutput                 # driver torque override of this tick
    behavior: BehaviorOutput | None = None    # None when behaviour_enabled is False
    e_y_ref: float = 0.0                      # lateral reference offset [m] (y right)
    indicator: str = "NONE"                   # lamp the system would light: NONE | LEFT | RIGHT
    rmf: bool = False                         # risk-mitigation manoeuvre in progress (this tick)
    hazard: bool = False                      # hazard lamp on (RMF, latched through MRM/SAFE_STOP)
    lka_active: bool = False                  # LKA overlay latched this tick
    bsw: BswOutput = BswOutput(0, 0)          # blind-spot levels (0 when bsw_enabled is False)
    signal: SignalOutput = NO_SIGNAL          # stop-at-light demand (NO_SIGNAL when disabled)
    v_ref: float = math.nan                   # rate-limited speed reference actually commanded


def _loc_prior(sc: Scenario, path: Path) -> tuple[CurvatureMap, tuple[Landmark, ...]]:
    """The map the EKF is given (possibly shifted/scaled) and the mapped landmark list."""
    f = sc.faults
    s_from = f.map_s_from if f.map_s_from > 0.0 else -math.inf
    prior = map_with_faults(path, f.map_ds, f.map_kappa_scale, s_from)
    marks = tuple(Landmark(i, s_j + (f.map_ds if s_j >= s_from else 0.0),
                           l_j + (f.map_dl if s_j >= s_from else 0.0))
                  for i, (s_j, l_j) in enumerate(sc.poles))
    return prior, marks


def stack_setup(sc: Scenario, path: Path) -> StackSetup:
    """Run constants from the scenario; the localization prior is built for both modes."""
    prior, marks = _loc_prior(sc, path)
    return StackSetup(path=path, v0=sc.v0, v_set=sc.v_set, prior=prior, marks=marks)


def stack_init(setup: StackSetup, cfg: StackConfig, rng_loc: np.random.Generator,
               s0_true: float) -> StackMemory:
    """Fresh stack memory. est mode: the EKF prior draws one sample from rng_loc."""
    if cfg.loc_mode not in LOC_MODES:
        raise ValueError(f"loc_mode must be one of {LOC_MODES}, got {cfg.loc_mode!r}")
    mem = StackMemory(ref=SpeedRef(setup.v0, 0.0, setup.v0))
    if cfg.loc_mode != "est":
        return mem
    s0 = s0_true + cfg.loc.p0_std[0] * rng_loc.normal()
    return replace(mem, s0_prior=s0, loc_mem=loc_init(0.0, s0, cfg=cfg.loc),
                   loc_mon_mem=loc_monitor_init())


def _estimated_input(truth: LateralInput, est: LaneEstimate) -> LateralInput:
    """Controllers see the lane ESTIMATE (measured or dead-reckoned), not the truth errors."""
    rear = replace(truth.rear, e_y=est.e_y, e_psi=est.e_psi, kappa=est.kappa)
    return replace(truth, rear=rear)


def _indicator_side(driver: DriverInput) -> Side:
    """Driver indicator as an LDW side (suppresses the warning on the indicated side)."""
    if driver.indicator_left:
        return Side.LEFT
    return Side.RIGHT if driver.indicator_right else Side.NONE


@dataclass(frozen=True, slots=True)
class _Behaviour:
    """Tactical decision and lateral reference of one tick (all zero when disabled)."""
    out: BehaviorOutput | None
    mem: BehaviorMemory
    plan: LaneChangePlan | None
    e_y_ref: float
    e_psi_ref: float
    kappa_ref: float
    indicator: str
    moving: bool                 # the plan's reference is inside its motion window
    kappa_ref_seq: tuple[float, ...] = ()   # kappa_ref at the MPC stages t + k dt (preview)


def _lane_objects(objs: list[ObjectTrack], obs: WorldObs) -> tuple[LaneObject, ...]:
    """Measured vehicles -> road-frame LaneObjects (absolute lateral offset, rear-bumper station).

    y_rel + ego_l recovers the absolute offset, so lane assignment stays stable while the ego
    moves; s_front + x_rel is the absolute rear-bumper station (s_front cancels in bumper gaps).
    """
    return tuple(LaneObject(o.track_id, obs.s_front + o.x_rel, o.y_rel + obs.ego_l,
                            obs.v + o.v_rel_x, o.a_x, o.length, o.width)
                 for o in objs if o.kind is ObjectKind.VEHICLE)


def _behaviour(objs: list[ObjectTrack], obs: WorldObs, mem: StackMemory, setup: StackSetup,
               cfg: StackConfig, kappa: float, bsw: BswOutput) -> _Behaviour:
    """One tactical step plus the quintic lateral reference it implies (disabled: all zero)."""
    if not cfg.behavior_enabled:
        return _Behaviour(None, mem.beh_mem, mem.lc_plan, 0.0, 0.0, 0.0, "NONE", False)
    beh, beh_mem = behavior_step(BehaviorInputs(
        t=obs.t, dt=cfg.dt, v=obs.v, v_set=setup.v_set, s_front=obs.s_front,
        ego_length=cfg.p.length, objects=_lane_objects(objs, obs),
        engaged=mem.state is S.ENGAGED,
        indicator_left=obs.driver.indicator_left,
        indicator_right=obs.driver.indicator_right,
        kappa=kappa, lane_line_solid_left=obs.solid_left, lane_line_solid_right=obs.solid_right,
        bsw_left=bsw.lane_change_inhibited(Side.LEFT),
        bsw_right=bsw.lane_change_inhibited(Side.RIGHT)), mem.beh_mem, cfg.behavior)
    off_now = offset_at(mem.lc_plan, obs.t) if mem.lc_plan is not None else 0.0
    if mem.lc_plan is None or abs(beh.target_offset - mem.lc_plan.offset1) > 1e-9:
        lc_cfg = cfg.behavior.lc         # abort: own limit, see plan_lane_change docstring
        a_y = (lc_cfg.a_y_evade if beh.state is BehaviorState.EVADE
               else lc_cfg.a_y_abort if beh.state is BehaviorState.ABORT_LC
               else planned_lc_ay(beh.target_offset - off_now, lc_cfg))
        rate0 = rate_at(mem.lc_plan, obs.t) if mem.lc_plan is not None else 0.0
        accel0 = accel_at(mem.lc_plan, obs.t) if mem.lc_plan is not None else 0.0
        plan = plan_lane_change(obs.t, off_now, beh.target_offset, a_y, cfg.behavior.lc,
                                rate0, accel0)   # continuous replan (abort / retarget)
    else:
        plan = mem.lc_plan
    v_ff = max(obs.v, 0.5)
    moving = (abs(plan.offset1 - plan.offset0) > 1e-9
              and plan.t0 <= obs.t <= plan.t0 + plan.duration)
    seq = tuple(accel_at(plan, obs.t + k * cfg.mpc.dt) / (v_ff * v_ff)
                for k in range(cfg.mpc.horizon + 1))
    return _Behaviour(beh, beh_mem, plan, offset_at(plan, obs.t),
                      math.atan2(rate_at(plan, obs.t), v_ff),
                      seq[0], beh.indicator_cmd.value, moving, seq)


def _shift_lateral(inp: LateralInput | None, est: LaneEstimate | None,
                   beh: _Behaviour) -> tuple[LateralInput | None, LaneEstimate | None]:
    """Controllers track the moving lane-change reference, not the lane centre.

    The shifted estimate is also what the monitors and LDW see: the surrogate camera measures
    the offset from the PATH centreline, while the ego's current lane centre is the reference
    e_y_ref. Feeding the residual (e_y - e_y_ref) to M3/LDW is the lane-relative measurement a
    real camera produces, and it keeps M3 from calling a completed lane change (|e_y| = 3.5 m)
    an implausible lane.
    """
    if inp is None or beh.out is None:
        return inp, est
    rear = replace(inp.rear, e_y=inp.rear.e_y - beh.e_y_ref,
                   e_psi=inp.rear.e_psi - beh.e_psi_ref, kappa=inp.rear.kappa + beh.kappa_ref)
    shifted = (replace(est, e_y=est.e_y - beh.e_y_ref, e_psi=est.e_psi - beh.e_psi_ref,
                       kappa=est.kappa + beh.kappa_ref) if est is not None else None)
    return replace(inp, rear=rear), shifted


def _candidates(inp: LateralInput | None, est: LaneEstimate | None, mem: MpcMemory,
                solver_fault: bool, cfg: StackConfig,
                kappa_ref: float | tuple[float, ...] = 0.0,
                observer: bool = True) -> tuple[dict, MpcMemory, bool]:
    """Lateral candidates. The input disturbance observer is disabled while a lane-change
    reference is moving: the observer compares the shifted state with its own prediction and
    would read the reference motion (up to 1.5 m/s) as a disturbance, saturating d_y and
    leaving a 0.93 m tracking lag / 2.87 m/s^2 peak on the overtake run (measured; 0.28 m /
    1.93 m/s^2 with the observer frozen for the manoeuvre)."""
    if inp is None or est is None:
        return {}, mem, True
    cands: dict[LatSource, float] = {}
    mpc_cfg = cfg.mpc if observer else replace(cfg.mpc, use_observer=False)
    mpc_cmd, mem = mpc_step(inp, mem, cfg.p, mpc_cfg, kappa_ref)
    mpc_ok = mpc_cmd.ok and not solver_fault
    if mpc_ok:
        cands[LatSource.MPC] = mpc_cmd.delta
    lqr_cmd = lqr_step(inp, cfg.p, cfg.lqr)
    if lqr_cmd.ok and math.isfinite(lqr_cmd.delta):
        cands[LatSource.LQR] = lqr_cmd.delta
    pp_cmd = pure_pursuit_lane(est.e_y, est.e_psi, est.kappa, inp.v, cfg.p, cfg.pp)
    if pp_cmd.ok:
        cands[LatSource.PURE_PURSUIT] = pp_cmd.delta
    return cands, mem, mpc_ok


def _lead_of(objs: list[ObjectTrack], kappa: float, v: float,
             cfg: StackConfig) -> tuple[float | None, float, float]:
    tgt = nearest_in_path([o for o in objs if o.kind is not ObjectKind.SIGN], kappa, cfg.target,
                          predictive=True)   # AEB: crossing VRUs count before they are in-path
    if tgt is None:
        return None, 0.0, 0.0
    return tgt.x_rel, max(0.0, v + tgt.v_rel_x), tgt.a_x


def _merge_loc_health(health: Health, lh: LocHealth | None) -> Health:
    if lh is None:
        return health
    return replace(health, recoverable=health.recoverable or lh.degraded, loc_lost=lh.lost,
                   reasons=health.reasons + lh.reasons)


LANE_OFFSETS = (0.0, 3.5, -3.5)   # [m] path-frame lane centres (y right) the predictor may follow


def lattice_obstacles(actors, cfg: StackConfig) -> list:
    """Obstacles of the lattice collision check. Default: constant velocity (two-point mode).
    With cfg.prediction: the multi-modal adas.prediction.predict modes (IDM lane following on the
    ego / adjacent lanes + CTRV, pedestrians CV) in the path frame; a collision with ANY mode counts."""
    if cfg.pred_fn is not None:
        return cfg.pred_fn(actors)
    if not cfg.prediction:
        grid = np.array([0.0, max(cfg.lattice.horizons)])
        return [Obstacle((ObsMode(grid, a.s_rear + 0.5 * a.length + a.v * grid,
                                  a.l + a.v_l * grid, 0.5 * a.length, 0.5 * a.width),))
                for a in actors]
    from types import SimpleNamespace
    from adas.core.types import ObjectKind
    from adas.perception.ai_detector import ObjClass
    from adas.prediction.predict import predict
    horizon = max(cfg.lattice.horizons)
    out = []
    for a in actors:
        sc = a.s_rear + 0.5 * a.length
        track = SimpleNamespace(
            x=sc, y=a.l, vx=a.v, vy=a.v_l, yaw_rate=0.0,
            cls=ObjClass.PEDESTRIAN if a.kind is ObjectKind.PEDESTRIAN else ObjClass.CAR)
        lanes = [np.array([[sc - 30.0, off], [sc + 400.0, off]]) for off in LANE_OFFSETS]
        modes = predict(track, lanes, horizon=horizon, dt=0.1)
        out.append(Obstacle(tuple(
            ObsMode(np.concatenate([[0.0], m.t]), np.concatenate([[sc], m.xy[:, 0]]),
                    np.concatenate([[a.l], m.xy[:, 1]]), 0.5 * a.length, 0.5 * a.width)
            for m in modes)))
    return out


def lattice_refs(best, pjso: bool) -> tuple[float, float]:
    """(v at LATTICE_V_AT, l at LATTICE_L_AT) of the best lattice trajectory. With pjso the speed
    and lateral profiles are first smoothed by the piecewise-jerk QPs (OSQP) inside the lattice's
    own corridor; a failed QP falls back to the raw trajectory."""
    v_at, l_at = float(np.interp(LATTICE_V_AT, best.t, best.v)), float(np.interp(LATTICE_L_AT, best.t, best.l))
    if not pjso or len(best.t) < 3:
        return v_at, l_at
    from adas.planning.pjso import smooth_path, smooth_speed
    t = np.asarray(best.t, float)
    s_pos = np.asarray(best.s, float)
    sp = smooth_speed(t, s_pos + 5.0, np.maximum(s_pos[0], s_pos - 5.0), best.v, float(np.max(best.v)) + 0.5,
                      (-8.0, 3.0), (-6.0, 4.0), (float(s_pos[0]), float(best.v[0]), float(best.a[0])),
                      {"v": 1.0, "a": 2.0, "jerk": 5.0, "s": 0.0})
    if sp.dx is not None:
        v_at = float(np.interp(LATTICE_V_AT, t, np.maximum(sp.dx, 0.0)))
    lat = np.asarray(best.l, float)
    lp = smooth_path(t, lat, np.full_like(lat, lat.min() - 0.2), np.full_like(lat, lat.max() + 0.2),
                     (float(lat[0]), 0.0, 0.0), {"dl_max": 2.0, "ddl_max": 4.0, "dddl_max": 8.0})
    if lp.x is not None:
        l_at = float(np.interp(LATTICE_L_AT, t, lp.x))
    return v_at, l_at


def _lattice_best(obs: WorldObs, cfg: StackConfig, v_ref: float, d_lane: float):
    """Best lattice trajectory (None = infeasible). Actors move at constant velocity."""
    obstacles = lattice_obstacles(obs.actors, cfg)
    lcfg = replace(cfg.lattice, d_ends=tuple(d_lane + d for d in cfg.lattice.d_ends))
    s0 = 0.5 * (obs.s_front + obs.s_back)
    return lattice_plan(State0(s0, obs.v, 0.0, obs.ego_l, 0.0, 0.0), v_ref, d_lane, obstacles,
                        lcfg).best


def _shift_offset(inp: LateralInput | None, est: LaneEstimate | None, off: float
                  ) -> tuple[LateralInput | None, LaneEstimate | None]:
    """Track a pure lateral offset reference (the lattice evasive path), y right."""
    if inp is None or off == 0.0:
        return inp, est
    return (replace(inp, rear=replace(inp.rear, e_y=inp.rear.e_y - off)),
            replace(est, e_y=est.e_y - off) if est is not None else None)


def _merge_ph_health(health: Health, level: str, reasons: tuple[str, ...], t_lane_max: float
                     ) -> Health:
    """Perception health into the existing path: any fault = recoverable (DEGRADED), MRM level
    = a lane age past T_lane_max so the supervisor takes its normal ENGAGED -> MRM transition."""
    if level == "OK":
        return health
    return replace(health, recoverable=True, reasons=health.reasons + reasons,
                   lane_age=max(health.lane_age, t_lane_max + 1.0) if level == "MRM"
                   else health.lane_age)


def _speed_chain(state: SupState, v_set: float, path: Path, s: float, v: float,
                 v_limit: float | None, ref: SpeedRef, ctl: SpeedCtlMemory,
                 cfg: StackConfig, caut: CautionOutput | None = None,
                 cap_fn: Callable[[float], float] | None = None
                 ) -> tuple[float | None, SpeedRef, SpeedCtlMemory, float]:
    if state not in NOMINAL:                       # bumpless re-init on (re)engage
        return None, SpeedRef(v, 0.0, v), SpeedCtlMemory(), math.nan
    planner = (replace(cfg.speed_planner, v_legal_max=legal_speed_ms(cfg.rules))
               if cfg.legal_speed_cap else cfg.speed_planner)
    cap, a_ff = curve_speed_envelope(path, s, v, planner)
    v_set_eff = min(v_set, cfg.v_deg) if state is S.DEGRADED else v_set
    v_target = target_speed(v_set_eff, v_limit, cap)
    binds = cap <= min(v_set_eff, v_limit if v_limit is not None else math.inf)
    a_ff_use = a_ff if binds else 0.0
    if caut is not None and cfg.caution_after_cap:
        # Standstill-deadlock fix: the caution feed-forward (a_ff < 0) is only valid while the
        # caution cap is the binding one AFTER the lattice cap, and never once the reference is
        # already at/below the target (a_ff would hold v_ref at 0 forever, e.g. v_target 0.3).
        v_target = min(v_target, caut.v_cap)
        if cap_fn is not None:
            v_target = min(v_target, cap_fn(v_target))
        if caut.v_cap <= v_target and ref.v_ref > v_target:
            a_ff_use = min(a_ff_use, caut.a_ff)
    else:
        if caut is not None:                       # VRU caution cap (opt-in)
            binds_c = caut.v_cap < v_target
            v_target = min(v_target, caut.v_cap)
            a_ff_use = min(a_ff_use, caut.a_ff if binds_c else 0.0)
        if cap_fn is not None:                     # lattice speed cap (opt-in, never raises)
            v_target = min(v_target, cap_fn(v_target))
    ref = speed_ref_step(ref, v_target, cfg.dt, planner, a_ff_use)
    cmd, ctl = speed_step(ref.v_ref, ref.a_ref, v, cfg.dt, ctl, cfg.p, cfg.speed_ctl)
    return cmd.accel, ref, ctl, v_target


def _gt_tick(s_true: float, path: Path) -> LocTick:
    return LocTick(s_true, True, path, None, 0.0, math.nan, math.nan, 0, math.nan)


_NO_HMI = HmiOutput(HmiLevel.NONE, HmiReason.NONE, 0.0, 0.0, 0.0, False, False, False)
_NO_OVERRIDE = OverrideOutput(0.0, False, 0.0)


def _driver_assist(obs: WorldObs, mem: StackMemory, state_pre: SupState,
                   cfg: StackConfig) -> tuple[HmiOutput, HmiMemory, OverrideOutput, OverrideMemory]:
    """One DMS escalation + torque-override step (both inert while hmi_enabled is False).

    The torque is inferred from the driver/command angle mismatch (steering_torque); an override
    is OR'd into the driver takeover so it leaves ENGAGED/DEGRADED through the existing path.
    """
    if not cfg.hmi_enabled:
        return _NO_HMI, HmiMemory(), _NO_OVERRIDE, OverrideMemory()
    applied = mem.last_cmd.delta if mem.last_cmd is not None else 0.0
    torque = steering_torque(obs.delta_driver, applied, cfg.torque)
    ovr, ovr_mem = override_detect(torque, state_pre in NOMINAL, mem.ovr_mem, cfg.torque, cfg.dt)
    hmi, hmi_mem = escalation_step(obs.dms, state_pre in NOMINAL, mem.hmi_mem, cfg.hmi, cfg.dt)
    return hmi, hmi_mem, ovr, ovr_mem


def _loc_tick(obs: WorldObs, meas: LaneEstimate | None, est: LaneEstimate | None,
              mem: StackMemory, setup: StackSetup, cfg: StackConfig,
              rng_loc: np.random.Generator) -> tuple[LocTick, LocMemory | None,
                                                     LocMonitorMemory | None]:
    """One EKF + M9 step. Lateral errors stay with the lane tracker; the EKF supplies the
    station and the integrity verdict that gates the map consumers."""
    if cfg.loc_mode != "est":
        return _gt_tick(obs.truth.rear.s, setup.path), mem.loc_mem, mem.loc_mon_mem
    if mem.loc_mem is None or mem.loc_mon_mem is None or setup.prior is None:
        raise ValueError("stack_step: loc_mode='est' needs a memory from stack_init")
    prior = setup.prior
    v_m, r_m = measure_odometry(obs.v, obs.r, rng_loc, cfg.odo)
    det = [] if obs.landmark_blackout else measure_landmarks(
        obs.poles, obs.truth.rear, rng_loc, cfg.lm_sensor)
    lane = LaneObs(meas.e_y, meas.e_psi, obs.t) if meas is not None else None
    inp = LocInputs(obs.t, v_m, r_m, lane, tuple(LandmarkObs(r, b, obs.t) for r, b in det),
                    v_y_rear=obs.v_y_rear)
    loc, ups, loc_mem = loc_step(inp, mem.loc_mem, prior, setup.marks, cfg.loc)
    k_cam = est.kappa if est is not None else None
    lh, mon_mem = loc_monitor_step(LocMonitorInputs(
        t=obs.t, updates=ups, var_s=loc.var_s, var_ey=loc.var_ey,
        t_last_update=loc_mem.t_last_update, kappa_map=prior.kappa_at(loc.s),
        # the raw measurement, not the filtered track: its lag would look like a map error
        kappa_cam=meas.kappa if meas is not None else None,
        kappa_tol=float(np.ptp(prior.kappa_profile(loc.s - 0.3, 0.3, 3)))), mem.loc_mon_mem, cfg.loc_monitor)
    trusted = not lh.degraded
    ctl_map = prior if trusted else ConstantCurvatureMap(k_cam if k_cam is not None else 0.0)
    lm_nis = [u.nis for u in ups if u.kind == "landmark" and u.accepted]
    tick = LocTick(loc.s, trusted, ctl_map, lh, loc.var_s, v_m, r_m, len(det),
                   float(np.mean(lm_nis)) if lm_nis else math.nan, tuple(det), loc.e_y)
    return tick, loc_mem, mon_mem


@dataclass(frozen=True, slots=True)
class _Longitudinal:
    """Outputs of the speed/ACC/LDW feature chain for one tick."""
    v_limit: float | None
    v_target: float
    a_speed: float | None
    ref: SpeedRef
    ctl_mem: SpeedCtlMemory
    acc: AccOutput
    acc_mem: AccMemory
    tgt_mem: TargetMemory
    tsr_mem: TsrMemory
    ldw: LdwOutput
    ldw_mem: LdwMemory


def _longitudinal(state: SupState, objs: list[ObjectTrack], kappa_est: float, loc: LocTick,
                  obs: WorldObs, meas: LaneEstimate | None, est: LaneEstimate | None,
                  mem: StackMemory, setup: StackSetup, cfg: StackConfig,
                  caut: CautionOutput | None = None,
                  cap_fn: Callable[[float], float] | None = None) -> _Longitudinal:
    # TSR is OFF (limit forgotten) in the states that have no valid perception
    v_limit, tsr_mem = ((None, tsr_reset()) if state in (S.FAULT, S.SHUTDOWN)
                        else tsr_step(objs, mem.tsr_mem, cfg.tsr))
    a_speed, ref, ctl_mem, v_target = _speed_chain(state, setup.v_set, loc.ctl_map, loc.s, obs.v,
                                                   v_limit, mem.ref, mem.ctl_mem, cfg, caut, cap_fn)
    acc_tgt, tgt_mem = select_acc_target([o for o in objs if o.kind is not ObjectKind.SIGN],
                                         kappa_est, mem.tgt_mem, cfg.target)
    acc_permitted = state in NOMINAL or state is S.MRM
    acc, acc_mem = acc_step(acc_permitted, state is S.DEGRADED,
                            acc_tgt.x_rel if acc_tgt else None, obs.v,
                            max(0.0, obs.v + acc_tgt.v_rel_x) if acc_tgt else 0.0, False,
                            mem.acc_mem, cfg.acc)
    ldw, ldw_mem = ldw_step(True, est if meas is not None else None, obs.v,
                            _indicator_side(obs.driver), cfg.dt, mem.ldw_mem, cfg.ldw)
    return _Longitudinal(v_limit, v_target, a_speed, ref, ctl_mem, acc, acc_mem, tgt_mem,
                         tsr_mem, ldw, ldw_mem)


def _signal(obs: WorldObs, mem: StackMemory,
            cfg: StackConfig) -> tuple[SignalOutput, SignalMemory, tuple]:
    if not cfg.signals_enabled:
        return NO_SIGNAL, mem.sig_mem, mem.lp_mem
    sigs, lp_mem = ((plaus_step(obs.signals, mem.lp_mem, cfg.lp) if cfg.light_plausibility
                     else (obs.signals, mem.lp_mem)))
    return (*signal_step(sigs, obs.s_front, obs.v, mem.sig_mem, cfg.signal), lp_mem)


def _bsw(objs: list[ObjectTrack], obs: WorldObs, mem: StackMemory,
         cfg: StackConfig) -> tuple[BswOutput, BswMemory]:
    if not cfg.bsw_enabled:
        return BswOutput(0, 0), BswMemory()
    lamp = mem.last_cmd.indicator if mem.last_cmd is not None else "NONE"
    return bsw_step(objs, Side(lamp), mem.bsw_mem, cfg.bsw)


def _lka(state: SupState, lon: _Longitudinal, est: LaneEstimate | None, lat: dict,
         obs: WorldObs, override: bool, mem: LkaMemory,
         cfg: StackConfig) -> tuple[float, LkaMemory]:
    """Driver angle plus the LKA overlay; only while the driver steers (STANDBY)."""
    if not cfg.lka_enabled or state is not S.STANDBY:
        return obs.delta_driver, LkaMemory()
    keep = next((lat[s] for s in (LatSource.MPC, LatSource.LQR, LatSource.PURE_PURSUIT)
                 if s in lat), None)
    intent = override or _indicator_side(obs.driver) is not Side.NONE or keep is None
    return lka_step(lon.ldw, est, intent, obs.delta_driver,
                    obs.delta_driver if keep is None else keep, cfg.dt, mem, cfg.lka)


def _gate_camera(meas: LaneEstimate | None, loc_mem: LocMemory | None,
                 gate: float) -> LaneEstimate | None:
    """Drop a camera lane that is further than gate + 3 sigma from the EKF e_y (wrong branch at a
    fork, kerb or shoulder line). M2 then sees the lane age grow and degrades to the MRM."""
    if gate <= 0.0 or meas is None or loc_mem is None:
        return meas
    bound = gate + 3.0 * math.sqrt(max(0.0, loc_mem.P[1][1]))
    return meas if abs(meas.e_y - loc_mem.x[1]) <= bound else None


def _map_lane(trk: LaneTrack, loc: LocTick, loc_mem: LocMemory | None, t_lane: float) -> LaneTrack:
    """Lane from the EKF and the map once the camera lane is older than the M2 limit t_lane; a
    shorter gap stays on dead reckoning (switching per frame made the steering chatter).
    t_meas keeps its age.
    shortcut: a wrong EKF (map or landmark bias) steers until the MRM stops, add a second
    lateral reference before any use outside simulation."""
    if (trk.est is None or loc_mem is None or not loc.trusted
            or trk.t - trk.est.t_meas <= t_lane):
        return trk
    return replace(trk, est=replace(trk.est, e_y=loc_mem.x[1], e_psi=loc_mem.x[2],
                                    kappa=float(loc.ctl_map.kappa_at(loc.s))))


def stack_step(obs: WorldObs, mem: StackMemory, setup: StackSetup, cfg: StackConfig,
               rng: np.random.Generator, rng_loc: np.random.Generator
               ) -> tuple[StackOutput, StackMemory]:
    """One control tick. Pure: obs and mem are not mutated, the new memory is returned."""
    t_start = time.perf_counter()
    dropped = obs.lane_dropout or obs.stall or obs.exception is not None
    meas = measure_lane(obs.truth.rear, obs.t, dropped, rng, cfg.sensors)   # keeps the rng order
    if obs.camera:
        meas = _gate_camera(None if dropped else obs.lane_cam, mem.loc_mem, cfg.cam_gate_ey)
    lane_trk = track_lane(meas, mem.lane_trk, obs.t, obs.v, obs.delta, cfg.p)
    est = lane_trk.est
    objs = mem.objs if obs.stall else (
        measure_objects(list(obs.actors), obs.s_front, obs.s_back, obs.ego_l, obs.v, obs.t,
                        rng, cfg.sensors) + sign_objects(obs.signs, obs.s_front, obs.ego_l,
                                                         obs.t))
    caut, caution_mem = None, mem.caution_mem
    if cfg.vru_caution:
        caut, caution_mem = caution_speed(objs, obs.v, mem.caution_mem, CautionConfig(), cfg.dt)
    kappa_est = est.kappa if est is not None else 0.0
    loc, loc_mem, loc_mon_mem = _loc_tick(obs, meas, est, mem, setup, cfg, rng_loc)
    if cfg.cam_gate_ey > 0.0 and obs.camera and meas is None:
        lane_trk = _map_lane(lane_trk, loc, loc_mem, cfg.monitors.t_lane)
        est = lane_trk.est

    inp = _estimated_input(obs.truth, est) if est is not None else None
    if inp is not None and cfg.loc_mode == "est":
        inp = replace(inp, rear=replace(inp.rear, s=loc.s), path=loc.ctl_map)
    bsw, bsw_mem = _bsw(objs, obs, mem, cfg)
    beh = _behaviour(objs, obs, mem, setup, cfg, kappa_est, bsw)
    inp, est_ctl = _shift_lateral(inp, est, beh)
    lat_ref = mem.lat_ref if cfg.lattice_enabled and beh.out is None else 0.0
    inp, est_ctl = _shift_offset(inp, est_ctl, lat_ref)
    t0 = time.perf_counter()
    lat, mpc_mem, mpc_ok = _candidates(inp, est_ctl, mem.mpc_mem, obs.solver_fail, cfg,
                                       beh.kappa_ref_seq or beh.kappa_ref, not beh.moving)
    wall = time.perf_counter() - t0

    gap_m, v_lead, a_lead = _lead_of(objs, kappa_est, obs.v, cfg)
    aeb, aeb_mem = aeb_step(gap_m, obs.v, v_lead, a_lead, cfg.dt, mem.aeb_mem, cfg.aeb)
    frame = -1 if obs.stall else obs.k
    health, mon_mem = monitor_step(MonitorInputs(
        t=obs.t, frame_image=frame, frame_snapshot=frame, lane=est_ctl, solver_ok=mpc_ok,
        compute_time=time.perf_counter() - t_start if cfg.measure_compute else 0.0, dt=cfg.dt, last_cmd=mem.last_cmd, collision=obs.collided,
        exception=obs.exception), mem.mon_mem, cfg.p, cfg.monitors)
    health = _merge_loc_health(health, loc.health)
    ph_state = mem.ph_state
    if cfg.health_enabled:
        ph_state, ph = health_step(mem.ph_state, HealthInputs(
            luma_mean=None if obs.stall else PH_LUMA, luma_var=None if obs.stall else PH_VAR,
            frame_hash=frame,
            latency_ms=(time.perf_counter() - t_start) * 1e3 if cfg.measure_compute
            else PH_LATENCY_NOMINAL_MS,
            lane_conf=health.lane_confidence), cfg.health)
        health = _merge_ph_health(health, ph.level, ph.reasons, cfg.supervisor.t_lane_max)
    state_pre = mem.state
    hmi, hmi_mem, ovr, ovr_mem = _driver_assist(obs, mem, state_pre, cfg)
    state, tr, _, sup_mem = supervisor_step(SupervisorInputs(
        health=health, driver=replace(obs.driver, takeover=obs.driver.takeover or ovr.override),
        v=obs.v, aeb_asserting=aeb.level in BRAKING, init_ready=True,
        hmi_rmf=hmi.request_rmf, hmi_disengage=hmi.request_disengage),
        mem.sup_mem, cfg.dt, cfg.supervisor)

    best: list = []

    def lattice_cap(v_ref: float) -> float:
        best[:] = [_lattice_best(obs, cfg, v_ref, beh.out.target_offset if beh.out else 0.0)]
        return v_ref if best[0] is None else lattice_refs(best[0], cfg.pjso)[0]

    lon = _longitudinal(state, objs, kappa_est, loc, obs, meas, est_ctl, mem, setup, cfg, caut,
                        lattice_cap if cfg.lattice_enabled else None)
    new_lat_ref = 0.0
    if best and best[0] is not None and beh.out is None and abs(best[0].d_end) > 1e-6:
        new_lat_ref = lattice_refs(best[0], cfg.pjso)[1]
    delta_driver, lka_mem = _lka(state, lon, est_ctl, lat, obs, ovr.override, mem.lka_mem, cfg)
    rmf = hmi.request_rmf or (mem.rmf_latched and state in (S.MRM, S.SAFE_STOP))
    latched = rmf and state not in (S.INIT, S.STANDBY, S.FAULT)
    lamp = beh.indicator if beh.indicator != "NONE" else _indicator_side(obs.driver).value
    sig, sig_mem, lp_mem = _signal(obs, mem, cfg)
    arb_cfg = (replace(cfg.arbiter, a_mrm=max(cfg.arbiter.a_mrm, cfg.hmi.rmf_decel))
               if cfg.hmi_enabled else cfg.arbiter)
    arb, arb_mem = arbiter_step(ArbiterInputs(
        state=state, v=obs.v, lat=lat, a_speed=lon.a_speed, a_acc_kin=lon.acc.accel,
        a_aeb_kin=aeb.accel, delta_driver=delta_driver, a_driver=obs.a_driver,
        lat_emergency=beh.out is not None and beh.out.state is BehaviorState.EVADE,
        indicator=lamp, hazard=rmf, a_signal_kin=sig.accel),
        mem.arb_mem, cfg.dt, cfg.p, cfg.envelope, arb_cfg)
    if arb.cmd is not None:                       # the MPC knows the APPLIED command
        mpc_mem = replace(mpc_mem, u_prev=arb.cmd.delta)

    new_mem = StackMemory(
        lane_trk=lane_trk, mpc_mem=mpc_mem, mon_mem=mon_mem, sup_mem=sup_mem, arb_mem=arb_mem,
        aeb_mem=aeb_mem, acc_mem=lon.acc_mem, tgt_mem=lon.tgt_mem, ldw_mem=lon.ldw_mem,
        tsr_mem=lon.tsr_mem, ref=lon.ref, ctl_mem=lon.ctl_mem, objs=objs, last_cmd=arb.cmd,
        state=state, loc_mem=loc_mem, loc_mon_mem=loc_mon_mem, s0_prior=mem.s0_prior,
        beh_mem=beh.mem, lc_plan=beh.plan, hmi_mem=hmi_mem, ovr_mem=ovr_mem,
        rmf_latched=latched, lka_mem=lka_mem, bsw_mem=bsw_mem,
        sig_mem=sig_mem, caution_mem=caution_mem, lat_ref=new_lat_ref, ph_state=ph_state,
        lp_mem=lp_mem)
    out = StackOutput(cmd=arb.cmd, state=state, state_pre=state_pre, transition=tr,
                      lat_src=arb.lat_source, lon_src=arb.lon_source, lat=lat, wall=wall,
                      lane=meas, loc=loc, aeb=aeb, acc=lon.acc, ldw=lon.ldw, health=health,
                      v_target=lon.v_target, v_limit=lon.v_limit, hmi=hmi, override=ovr,
                      behavior=beh.out, e_y_ref=beh.e_y_ref or lat_ref, indicator=beh.indicator,
                      rmf=rmf, hazard=rmf, lka_active=lka_mem.active, bsw=bsw, signal=sig,
                      v_ref=lon.ref.v_ref)
    return out, new_mem
