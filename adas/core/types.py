"""Immutable data contracts shared by all modules (see ADAS_IMPLEMENTATION_PLAN.md §3).

All quantities SI, angles in radians, CARLA left-handed convention (y right, yaw clockwise).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


@dataclass(frozen=True, slots=True)
class VehicleParams:
    """Midsize-sedan surrogate. NOT identified from CARLA (that is milestone M9)."""
    l_f: float = 1.2                 # CoG to front axle [m]
    l_r: float = 1.6                 # CoG to rear axle [m]
    mass: float = 1600.0             # [kg]
    i_z: float = 2600.0              # yaw inertia [kg m^2]
    c_front: float = 80_000.0        # front axle cornering stiffness [N/rad]
    c_rear: float = 90_000.0         # rear axle cornering stiffness [N/rad]
    delta_max: float = 0.6           # road-wheel steering limit [rad]
    delta_rate_max: float = 0.6      # steering rate limit [rad/s]
    tau_delta: float = 0.1           # steering first-order lag [s]
    tau_accel: float = 0.25          # longitudinal first-order lag [s]
    a_max: float = 3.0               # max drive acceleration [m/s^2]
    mu: float = 0.9                  # tyre-road friction [-]
    drag_coeff: float = 2.5e-4       # aero drag as accel per v^2 [1/m]
    rolling_accel: float = 0.12      # rolling resistance [m/s^2]
    v_kinematic: float = 2.0         # below this the plant uses kinematic lateral motion [m/s]
    length: float = 4.7              # body length [m]
    width: float = 1.85              # body width [m]

    @property
    def wheelbase(self) -> float:
        return self.l_f + self.l_r


@dataclass(frozen=True, slots=True)
class ActuatorCmd:
    """The ONLY thing written to the plant, exactly once per tick (ARB-01)."""
    delta: float                     # road-wheel steering command [rad], > 0 = right
    accel: float                     # longitudinal acceleration command [m/s^2]
    hand_brake: bool = False
    indicator: str = "NONE"          # turn-signal lamp: NONE | LEFT | RIGHT
    hazard: bool = False             # hazard lamps (override the indicator)


class LatSource(str, Enum):
    MPC = "MPC"
    LQR = "LQR"
    PURE_PURSUIT = "PP"
    STANLEY = "STANLEY"
    HOLD = "HOLD"
    DRIVER = "DRIVER"


class LonSource(str, Enum):
    SPEED = "SPEED"
    ACC = "ACC"
    AEB = "AEB"
    MRM = "MRM"
    FAULT = "FAULT"
    DRIVER = "DRIVER"
    HOLD = "HOLD"


@dataclass(frozen=True, slots=True)
class LateralCmd:
    delta: float
    source: LatSource
    ok: bool = True
    diag: str = ""


@dataclass(frozen=True, slots=True)
class LongitudinalCmd:
    accel: float
    source: LonSource
    ok: bool = True


@dataclass(frozen=True, slots=True)
class LaneEstimate:
    """Ego-lane estimate relative to the vehicle (from oracle+noise or a perception stack)."""
    e_y: float                       # lateral offset of vehicle from lane centre [m], > 0 right
    e_psi: float                     # heading error [rad]
    kappa: float                     # lane centre curvature at the vehicle [1/m]
    width: float                     # lane width [m]
    confidence: float                # [0, 1]
    t_meas: float                    # measurement time [s]
    valid: bool = True


class ObjectKind(str, Enum):
    VEHICLE = "vehicle"
    PEDESTRIAN = "pedestrian"
    SIGN = "sign"


@dataclass(frozen=True, slots=True)
class ObjectTrack:
    """Object relative to the ego and its path (x along it forward, y across it right).

    x_rel is bumper-to-bumper along the ego path. y_rel / v_rel_y are PATH-RELATIVE (Frenet)
    lateral offset and rate of the target centre w.r.t. the EGO PATH, so a same-lane object has
    y_rel = 0 on a curve too. The surrogate sensor model measures them that way; a real
    camera/radar reports a vehicle-frame range/bearing and would need a vehicle -> path frame
    transform before this struct (not implemented here).
    """
    track_id: int
    x_rel: float                     # longitudinal gap, rear bumper of target - front bumper of ego [m]
    y_rel: float                     # lateral offset of target centre from the ego path [m]
    v_rel_x: float                   # target speed minus ego speed along x [m/s]
    v_rel_y: float = 0.0             # lateral rate of the offset from the ego path [m/s]
    a_x: float = 0.0                 # target absolute longitudinal acceleration [m/s^2]
    length: float = 4.7
    width: float = 1.85
    kind: ObjectKind = ObjectKind.VEHICLE
    speed_limit: float | None = None  # for SIGN objects [m/s]
    t_meas: float = 0.0


@dataclass(frozen=True, slots=True)
class DriverInput:
    engage_request: bool = False
    disengage: bool = False
    takeover: bool = False
    indicator_left: bool = False
    indicator_right: bool = False
    v_set: float | None = None
    reset_to_standby: bool = False
    reset_and_restart: bool = False


@dataclass(frozen=True, slots=True)
class Health:
    """Monitor outputs consumed by the supervisor guards (STATE_CONTROL_DESIGN §4)."""
    fatal: bool = False
    recoverable: bool = False
    frame_stall: bool = False
    collision: bool = False
    lane_age: float = 0.0
    lane_confidence: float = 1.0
    solver_fail_count: int = 0
    loc_lost: bool = False             # M9: localization integrity lost for >= T_loc_lost
    reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not (self.fatal or self.recoverable or self.frame_stall or self.collision
                    or self.loc_lost)
