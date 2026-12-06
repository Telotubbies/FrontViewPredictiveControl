"""Scenario definitions for the surrogate campaign (ADAS_IMPLEMENTATION_PLAN M8 catalogue).

A scenario is pure data: road, ego start, scripted actors, driver events, fault injections and
pass criteria. Actors move along the road's station s with a lateral offset l (y right) relative
to the lane centre; their motion is scripted (not reactive) [SIM-SURROGATE].
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from adas.hmi.driver_state import DriverScript
from adas.road import tracks
from adas.road.path import Path

KMH = 1.0 / 3.6


@dataclass(frozen=True, slots=True)
class Actor:
    track_id: int
    s0: float                                   # rear bumper station [m]
    v0: float
    accel: Callable[[float, float], float] = lambda t, v: 0.0   # (t, v) -> a
    lateral: Callable[[float], float] = lambda t: 0.0           # t -> l [m], y right
    length: float = 4.7
    width: float = 1.85
    kind: str = "vehicle"                       # ObjectKind value


@dataclass(frozen=True, slots=True)
class Sign:
    s: float
    speed_limit: float                          # [m/s]
    l: float = 4.0                              # roadside, right


@dataclass(frozen=True, slots=True)
class Faults:
    lane_dropout: tuple[tuple[float, float], ...] = ()      # [t0, t1) lane invalid
    solver_fail: tuple[tuple[float, float], ...] = ()       # MPC forced ok=False
    frame_stall: tuple[tuple[float, float], ...] = ()       # no new frame
    exception: tuple[tuple[float, float], ...] = ()         # perception raises (recoverable)
    # localization / map faults (loc_mode="est" only; MAP_LOCALIZATION_SLAM_DESIGN §9)
    landmark_blackout: tuple[tuple[float, float], ...] = ()  # no landmark detections
    map_ds: float = 0.0                         # [m] prior map shifted along the road
    map_kappa_scale: float = 1.0                # prior-map curvature scale error
    map_dl: float = 0.0                         # [m] mapped landmarks shifted sideways (+ right)
    map_s_from: float = 0.0                     # [m] map error applies only for s >= this


@dataclass(frozen=True, slots=True)
class DriverEvent:
    t: float
    field_name: str                             # DriverInput field set True for one tick
    duration: float = 0.05


@dataclass(frozen=True, slots=True)
class Criteria:
    e_y_rms: float | None = None
    e_y_max: float | None = None
    a_y_max: float | None = None
    no_collision: bool = True
    final_states: tuple[str, ...] | None = None  # allowed end states
    must_visit: tuple[str, ...] = ()
    must_not_visit: tuple[str, ...] = ()
    ldw_warn_expected: bool | None = None
    min_gap: float | None = None
    v_ss_tol: float | None = None               # |v - v_target| at end (no lead)


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    road: Callable[[], Path]
    v0: float
    v_set: float
    t_end: float
    e_y0: float = 0.0
    e_psi0: float = 0.0
    actors: tuple[Actor, ...] = ()
    signs: tuple[Sign, ...] = ()
    driver: tuple[DriverEvent, ...] = (DriverEvent(1.2, "engage_request"),)
    faults: Faults = Faults()
    criteria: Criteria = Criteria()
    mode: str = "ADAS"                          # "ADAS" engaged chain; "MANUAL" = LDW-only drive
    manual_steer: Callable[[float], float] | None = None   # MANUAL: t -> delta_driver
    tags: tuple[str, ...] = field(default_factory=tuple)
    poles: tuple[tuple[float, float], ...] = ()  # mapped roadside landmarks (s, l) [m]
    # scripted DMS samples (adas/hmi/driver_state.py), used only when StackConfig.hmi_enabled
    driver_script: DriverScript = ()
    hmi_profile: str = "R171"                   # HMI timing profile the run emulates
    v_legal_kmh: float = 0.0                    # legal speed limit of this road (0 = stack default)


def _lane_keep(name, road, v_kmh, t_end, **kw) -> Scenario:
    return Scenario(name, road, v0=v_kmh * KMH, v_set=v_kmh * KMH, t_end=t_end,
                    criteria=Criteria(e_y_rms=0.20, e_y_max=0.50, a_y_max=3.0,
                                      final_states=("ENGAGED",)), tags=("CTL-09",), **kw)


CLOTHOID_LEN = 50.0     # [m] transition length; design-realistic at 60 km/h (TDR: step-kappa
                        # roads excite the yaw transient the kinematic MPC model does not capture)


def _arc_clothoid(radius: float, arc_len: float, sign: float = 1.0) -> Path:
    k, lt = sign / radius, CLOTHOID_LEN
    return tracks.from_pieces([(40.0, 0, 0), (lt, 0, k), (arc_len, k, k), (lt, k, 0),
                               (300.0, 0, 0)])


def _s_curve_clothoid() -> Path:
    k, lt = 1.0 / 80.0, CLOTHOID_LEN
    return tracks.from_pieces([(40.0, 0, 0), (lt, 0, k), (40.0, k, k), (lt, k, 0), (40.0, 0, 0),
                               (lt, 0, -k), (40.0, -k, -k), (lt, -k, 0), (300.0, 0, 0)])


def _stress(name, road, v_kmh, t_end) -> Scenario:
    """Step-curvature road: a_y is reported, not gated (known limitation, see TDR)."""
    return Scenario(name, road, v0=v_kmh * KMH, v_set=v_kmh * KMH, t_end=t_end,
                    criteria=Criteria(e_y_rms=0.20, e_y_max=0.50, final_states=("ENGAGED",)),
                    tags=("STRESS",))


def _s_curve_long() -> Path:
    k, arc_len = 1.0 / 80.0, 80.0 * 0.8
    return tracks.from_pieces([(40.0, 0, 0), (arc_len, k, k), (40.0, 0, 0), (arc_len, -k, -k),
                               (300.0, 0, 0)])


def _const_decel(t0: float, a: float):
    return lambda t, v: a if t >= t0 and v > 0.0 else 0.0


# --- multi-lane behaviour-planning scenarios (TASK Q); every threshold is PROPOSED ------------
LANE_W = 3.5                 # [m] lane width of the parallel-lane model
EGO_FRONT0 = 8.75            # [m] ego front-bumper station at t=0 (EGO_S0 + wheelbase + overhang)


def _ahead(gap: float) -> float:
    """Absolute rear-bumper station of an actor `gap` metres ahead of the ego front bumper."""
    return EGO_FRONT0 + gap


def _behind(gap: float) -> float:
    """Absolute rear-bumper station of an actor `gap` metres behind the ego rear bumper."""
    return EGO_FRONT0 - 4.7 - gap


def _multi_lane(name: str, road, v_kmh: float, t_end: float, actors: tuple[Actor, ...],
                driver: tuple[DriverEvent, ...], criteria: Criteria,
                tags: tuple[str, ...], v0: float = 15.0) -> Scenario:
    """v_set = v_kmh; v0 = 54 km/h because T4 only engages at v <= v_engage_max = 16.7 m/s."""
    return Scenario(name, road, v0=v0, v_set=v_kmh * KMH, t_end=t_end, actors=actors,
                    driver=driver, criteria=criteria, tags=("PLN",) + tags)


def _insert(t0: float, from_l: float, ramp: float = 0.1):
    """Lateral step into the lane at t0 (SURROGATE for a late-detected stationary obstacle).

    A physically continuous stationary obstacle is seen from the 150 m radar horizon, so the
    AEB (FULL at b_req > 5, a = -8) always brakes it below a_max_brake = 8 before the stack is
    engaged and EVADE never fires (measured; see the report). This step makes the obstacle enter
    the ego lane at a close gap, which is the only way to exercise the EVADE branch in closed
    loop with a stationary object.
    """
    def lateral(t: float) -> float:
        if t <= t0:
            return from_l
        if t >= t0 + ramp:
            return 0.0
        return from_l * (1.0 - (t - t0) / ramp)
    return lateral


def planning_catalogue() -> list[Scenario]:
    """Multi-lane overtake / abort / evade scenarios for the behaviour planner (TASK Q).

    The lane model is the planner's parallel-offset model: l = +-3.5 m is the adjacent lane.
    Overtaking is on the right (left-hand traffic, RulesConfig default TH): l = +3.5 m. All
    speeds, gaps and the brake profile are PROPOSED surrogate values.
    """
    engage = (DriverEvent(1.2, "engage_request"),)
    nominal = Criteria(no_collision=True, min_gap=1.0, final_states=("ENGAGED",), a_y_max=3.0)
    # the abort re-plan resets the reference lateral velocity (C1 discontinuity); the current
    # stack peaks at 2.25-2.77 m/s^2 on the return, so the whole-run 3.0 comfort bound is kept
    abort = Criteria(no_collision=True, min_gap=1.0, final_states=("ENGAGED",), a_y_max=3.0)
    evade = Criteria(no_collision=True, min_gap=0.5, final_states=("ENGAGED",), a_y_max=4.0)
    # The supervisor only engages at v <= v_engage_max = 16.7 m/s, so every scenario starts at
    # 54 km/h and lets the speed chain reach the scenario speed before the event.
    # EVADE: the ego cruises at 80 km/h (22.2 m/s) from t ~ 6 s; at t = 10.05 s a stopped
    # vehicle enters the ego lane 37.3 m ahead (front-bumper gap). The plant needs 36.2 m to
    # stop from there, so braking alone would just fail by the planner's a_max_brake = 8 m/s^2
    # (b_req = 8.3 > 8); both adjacent-lane variants use the same obstacle.
    insert = _insert(10.0, LANE_W)
    obstacle = Actor(1, 239.7, 0.0, lateral=insert)
    return [
        # v_set 90 km/h, lead 54 km/h: the ego is ACC-limited to 54 km/h until it overtakes
        _multi_lane("LC-overtake-straight-90", lambda: tracks.straight(1200.0), 90, 25.0,
                    (Actor(1, _ahead(60.0), 15.0),), engage, nominal, ("OT",)),
        _multi_lane("LC-overtake-curve-60", lambda: _arc_clothoid(250.0, 150.0), 60, 25.0,
                    (Actor(1, _ahead(50.0), 12.0),), engage, nominal, ("OT", "CTL-09")),
        # rear car in the target (right, TH overtake side) lane at 30 m/s: outside the 80 m rear
        # radar when the change starts, detected (and unsafe) ~1.5 s into it -> ABORT_LC.
        # t_end 16 s: the return reference settles at ~12.2 s, so 13 s left no margin
        _multi_lane("LC-abort-straight-90", lambda: tracks.straight(1200.0), 90, 16.0,
                    (Actor(1, _ahead(60.0), 15.0),
                     Actor(2, _behind(173.3), 30.0, lateral=lambda t: LANE_W)),
                    engage, abort, ("OT", "ABORT")),
        _multi_lane("LC-indicator-left-straight-90", lambda: tracks.straight(1200.0), 90, 15.0,
                    (), (DriverEvent(1.2, "engage_request"),
                         DriverEvent(4.0, "indicator_left")),
                    Criteria(no_collision=True, final_states=("ENGAGED",), a_y_max=3.0),
                    ("IND",)),
        _multi_lane("EVADE-obstacle-80", lambda: tracks.straight(900.0), 80, 15.0,
                    (obstacle,), engage, evade, ("EV",)),
        # the same obstacle with both adjacent lanes blocked (a stopped car at the ego's
        # stopping station on each side, so the lane stays unsafe at every speed) -> the planner
        # refuses to evade and the AEB alone must stop the ego behind the obstacle
        _multi_lane("EVADE-blocked-80", lambda: tracks.straight(900.0), 80, 15.0,
                    (obstacle,
                     Actor(2, 237.5, 0.0, lateral=lambda t: LANE_W),
                     Actor(3, 237.5, 0.0, lateral=lambda t: -LANE_W)),
                    engage, evade, ("EV", "BLOCKED")),
    ]


def catalogue() -> list[Scenario]:
    sc: list[Scenario] = []
    for v in (30, 50, 60):
        sc.append(_lane_keep(f"LK-straight-{v}", lambda: tracks.straight(600.0), v, 25.0,
                             e_y0=0.3))
        sc.append(_lane_keep(f"LK-arc-R100-{v}", lambda: _arc_clothoid(100.0, 110.0), v, 25.0))
        sc.append(_lane_keep(f"LK-scurve-{v}", _s_curve_clothoid, v, 25.0))
        sc.append(_stress(f"STR-arc-R100-step-{v}", lambda: tracks.arc(
            100.0, 1.6, "right", lead_in=40.0, lead_out=300.0), v, 25.0))
        sc.append(_stress(f"STR-scurve-step-{v}", _s_curve_long, v, 25.0))
    sc.append(Scenario(
        "AEB-lead-stopped-50", lambda: tracks.straight(400.0), 50 * KMH, 50 * KMH, 15.0,
        actors=(Actor(1, 48.0, 0.0),),
        criteria=Criteria(no_collision=True, min_gap=0.5), tags=("SAF-03",)))
    sc.append(Scenario(
        "AEB-lead-brakes-60", lambda: tracks.straight(500.0), 60 * KMH, 60 * KMH, 15.0,
        actors=(Actor(1, 35.0, 60 * KMH, accel=_const_decel(4.0, -6.0)),),
        criteria=Criteria(no_collision=True, min_gap=0.5), tags=("SAF-03", "ADS-01")))
    sc.append(Scenario(
        "ACC-follow-60", lambda: tracks.straight(1200.0), 60 * KMH, 80 * KMH, 40.0,
        actors=(Actor(1, 50.0, 50 * KMH, accel=lambda t, v: 0.5 if 15 <= t < 20 else
                      (-0.8 if 25 <= t < 30 else 0.0)),),
        criteria=Criteria(no_collision=True, min_gap=10.0, final_states=("ENGAGED",)),
        tags=("ADS-01",)))
    sc.append(Scenario(
        "ACC-cut-in-60", lambda: tracks.straight(900.0), 60 * KMH, 60 * KMH, 25.0,
        actors=(Actor(2, 60.0, 45 * KMH,
                      lateral=lambda t: 3.5 if t < 6.0 else max(0.0, 3.5 - 1.75 * (t - 6.0))),),
        criteria=Criteria(no_collision=True, min_gap=2.0), tags=("ADS-01", "SAF-03")))
    sc.append(Scenario(
        "FLT-lane-dropout-short-50", lambda: tracks.arc(150.0, 1.5, "left", lead_in=60.0, lead_out=300.0),
        50 * KMH, 50 * KMH, 20.0, faults=Faults(lane_dropout=((6.0, 6.5),)),
        criteria=Criteria(no_collision=True, must_visit=("DEGRADED",),
                          final_states=("ENGAGED",)), tags=("STM-04", "STM-05")))
    sc.append(Scenario(
        "FLT-lane-dropout-long-50", lambda: tracks.straight(500.0), 50 * KMH, 50 * KMH, 30.0,
        faults=Faults(lane_dropout=((6.0, 30.0),)),
        criteria=Criteria(no_collision=True, must_visit=("MRM",),
                          final_states=("SAFE_STOP",)), tags=("STM-04", "SAF-05")))
    sc.append(Scenario(
        "FLT-solver-fail-short-50",
        lambda: tracks.arc(120.0, 1.2, "right", lead_in=60.0, lead_out=300.0), 50 * KMH,
        50 * KMH, 25.0, faults=Faults(solver_fail=((6.0, 6.08),)),       # 2 ticks < n_fail_max
        criteria=Criteria(no_collision=True, e_y_max=0.7, must_visit=("DEGRADED",),
                          final_states=("ENGAGED",)), tags=("STM-04", "CTL-07")))
    sc.append(Scenario(
        "FLT-solver-fail-long-50", lambda: tracks.straight(500.0), 50 * KMH, 50 * KMH, 30.0,
        faults=Faults(solver_fail=((6.0, 30.0),)),
        criteria=Criteria(no_collision=True, must_visit=("DEGRADED", "MRM"),
                          final_states=("SAFE_STOP",)), tags=("STM-04", "CTL-07")))
    sc.append(Scenario(
        "FLT-exception-50", lambda: tracks.straight(500.0), 50 * KMH, 50 * KMH, 20.0,
        faults=Faults(exception=((6.0, 6.1),)),                     # recoverable (M6, P8)
        criteria=Criteria(no_collision=True, must_visit=("DEGRADED",),
                          final_states=("ENGAGED",)), tags=("STM-04", "SAF-06")))
    sc.append(Scenario(
        "FLT-frame-stall-50", lambda: tracks.straight(500.0), 50 * KMH, 50 * KMH, 25.0,
        faults=Faults(frame_stall=((6.0, 6.5),)),
        criteria=Criteria(no_collision=True, must_visit=("MRM",),
                          final_states=("SAFE_STOP",)), tags=("STM-04",)))
    sc.append(Scenario(
        "LDW-drift-70", lambda: tracks.straight(800.0), 70 * KMH, 70 * KMH, 12.0, mode="MANUAL",
        e_psi0=0.0, manual_steer=lambda t: 0.004 if 2.0 <= t < 2.6 else 0.0, driver=(),
        criteria=Criteria(no_collision=True, ldw_warn_expected=True), tags=("ADS-02",)))
    sc.append(Scenario(
        "TSR-limit-60to40", lambda: tracks.straight(900.0), 60 * KMH, 60 * KMH, 30.0,
        signs=(Sign(150.0, 40 * KMH),),
        criteria=Criteria(no_collision=True, v_ss_tol=0.5, final_states=("ENGAGED",)),
        tags=("ADS-04", "CTL-11")))
    sc.extend(planning_catalogue())
    return sc


# --- regulatory integration scenarios (TASK U); every number is PROPOSED / surrogate ---------
HANDS_OFF = (0.0, 1e9, "hands_on", False)
EYES_OFF = (2.0, 14.0, "eyes_on_road", False)
UNRESPONSIVE = (0.0, 1e9, "responsive", False)
MOTORWAY_KMH = 120.0         # Thailand designated motorway limit (secondary source, rules.py)


def _reg(name: str, road, v_kmh: float, t_end: float, script: DriverScript,
         criteria: Criteria, tags: tuple[str, ...], profile: str = "R171",
         actors: tuple[Actor, ...] = (), v0: float = 15.0,
         steer: Callable[[float], float] | None = None,
         v_legal_kmh: float = 0.0) -> Scenario:
    """v0 = 54 km/h: T4 only engages at v <= v_engage_max = 16.7 m/s, the setpoint is v_kmh."""
    return Scenario(name, road, v0=v0, v_set=v_kmh * KMH, t_end=t_end, actors=actors,
                    driver_script=script, hmi_profile=profile, manual_steer=steer,
                    v_legal_kmh=v_legal_kmh, criteria=criteria, tags=("REG",) + tags)


def regulatory_catalogue() -> list[Scenario]:
    """DMS escalation, risk-mitigation stop, driver torque override and a Thai motorway overtake.

    Meant for a run with StackConfig(hmi_enabled=True, legal_speed_cap=True) (and
    behavior_enabled=True for the motorway overtake); with the defaults they are ordinary
    drives. Timings are the adas/hmi surrogate readings of UN R171 / UN R79_B1 - not compliant.
    """
    stop = Criteria(no_collision=True, must_visit=("MRM",), final_states=("SAFE_STOP",))
    hands = Criteria(no_collision=True, must_visit=("ENGAGED",))

    def curve() -> Path:
        return _arc_clothoid(100.0, 60.0)                        # R = 100 m, right-hand

    def override(t: float) -> float:
        """Steady arc steer before the event, a 1 s opposing input, then the arc steer again."""
        if 8.0 <= t < 9.0:
            return 0.16
        return 0.027 if t >= 8.0 else 0.0

    return [
        # R171: hands-off -> VISUAL 5 s -> ACOUSTIC 15 s -> RMF 25 s -> MRM to a stop
        _reg("REG-hands-off-25-40-r171", lambda: tracks.straight(2000.0), 90.0, 40.0,
             (HANDS_OFF,), hands, ("HMI", "RMF")),
        # R79_B1: optical 15 s, acoustic 30 s, deactivation 60 s (not reached inside 40 s)
        _reg("REG-hands-off-25-40-r79b1", lambda: tracks.straight(2000.0), 90.0, 40.0,
             (HANDS_OFF,), hands, ("HMI",), profile="R79_B1"),
        # R171 eyes-off: VISUAL 5 s -> ACOUSTIC 8 s; the condition clears before the RMF delay
        _reg("REG-eyes-off-12", lambda: tracks.straight(1200.0), 90.0, 20.0,
             (EYES_OFF,), hands, ("HMI",)),
        # unresponsive driver: the RMF delay collapses to the acoustic onset -> MRM -> stop
        _reg("REG-unresponsive-rmf-stop", lambda: tracks.straight(2000.0), 90.0, 60.0,
             (HANDS_OFF, UNRESPONSIVE), stop, ("HMI", "RMF")),
        # driver torque opposes the command for 1 s on a curve -> override -> hand-back
        _reg("REG-torque-override-curve", curve, 54.0, 12.0, (),
             Criteria(no_collision=True, final_states=("STANDBY",)), ("HMI", "OVR"),
             steer=override),
        # Thai 3-lane motorway: keep left, overtake on the right, v_legal 120 km/h (v_set 130)
        _reg("TH-motorway-overtake-3lane", lambda: tracks.straight(2500.0), 130.0, 45.0, (),
             Criteria(no_collision=True, min_gap=1.0, final_states=("ENGAGED",)),
             ("PLN", "OT", "TH"),
             actors=(Actor(1, _ahead(60.0), 80.0 * KMH),), v_legal_kmh=MOTORWAY_KMH),
    ]


# --- localization campaign (loc_mode="est"); acceptance numbers are PROPOSED ------------------

POLE_SPACING = 40.0      # [m] PROPOSED landmark density (design §9: one per 30-50 m)
POLE_OFFSET = 5.0        # [m] both road sides


def poles_along(length: float, spacing: float = POLE_SPACING,
                offset: float = POLE_OFFSET) -> tuple[tuple[float, float], ...]:
    n = int(length // spacing)
    return tuple((j * spacing + (0.5 * spacing if side < 0 else 0.0), side * offset)
                 for j in range(1, n) for side in (1.0, -1.0))


def _loc(name, road, length, v_kmh, t_end, criteria, faults=Faults(), tags=()) -> Scenario:
    return Scenario(name, road, v0=v_kmh * KMH, v_set=v_kmh * KMH, t_end=t_end,
                    faults=faults, criteria=criteria, poles=poles_along(length),
                    tags=("LOC",) + tags)


def loc_catalogue() -> list[Scenario]:
    """Scenarios meant for loc_mode="est" (EKF station + map trust gate + M9)."""
    arc_len = 40.0 + 2 * CLOTHOID_LEN + 110.0 + 300.0
    nominal = Criteria(e_y_rms=0.20, e_y_max=0.50, a_y_max=3.0, final_states=("ENGAGED",))
    return [
        _loc("LOC-arc-R100-60", lambda: _arc_clothoid(100.0, 110.0), arc_len, 60, 25.0, nominal),
        _loc("LOC-scurve-50", _s_curve_clothoid, 600.0, 50, 25.0, nominal),
        # map wrong from t=0: M9 must refuse to hand over (the map is never trusted, the
        # landmarks never associate) -> the system must never engage.
        _loc("LOC-map-offset-20m-at-start-50", lambda: _arc_clothoid(100.0, 110.0), arc_len, 50,
             25.0, Criteria(no_collision=True, final_states=("STANDBY",),
                            must_not_visit=("ENGAGED",)),
             Faults(map_ds=20.0), ("FLT",)),
        # local map error that starts after engagement (s >= 200 m, t ~ 14 s)
        _loc("LOC-map-offset-20m-50", lambda: _arc_clothoid(100.0, 110.0), arc_len, 50, 30.0,
             Criteria(no_collision=True, must_visit=("ENGAGED", "DEGRADED", "MRM")),
             Faults(map_ds=20.0, map_s_from=200.0), ("FLT",)),
        _loc("LOC-map-kappa-x2-50", lambda: _arc_clothoid(100.0, 110.0), arc_len, 50, 25.0,
             Criteria(no_collision=True, e_y_max=0.7, must_visit=("DEGRADED",)),
             Faults(map_kappa_scale=2.0), ("FLT",)),
        _loc("LOC-landmark-blackout-50", lambda: tracks.straight(600.0), 600.0, 50, 30.0,
             # odometry-only station drift stays well inside sigma_s_max for 25 s
             # (measured sigma_s 0.30 m < 1.0 m [SIM-SURROGATE]): M9 must NOT degrade.
             Criteria(no_collision=True, e_y_max=0.50, final_states=("ENGAGED",),
                      must_not_visit=("DEGRADED",)),
             Faults(landmark_blackout=((5.0, 30.0),)), ("FLT",)),
    ]
