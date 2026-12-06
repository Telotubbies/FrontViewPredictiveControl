"""Surrogate sensors: oracle ground truth + noise (PER-01: privileged data confined here), and a
lane dead-reckoning tracker used when the measurement drops out (SAF-05: MRM holds the lane on
the last valid estimate).

Lane measurement: rear-axle Frenet errors from the map projection plus white Gaussian noise
(sigma_ey, sigma_epsi, sigma_kappa), measurement latency t_lat. Objects: along-road station
differences (straight-road approximation of the vehicle frame - a known simplification on
curves) plus noise; lateral rate from ActorTruth.v_l (no ego lateral-rate term in this model).
Dead reckoning (kinematic, rear-axle):  e_y' = v sin(e_psi),  e_psi' = v tan(delta)/L - v kappa.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from adas.core.types import LaneEstimate, ObjectKind, ObjectTrack, VehicleParams
from adas.road.path import Frenet
from adas.vehicle.plant import effective_wheelbase


@dataclass(frozen=True, slots=True)
class SensorConfig:
    sigma_ey: float = 0.03          # [m]
    sigma_epsi: float = 0.003       # [rad]
    sigma_kappa: float = 2e-4       # [1/m]
    t_lat: float = 0.05             # [s] lane measurement latency
    confidence: float = 0.9
    width: float = 3.5
    sigma_x: float = 0.15           # [m] object range
    sigma_v: float = 0.1            # [m/s] object range rate
    x_range: float = 150.0          # [m] forward object range
    x_range_back: float = 80.0      # [m] rear radar range (BSW/LCA)
    sigma_vy: float = 0.0           # [m/s] object lateral rate, PROPOSED; 0 keeps the rng stream


def measure_lane(truth: Frenet, t: float, dropped: bool, rng: np.random.Generator,
                 cfg: SensorConfig) -> LaneEstimate | None:
    if dropped:
        return None
    n = rng.normal(size=3)
    return LaneEstimate(e_y=truth.e_y + cfg.sigma_ey * n[0],
                        e_psi=truth.e_psi + cfg.sigma_epsi * n[1],
                        kappa=truth.kappa + cfg.sigma_kappa * n[2], width=cfg.width,
                        confidence=cfg.confidence, t_meas=t - cfg.t_lat)


@dataclass(frozen=True, slots=True)
class LaneFilterConfig:
    """Fixed-gain (steady-state Kalman, alpha-filter) correction of the dead-reckoned lane
    prediction. Gains swept on LK-*-60 [SIM-SURROGATE]; 1.0 disables the filter (raw feed).
    Without filtering, sigma_ey=0.03 / sigma_epsi=0.003 white noise added ~0.45 m/s^2 of a_y
    jitter at 60 km/h through the MPC (measured: 3.10 noisy vs 2.64 noise-free peak)."""
    g_ey: float = 0.35
    g_epsi: float = 0.25
    g_kappa: float = 0.3
    max_gap: float = 0.5        # [s] older previous estimate -> re-initialise from the measurement


@dataclass(frozen=True, slots=True)
class LaneTrack:
    est: LaneEstimate | None = None      # last valid measurement (or its propagation)
    t: float = 0.0                       # time the estimate refers to


def _propagate(e_y: float, e_psi: float, kappa: float, dt: float, v: float, delta: float,
               wheelbase: float) -> tuple[float, float]:
    n = max(1, int(math.ceil(dt / 0.01)))
    h = dt / n
    for _ in range(n):
        e_y += h * v * math.sin(e_psi)
        e_psi += h * (v * math.tan(delta) / wheelbase - v * kappa)
    return e_y, e_psi


def track_lane(meas: LaneEstimate | None, prev: LaneTrack, t: float, v: float, delta: float,
               p: VehicleParams, cfg: LaneFilterConfig = LaneFilterConfig()) -> LaneTrack:
    """Valid measurement -> propagate it over its latency and blend it with the dead-reckoned
    previous estimate (fixed gains); no measurement -> dead-reckon the previous estimate.
    t_meas is kept from the last REAL measurement, so the monitors see the true age; the
    propagated values are what the controllers use. Dead reckoning uses the understeer-
    corrected wheelbase (same nominal K as the controllers)."""
    wb = effective_wheelbase(v, p)
    have_meas = meas is not None and meas.valid
    have_prev = prev.est is not None
    if not have_meas and not have_prev:
        return prev
    if have_prev:
        pe_y, pe_psi = _propagate(prev.est.e_y, prev.est.e_psi, prev.est.kappa,
                                  max(0.0, t - prev.t), v, delta, wb)
    if not have_meas:
        est = LaneEstimate(pe_y, pe_psi, prev.est.kappa, prev.est.width, prev.est.confidence,
                           prev.est.t_meas, True)
        return LaneTrack(est, t)
    m_y, m_psi = _propagate(meas.e_y, meas.e_psi, meas.kappa, max(0.0, t - meas.t_meas), v,
                            delta, wb)
    m_k = meas.kappa
    if have_prev and t - prev.t <= cfg.max_gap and prev.est.t_meas >= t - cfg.max_gap:
        m_y = pe_y + cfg.g_ey * (m_y - pe_y)
        m_psi = pe_psi + cfg.g_epsi * (m_psi - pe_psi)
        m_k = prev.est.kappa + cfg.g_kappa * (m_k - prev.est.kappa)
    est = LaneEstimate(m_y, m_psi, m_k, meas.width, meas.confidence, meas.t_meas, True)
    return LaneTrack(est, t)


@dataclass(frozen=True, slots=True)
class ActorTruth:
    track_id: int
    s_rear: float
    l: float
    v: float
    a: float
    length: float
    width: float
    kind: ObjectKind
    v_l: float = 0.0                 # [m/s] lateral velocity in the path frame, + = to the right


def measure_objects(actors: list[ActorTruth], ego_s_front: float, ego_s_rear_bumper: float,
                    ego_l: float, v_ego: float, t: float, rng: np.random.Generator,
                    cfg: SensorConfig) -> list[ObjectTrack]:
    out = []
    for a in actors:
        x_rel = a.s_rear - ego_s_front
        if not (-cfg.x_range_back - a.length <= x_rel <= cfg.x_range):
            continue
        n = rng.normal(size=2)
        v_rel_y = a.v_l
        if cfg.sigma_vy > 0.0:                     # extra draw only when the noise is enabled
            v_rel_y += cfg.sigma_vy * rng.normal()
        out.append(ObjectTrack(track_id=a.track_id, x_rel=x_rel + cfg.sigma_x * n[0],
                               y_rel=a.l - ego_l, v_rel_x=a.v - v_ego + cfg.sigma_v * n[1],
                               v_rel_y=v_rel_y,
                               a_x=a.a, length=a.length, width=a.width, kind=a.kind,
                               t_meas=t))
    return out


def sign_objects(signs, ego_s_front: float, ego_l: float, t: float) -> list[ObjectTrack]:
    return [ObjectTrack(track_id=10_000 + i, x_rel=sg.s - ego_s_front, y_rel=sg.l - ego_l,
                        v_rel_x=0.0, length=0.1, width=0.8, kind=ObjectKind.SIGN,
                        speed_limit=sg.speed_limit, t_meas=t)
            for i, sg in enumerate(signs) if -5.0 <= sg.s - ego_s_front <= 100.0]


# --- localization sensors (MAP_LOCALIZATION_SLAM_DESIGN §9, loc_mode="est") -----------------

@dataclass(frozen=True, slots=True)
class OdoConfig:
    """Wheel odometry + gyro with the two systematic errors the EKF estimates [SIM-SURROGATE].
    v_m = v / (1 - wheel_scale_err) + n_v;  r_m = r + gyro_bias + n_r."""
    wheel_scale_err: float = 0.0    # k_v (true speed = v_m (1 - k_v))
    gyro_bias: float = 0.0          # [rad/s]
    sigma_v: float = 0.05           # [m/s]
    sigma_r: float = 0.002          # [rad/s]


@dataclass(frozen=True, slots=True)
class LandmarkSensorConfig:
    """Range-bearing detector of mapped roadside landmarks (poles / sign posts), measured from
    the rear axle with the same straight-road approximation as the object model (station
    difference as the longitudinal offset). No identity is reported (association is the EKF's)."""
    sigma_rho: float = 0.3          # [m]
    sigma_beta: float = 0.01        # [rad]
    range_max: float = 80.0         # [m]
    half_fov: float = 0.6           # [rad]
    t_lat: float = 0.0              # [s] detection latency (0: stamped at capture, no delay)


def measure_odometry(v: float, r: float, rng: np.random.Generator,
                     cfg: OdoConfig) -> tuple[float, float]:
    n = rng.normal(size=2)
    return (v / (1.0 - cfg.wheel_scale_err) + cfg.sigma_v * n[0],
            r + cfg.gyro_bias + cfg.sigma_r * n[1])


def rear_lateral_speed(v_y_cg: float, r: float, p: VehicleParams) -> float:
    """Lateral body speed at the rear axle (x forward, y right, r > 0 clockwise)."""
    return v_y_cg - p.l_r * r


def measure_landmarks(poles: tuple[tuple[float, float], ...], truth: Frenet,
                      rng: np.random.Generator,
                      cfg: LandmarkSensorConfig) -> list[tuple[float, float]]:
    """Return [(rho, beta)] for every TRUE landmark (s, l) inside range and field of view;
    beta > 0 = to the right of the heading."""
    out = []
    for s_j, l_j in poles:
        dx, dy = s_j - truth.s, l_j - truth.e_y
        rho = math.hypot(dx, dy)
        beta = math.atan2(dy, dx) - truth.e_psi
        if dx <= 0.0 or rho > cfg.range_max or abs(beta) > cfg.half_fov:
            continue
        n = rng.normal(size=2)
        out.append((rho + cfg.sigma_rho * n[0], beta + cfg.sigma_beta * n[1]))
    return out
