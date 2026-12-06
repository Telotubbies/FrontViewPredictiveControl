"""Responsibility-Sensitive Safety envelope (Shalev-Shwartz et al. 2017) as the last layer before actuation.

A faithful Python implementation of the RSS longitudinal / lateral safe distances and the proper
response (the reference C++ library ad-rss-lib, LGPL-2.1, is not required; formulas follow the paper):

  d_lon = max(0, v_r*rho + a_max*rho^2/2 + (v_r + rho*a_max)^2 / (2*b_min) - v_f^2 / (2*b_max))
  d_lat = mu + [ v1*rho + a_lat*rho^2/2 + (v1 + rho*a_lat)^2/(2*b_lat) ]
             - [ v2*rho - a_lat*rho^2/2 - (v2 - rho*a_lat)^2/(2*b_lat) ]      (v1, v2 towards each other)

Proper response: unsafe longitudinally -> brake at least b_min until the distance is safe again;
unsafe laterally -> do not steer further towards the object (it does not brake laterally or steer away: a
conservative, partial response). [SIM-CARLA, not validated]
Frame: path frame of the stack (s forward, l to the right, e_y > 0 right, delta > 0 right).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from adas.core.types import ActuatorCmd


@dataclass(frozen=True, slots=True)
class RssParams:
    rho: float = 0.5            # [s] response time
    a_max_lon: float = 2.5      # [m/s^2] max ego acceleration during rho
    b_min_lon: float = 4.0      # [m/s^2] ego braking it is guaranteed to apply
    b_max_lon: float = 8.0      # [m/s^2] hardest braking of the car in front
    a_max_lat: float = 0.5      # [m/s^2] lateral acceleration during rho
    b_min_lat: float = 0.8      # [m/s^2] lateral braking
    mu: float = 0.3             # [m] lateral fluctuation margin
    lat_overlap_m: float = 1.0  # [m] longitudinal margin for "alongside"
    ttc_min_ignore: float = 0.0


def d_lon_min(v_rear: float, v_front: float, p: RssParams = RssParams()) -> float:
    """Minimum safe longitudinal gap between a follower (v_rear) and the leader (v_front)."""
    v_r = max(0.0, v_rear)
    d = (v_r * p.rho + 0.5 * p.a_max_lon * p.rho ** 2
         + (v_r + p.rho * p.a_max_lon) ** 2 / (2.0 * p.b_min_lon)
         - max(0.0, v_front) ** 2 / (2.0 * p.b_max_lon))
    return max(0.0, d)


def d_lat_min(v1: float, v2: float, p: RssParams = RssParams()) -> float:
    """Minimum safe lateral gap; v1, v2: lateral speeds of the two cars TOWARDS each other (+, negative = moving away).
    Both cars may accelerate towards each other for rho and then brake at b_min_lat, so BOTH terms are added."""
    def stop(v: float) -> float:
        vr = max(0.0, v + p.rho * p.a_max_lat)
        return v * p.rho + 0.5 * p.a_max_lat * p.rho ** 2 + vr * vr / (2.0 * p.b_min_lat)
    return max(p.mu, p.mu + stop(v1) + stop(v2))


@dataclass(frozen=True, slots=True)
class RssObject:
    s_rear: float     # [m] rear of the object on the path
    l: float          # [m] lateral position (+ right)
    v: float          # [m/s] longitudinal speed along the path
    length: float
    width: float
    v_l: float = 0.0  # [m/s] lateral speed (+ right)


@dataclass(frozen=True, slots=True)
class RssResult:
    lon_unsafe: bool
    lat_unsafe_right: bool
    lat_unsafe_left: bool
    gap: float
    d_min: float
    cmd: ActuatorCmd


def proper_response(cmd: ActuatorCmd, s_front: float, ego_l: float, ego_w: float, v: float,
                    objs, p: RssParams = RssParams(), v_l_ego: float = 0.0) -> RssResult:
    """Apply the RSS proper response to the stack's command; `objs` are RssObject (tracked, ego path frame)."""
    lon, latr, latl = False, False, False
    gap_out, dmin_out = math.inf, 0.0
    for o in objs:
        gap = o.s_rear - s_front
        d_l = o.l - ego_l                               # + object is to the right
        lat_gap = abs(d_l) - 0.5 * (ego_w + o.width)
        in_lane = lat_gap < 0.0
        if gap >= -o.length - p.lat_overlap_m and in_lane:
            if gap >= 0.0:
                dm = d_lon_min(v, o.v, p)
                if gap < dm and (gap < gap_out):
                    lon, gap_out, dmin_out = True, gap, dm
        if gap < p.lat_overlap_m and gap > -(o.length + p.lat_overlap_m) - 4.5 and not in_lane:
            toward_ego = (-v_l_ego if d_l > 0 else v_l_ego)       # ego lateral speed towards the object
            toward_obj = (-o.v_l if d_l > 0 else o.v_l)           # object lateral speed towards ego
            dl = d_lat_min(toward_ego, toward_obj, p)
            if lat_gap < dl:
                if d_l > 0:
                    latr = True
                else:
                    latl = True
    a, delta = cmd.accel, cmd.delta
    if lon:
        a = min(a, -p.b_min_lon)
    if latr:
        delta = min(delta, 0.0)
    if latl:
        delta = max(delta, 0.0)
    out = cmd if (a == cmd.accel and delta == cmd.delta) else replace(cmd, accel=a, delta=delta)
    return RssResult(lon, latr, latl, gap_out, dmin_out, out)
