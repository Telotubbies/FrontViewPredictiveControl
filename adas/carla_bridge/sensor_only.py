"""Config R: the car perceives everything itself [SIM-CARLA, not validated].

--sensor-only runs a CARLA loop whose ONLY simulator-derived inputs are sensors: GNSS (own
noise + bias model), IMU, wheel speed (own noise model), RGB camera, LiDAR, radar, plus the
offline HD map (the reference path and the traffic-light / speed-limit landmark positions).
Truth (ego pose, actor list, light state) lives in `TruthOracle`, used by the logger and the
run terminator only. The loop sees the world through `LoopSession` / `GuardedWorld`, which
raise `TruthLeakError` on any truth access (docs/design/ADAS_SENSOR_ONLY_ARCHITECTURE.md R0).

Pure parts (noise models, EKF, clustering, tracker, light projection) are numpy only and are
unit tested offline; the CARLA adapters are thin.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

from adas.carla_bridge.sensors import FrameBuffer, SensorConfig, SensorFrame, SensorRig
from adas.core.types import LaneEstimate, ObjectKind
from adas.road.path import Path
from adas.sim.sensors import ActorTruth

log_ = logging.getLogger("adas.carla_bridge.sensor_only")
MAP_LANE_S = 8.0          # [s] how long the HD-map lane may replace a blind camera
MAP_LANE_S_LONG = 25.0     # [s] same with the long-map-lane opt-in (junctions without markings)
MAP_LANE_CONF = 0.7
FAR_X_MIN = 30.0           # [m] radar-only measurements start here (the LiDAR is thin beyond)
HEAD_Z = 3.2              # [m] signal head height above the road (the map's z/height are mesh offsets)
STRIP_MIN_DEPTH = 9.0      # [m] closer than this the head leaves the image
HEAD_Z_MIN, HEAD_Z_MAX = 2.0, 7.0   # [m] plausible signal head heights over the road
STRIP_LAT_M = 1.0          # [m] lateral pose uncertainty of the strip column
STRIP_YAW_RAD = 0.035      # [rad] heading uncertainty of the strip column
HEAD_DZ = (0.0, -0.4, 0.4, -0.8, 0.8)
OBJ_LAT_GATE_WIDE = 5.5    # [m] with wide-objects: adjacent lanes are tracked and handed to the stack
OBJ_LAT_GATE = 1.6         # [m] only objects within this lateral distance of the ego centreline feed the stack
LANE_UPD_V = 0.5          # [m/s] below this the lane camera does not update the pose (no new information)
LIDAR_LOC_EVERY = 2       # scan-to-map every n-th tick (10 Hz)
ZUPT_V = 0.03             # [m/s] wheel speed below this: the car is standing still (ZUPT)
EDGE_STATIC_L = 1.3        # [m] a static vehicle-sized object further off the path is not a hazard
PED_STATIC_L = 1.1         # [m] static pedestrian-sized objects further off the path are ignored


SO_OPTS = ("gnss-bias", "long-map-lane", "light-strip", "radar-far", "own-track-lane",
           "ekf-robust", "lidar-loc", "lidar-odom", "rss", "deskew", "deskew-rev", "pp-det", "lane-net", "wide-objects", "map-lane-change", "parallel", "async-loc", "pp-surround", "occ-grid", "learned-pred")


@dataclass(frozen=True, slots=True)
class SoOptions:
    """Opt-in switches of the config R front end (all off = the previous behaviour)."""
    gnss_bias: bool = False        # GNSS Gauss-Markov bias as EKF states
    light_strip: bool = False      # traffic light colour by a haze-robust lit-lamp strip search (any head height)
    radar_far: bool = False        # radar-only vehicle measurements beyond 30 m where the LiDAR is thin
    own_track_lane: bool = False   # the lane camera updates the EKF only when it is guided by its own track (a prior-guided fit echoes the prior)
    long_map_lane: bool = False    # the HD-map lane carries a blind camera for MAP_LANE_S_LONG, not MAP_LANE_S
    ekf_robust: bool = False       # wait for the GNSS to settle before init, gate-inflation + reseed when the EKF is lost
    lidar_loc: bool = False        # GICP scan-to-map (offline point-cloud map) pose update (adas/localization/lidar_loc.py)
    lidar_odom: bool = False       # KISS-ICP odometry: speed + yaw-rate update
    deskew: bool = False           # LiDAR motion de-skew with wheel speed + gyro (adas/perception/sync.py)
    deskew_rev: bool = False       # same with the opposite time convention (scan stamped at the sweep start)
    pp_det: bool = False           # PointPillars 3D detections replace the grid clustering (adas/perception/pointpillars.py)
    lane_net: bool = False         # learned lane-marking segmentation feeds the lane fit (adas/perception/lane_learned.py)
    wide_objects: bool = False     # adjacent-lane objects reach the stack (lane change, BSW): lateral gate OBJ_LAT_GATE_WIDE
    map_lane_change: bool = False  # solid/dashed left/right from the HD-map lane_change attribute at the EKF station
    pp_surround: bool = False      # PointPillars on 4 rotated copies of the scan: 360 degree detections
    occ_grid: bool = False         # late-fusion BEV occupancy: static obstacles in the ego corridor the tracker does not explain
    learned_pred: bool = False     # learned multi-modal predictor (adas/prediction/learned.py) feeds the lattice
    parallel: bool = False         # lane camera and object detection run in worker threads (joined before the stack)
    async_loc: bool = False        # scan-to-map in a worker thread, applied one tick late as a delayed measurement
    rss: bool = False              # RSS proper response (adas/safety/rss.py) as the last layer before actuation

    @staticmethod
    def from_names(names) -> "SoOptions":
        bad = [n for n in names if n not in SO_OPTS]
        if bad:
            raise ValueError(f"unknown --so-opt {bad}; choose from {SO_OPTS}")
        return SoOptions(**{n.replace("-", "_"): True for n in names})


class TruthLeakError(RuntimeError):
    """The stack path touched simulator ground truth under --sensor-only."""


# ---------------------------------------------------------------------------------- guards

class ForbiddenTruth:
    """Placeholder for a truth field: any use raises."""

    def __init__(self, what: str) -> None:
        object.__setattr__(self, "_what", what)

    def _boom(self, *_a, **_k):
        raise TruthLeakError(f"sensor-only: access to simulator truth '{self._what}'")

    __getattr__ = __iter__ = __len__ = __call__ = __getitem__ = __float__ = _boom


class LoopSession:
    """What the sensor-only loop may use of the simulator session: actuation, tick, frame id.

    Any other attribute (vehicle, map, world.get_actors ...) raises TruthLeakError."""
    _ALLOWED = frozenset({"apply_control", "set_lights", "steer_angle_rad", "max_steer_deg"})

    def __init__(self, session) -> None:
        object.__setattr__(self, "_s", session)

    def __getattr__(self, name: str):
        if name in LoopSession._ALLOWED:
            return getattr(self._s, name)
        raise TruthLeakError(f"sensor-only: loop touched session.{name}")

    def tick(self) -> None:
        self._s.world.tick()

    def frame(self) -> int:
        return int(self._s.world.get_snapshot().frame)


class GuardedWorld:
    """CarlaWorld as seen by the sensor-only loop: truth builders raise, scenario hooks pass."""

    def __init__(self, world) -> None:
        object.__setattr__(self, "_w", world)

    def obs(self, *_a, **_k):
        raise TruthLeakError("sensor-only: CarlaWorld.obs builds WorldObs from truth")

    def __getattr__(self, name: str):
        if name in ("_truth", "_all_actors", "_solid_lines", "actors", "session", "vru"):
            raise TruthLeakError(f"sensor-only: loop touched world.{name}")
        return getattr(self._w, name)


@dataclass(frozen=True, slots=True)
class _ScenarioTick:
    """What the scenario rigs (VRU trigger, lead brake) read of the ego: truth, but they actuate
    the other actors only; nothing here reaches the driving stack."""
    t: float
    s_front: float
    s_back: float
    ego_l: float
    v: float


@dataclass
class TruthOracle:
    """Ground truth for METRICS only (log columns, collision-based termination)."""
    session: object
    world: object
    path: Path
    p: object

    def ego(self):
        from adas.carla_bridge.world import read_ego
        return read_ego(self.session)

    def lateral(self, s_hint: float):
        from adas.carla_bridge.bridge import plant_state_from_truth
        from adas.control.common import make_lateral_input
        e = self.ego()
        return e, make_lateral_input(plant_state_from_truth(e.truth, e.delta, e.a), self.path,
                                     self.p, s_hint)

    def actors(self, s_ego: float):
        return tuple(self.world._truth(a, s_ego) for a in self.world._all_actors())

    @property
    def collided(self) -> bool:
        return bool(self.session.collided)


# ---------------------------------------------------------------------------- noise models

@dataclass(frozen=True, slots=True)
class SensorNoise:
    gnss_sigma: float = 1.5          # [m] horizontal white noise
    gnss_bias_sigma: float = 1.0     # [m] Gauss-Markov bias
    gnss_bias_tau: float = 120.0     # [s]
    gnss_period: int = 2             # ticks between fixes (10 Hz at 20 Hz)
    gyro_sigma: float = 0.01         # [rad/s]
    gyro_bias_sigma: float = 0.002   # [rad/s] constant bias drawn per run
    accel_sigma: float = 0.05        # [m/s^2]
    wheel_scale_sigma: float = 0.005
    wheel_quant: float = 0.02        # [m/s]


class Gnss:
    """Local-frame GNSS fix: truth position + Gauss-Markov bias + white noise (held 10 Hz)."""

    def __init__(self, noise: SensorNoise, dt: float, rng: np.random.Generator) -> None:
        self.n, self.dt, self.rng = noise, dt, rng
        self.bias = rng.normal(0.0, noise.gnss_bias_sigma, 2)
        self.k, self.last = 0, None

    def fix(self, x: float, y: float) -> tuple[np.ndarray, bool]:
        n = self.n
        a = math.exp(-self.dt / n.gnss_bias_tau)
        self.bias = a * self.bias + math.sqrt(1.0 - a * a) * self.rng.normal(0.0, n.gnss_bias_sigma, 2)
        new = self.k % n.gnss_period == 0 or self.last is None
        if new:
            self.last = np.array([x, y]) + self.bias + self.rng.normal(0.0, n.gnss_sigma, 2)
        self.k += 1
        return self.last, new


class WheelSpeed:
    def __init__(self, noise: SensorNoise, rng: np.random.Generator) -> None:
        self.n, self.rng = noise, rng
        self.scale = 1.0 + rng.normal(0.0, noise.wheel_scale_sigma)

    def read(self, v_true: float) -> float:
        q = self.n.wheel_quant
        return round(self.scale * v_true / q) * q


# --------------------------------------------------------------------------------- pose EKF

def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True, slots=True)
class EkfConfig:
    q_pos: float = 0.02          # [m] per sqrt(s)
    q_psi: float = 0.01
    q_v: float = 0.3
    r_gnss: float = 2.5          # [m] GNSS xy sigma seen by the filter (white noise + bias)
    gate_gnss: float = 9.21      # chi2 2 dof 99 %
    r_v: float = 0.1
    r_ey: float = 0.15           # [m] lane-camera lateral
    r_epsi: float = 0.03         # [rad]
    gate_ey: float = 1.5         # [m] innovation gate of the camera lateral
    gate_epsi: float = 0.25
    gnss_bias: bool = False      # opt-in: GNSS Gauss-Markov bias as filter states (observable via the lane camera)
    bias_sigma: float = 1.0      # [m] stationary sigma of the modelled GNSS bias
    bias_tau: float = 120.0      # [s]
    r_gnss_white: float = 1.6    # [m] GNSS white noise when the bias is modelled
    robust: bool = False         # opt-in: reseed from the GNSS after RESEED_REJ consecutive rejected fixes
    r_lidar_xy: float = 0.35     # [m] scan-to-map position sigma
    r_lidar_psi: float = 0.015   # [rad]
    gate_lidar: float = 13.8     # chi2 2 dof 99.9 %
    gate_lidar_psi: float = 0.2


RESEED_REJ = 15       # consecutive rejected GNSS fixes (1.5 s at 10 Hz) before the filter reseeds
DEGRADED_S = 3.0      # [s] positional trust after a reseed
GNSS_SETTLE_FIXES = 10   # fixes averaged before the filter starts (ekf-robust)


class PoseEkf:
    """[x, y, psi, v, gyro bias (, GNSS bias x, y)] EKF: gyro/accel predict, wheel-speed + GNSS +
    lane-camera updates.

    The lane camera and the HD-map path give the accurate lateral / heading constraint (map
    matching) and make the gyro bias observable; GNSS only bounds the longitudinal drift. With
    cfg.gnss_bias the slowly varying GNSS bias is a state: the camera makes its lateral part
    observable, so the lateral position stays accurate while the camera is blind (junctions, fog).
    x, y are the actor origin like PlantState.
    """

    def __init__(self, x: float, y: float, psi: float, v: float, cfg: EkfConfig = EkfConfig()) -> None:
        self.cfg = cfg
        self.N = 7 if cfg.gnss_bias else 5
        self.x = np.zeros(self.N)
        self.x[:5] = [x, y, psi, v, 0.0]
        d = [4.0, 4.0, 0.05, 0.1, 0.004 ** 2]
        if cfg.gnss_bias:
            d += [cfg.bias_sigma ** 2] * 2
        self.P = np.diag(d)
        self.n_update = {"gnss": 0, "ey": 0, "epsi": 0, "rej": 0, "lidar": 0, "lidar_rej": 0, "reseed": 0}
        self.rej_run = 0             # consecutive rejected GNSS fixes
        self.lidar_rej_run = 0
        self.since_lidar = 10 ** 6    # predict ticks since the last accepted scan-to-map update
        self.degraded_until = -1.0   # [s] the EKF was reseeded: positional trust is DEGRADED until then

    def _h(self, **idx: float) -> np.ndarray:
        h = np.zeros(self.N)
        for k, val in idx.items():
            h[int(k[1:])] = val
        return h

    def zupt(self, r_gyro: float, sigma: float = 0.01) -> None:
        """Zero-velocity update: a stopped car does not rotate, so the gyro reads its bias."""
        self._update(self._h(i4=1.0), r_gyro - self.x[4], sigma ** 2)

    def predict(self, r: float, a: float, dt: float, standstill: bool = False) -> None:
        self.since_lidar += 1
        px, py, psi, v, b = self.x[:5]
        rr = 0.0 if standstill else r - b          # standstill: heading is held, not integrated
        self.x[:5] = [px + v * math.cos(psi) * dt, py + v * math.sin(psi) * dt,
                      wrap(psi + rr * dt), max(0.0, v + a * dt), b]
        F = np.eye(self.N)
        F[0, 2], F[0, 3] = -v * math.sin(psi) * dt, math.cos(psi) * dt
        F[1, 2], F[1, 3] = v * math.cos(psi) * dt, math.sin(psi) * dt
        F[2, 4] = 0.0 if standstill else -dt
        c = self.cfg
        q = [c.q_pos ** 2 * dt, c.q_pos ** 2 * dt, c.q_psi ** 2 * dt, c.q_v ** 2 * dt, (2e-4) ** 2 * dt]
        if c.gnss_bias:
            al = math.exp(-dt / c.bias_tau)
            F[5, 5] = F[6, 6] = al
            q += [c.bias_sigma ** 2 * (1.0 - al * al)] * 2
        self.P = F @ self.P @ F.T + np.diag(q)
        if c.gnss_bias:
            self.x[5:7] *= F[5, 5]

    def _update(self, H: np.ndarray, y: float, R: float, gate: float | None = None) -> bool:
        if not math.isfinite(y):
            self.n_update["rej"] += 1
            return False
        S = float(H @ self.P @ H) + R
        if gate is not None and abs(y) > gate:
            self.n_update["rej"] += 1
            return False
        K = self.P @ H / S
        self.x = self.x + K * y
        self.x[2] = wrap(self.x[2])
        self.P = (np.eye(self.N) - np.outer(K, H)) @ self.P
        return True

    def update_speed(self, v_meas: float) -> None:
        self._update(self._h(i3=1.0), v_meas - self.x[3], self.cfg.r_v ** 2)

    def update_gnss(self, z: np.ndarray) -> None:
        if not np.all(np.isfinite(z)):
            self.n_update["rej"] += 1
            return
        c = self.cfg
        H = np.zeros((2, self.N))
        H[0, 0] = H[1, 1] = 1.0
        pred = self.x[:2].copy()
        if c.gnss_bias:
            H[0, 5] = H[1, 6] = 1.0
            pred = pred + self.x[5:7]
        r = c.r_gnss_white if c.gnss_bias else c.r_gnss
        y = z - pred
        S = H @ self.P @ H.T + np.eye(2) * r ** 2
        gate = c.gate_gnss if not c.robust else c.gate_gnss * (1.0 + 0.5 * min(self.rej_run, 10))
        mahal = float(y @ np.linalg.solve(S, y))
        if not math.isfinite(mahal) or mahal > gate:
            self.n_update["rej"] += 1
            self.rej_run += 1
            if c.robust and self.rej_run >= RESEED_REJ and self.since_lidar > 40:
                self.reseed(z)
            return
        self.rej_run = 0
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(self.N) - K @ H) @ self.P
        self.n_update["gnss"] += 1

    def reseed(self, z: np.ndarray, t: float = 0.0) -> None:
        """Lost filter: take the GNSS fix as the position again (wide P), keep heading and speed."""
        self.x[:2] = z
        if self.cfg.gnss_bias:
            self.x[5:7] = 0.0
        self.P[:2, :2] = np.eye(2) * 16.0
        self.P[2, 2] = max(self.P[2, 2], 0.05 ** 2)
        self.rej_run = 0
        self.n_update["reseed"] += 1
        self.degraded_until = t + DEGRADED_S

    def update_pose(self, x: float, y: float, psi: float) -> bool:
        """Absolute pose from LiDAR scan-to-map (map frame): xy gated by chi2, heading by an angle gate."""
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(psi)):
            self.n_update["lidar_rej"] += 1
            return False
        c = self.cfg
        H = np.zeros((2, self.N))
        H[0, 0] = H[1, 1] = 1.0
        y2 = np.array([x, y]) - self.x[:2]
        S = H @ self.P @ H.T + np.eye(2) * c.r_lidar_xy ** 2
        mahal = float(y2 @ np.linalg.solve(S, y2))
        if not math.isfinite(mahal) or mahal > c.gate_lidar or abs(wrap(psi - self.x[2])) > c.gate_lidar_psi:
            self.n_update["lidar_rej"] += 1
            self.lidar_rej_run += 1
            if c.robust and self.lidar_rej_run >= 10 and self.rej_run >= 3:
                self.x[:2] = (x, y)                  # GNSS and filter disagree with the map: trust the map
                self.x[2] = psi
                self.P[:2, :2] = np.eye(2) * 4.0
                self.P[2, 2] = 0.05 ** 2
                self.lidar_rej_run = 0
                self.n_update["reseed"] += 1
            return False
        self.lidar_rej_run = 0
        self.since_lidar = 0
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y2
        self.P = (np.eye(self.N) - K @ H) @ self.P
        if self._update(self._h(i2=1.0), wrap(psi - self.x[2]), c.r_lidar_psi ** 2):
            pass
        self.n_update["lidar"] += 1
        return True

    def update_odom(self, v_odo: float, r_odo: float, r_gyro: float, sig_v: float = 0.15, sig_r: float = 0.05) -> None:
        """LiDAR-odometry speed and yaw rate: the yaw rate against the raw gyro observes its bias."""
        self._update(self._h(i3=1.0), v_odo - self.x[3], sig_v ** 2, 1.5)
        self._update(self._h(i4=1.0), (r_gyro - r_odo) - self.x[4], sig_r ** 2, 0.2)

    def update_lane(self, e_y_meas: float, e_psi_meas: float, path: Path, s_hint: float,
                    sigma_scale: float = 1.0) -> None:
        """Camera lane (e_y > 0 right of the centre) against the HD-map path at the EKF pose."""
        f = path.project(float(self.x[0]), float(self.x[1]), float(self.x[2]), s_hint)
        nx, ny = -math.sin(f.psi_ref), math.cos(f.psi_ref)
        c = self.cfg
        if self._update(self._h(i0=nx, i1=ny), e_y_meas - f.e_y,
                        (c.r_ey * sigma_scale) ** 2, c.gate_ey):
            self.n_update["ey"] += 1
        f = path.project(float(self.x[0]), float(self.x[1]), float(self.x[2]), s_hint)
        if self._update(self._h(i2=1.0), wrap(e_psi_meas - f.e_psi),
                        (c.r_epsi * sigma_scale) ** 2, c.gate_epsi):
            self.n_update["epsi"] += 1


# ------------------------------------------------------------------------- object pipeline

@dataclass(frozen=True, slots=True)
class Cluster:
    x: float            # [m] ego-frame (forward) of the nearest point
    y: float            # [m] ego-frame lateral (right +) of the centroid
    x_far: float
    width: float
    height: float
    n: int


def grid_clusters(pts: np.ndarray, cell: float = 0.6, min_pts: int = 4) -> list[np.ndarray]:
    """Connected components of occupied xy cells (8-neighbourhood); returns point index arrays."""
    if len(pts) == 0:
        return []
    ij = np.floor(pts[:, :2] / cell).astype(int)
    cells: dict[tuple[int, int], list[int]] = {}
    for n, (i, j) in enumerate(ij):
        cells.setdefault((int(i), int(j)), []).append(n)
    seen, out = set(), []
    for key in cells:
        if key in seen:
            continue
        stack, members = [key], []
        seen.add(key)
        while stack:
            ci, cj = stack.pop()
            members.extend(cells[(ci, cj)])
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    nb = (ci + di, cj + dj)
                    if nb in cells and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        if len(members) >= min_pts:
            out.append(np.array(members))
    return out


def lidar_objects(pts: np.ndarray, ground_z: float, x_max: float = 70.0, x_min: float = 3.2, y_max: float = 3.0,
                  h_min: float = 0.3, h_max: float = 3.5, max_len: float = 9.0) -> list[Cluster]:
    """Obstacle clusters from a LiDAR scan in the EGO frame (x fwd, y right, z up from ground).

    Points between h_min and h_max above the ground inside the forward corridor are grouped; a
    cluster longer than max_len is a wall/building and dropped.
    """
    m = (pts[:, 0] > x_min) & (pts[:, 0] < x_max) & (np.abs(pts[:, 1]) < y_max)
    h = pts[:, 2] - ground_z
    m &= (h > h_min) & (h < h_max)
    sel = pts[m]
    out = []
    for idx in grid_clusters(sel):
        c = sel[idx]
        ext_x = float(c[:, 0].max() - c[:, 0].min())
        if ext_x > max_len:
            continue
        width = float(c[:, 1].max() - c[:, 1].min())
        height = float((c[:, 2] - ground_z).max())
        if width < 0.8 and ext_x < 0.8 and height > 2.1:       # pole / trunk / signal mast
            continue
        out.append(Cluster(float(c[:, 0].min()), float(c[:, 1].mean()), float(c[:, 0].max()),
                           float(c[:, 1].max() - c[:, 1].min()),
                           float((c[:, 2] - ground_z).max()), len(c)))
    return out


def radar_xyv(det: np.ndarray, mount_x: float = 0.0) -> np.ndarray:
    """Radar raw (n,4) [velocity_towards, azimuth, altitude, depth] -> (n,3) ego-frame x, y, vel."""
    if len(det) == 0:
        return np.zeros((0, 3))
    v, az, alt, d = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
    return np.c_[mount_x + d * np.cos(alt) * np.cos(az), d * np.cos(alt) * np.sin(az), v]


def radar_far_measurements(det: np.ndarray, near_meas_xy: list, pose: tuple[float, float, float],
                           path: Path, s_hint: float, v_ego: float, mount_x: float = 2.3,
                           mount_z: float = 0.6, x_min: float = FAR_X_MIN, l_max: float = 2.0,
                           cell: float = 2.5, min_pts: int = 2, ego_l: float = 0.0) -> list:
    """Vehicle-sized measurements from radar-only returns beyond the LiDAR's reliable range.

    det: raw (n,4) [vel_towards, azimuth, altitude, depth]. Returns inside the lane corridor
    that are not overhead (|z| < 2.2 m) are grouped on a coarse grid; a group of min_pts or more
    that no LiDAR cluster explains (near_meas_xy: ego-frame (x, y) of those) becomes a vehicle
    measurement with its radar absolute speed. Static far returns count only inside the lane.
    """
    if len(det) == 0:
        return []
    v, az, alt, d = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
    x = mount_x + d * np.cos(alt) * np.cos(az)
    y = d * np.cos(alt) * np.sin(az)
    z = mount_z + d * np.sin(alt)
    keep = (x >= x_min) & (np.abs(y) < l_max + 1.0) & (np.abs(z) < 2.2)
    for nx, ny in near_meas_xy:
        keep &= np.hypot(x - nx, y - ny) > 4.0
    pts = np.c_[x[keep], y[keep], v[keep]]
    out = []
    for idx in grid_clusters(pts[:, :2], cell=cell, min_pts=min_pts):
        c = pts[idx]
        i = int(np.argmin(c[:, 0]))
        wx, wy = _to_world(pose, float(c[i, 0]), float(c[i, 1]))
        f = path.project(wx, wy, pose[2], s_hint)
        v_fin = c[np.isfinite(c[:, 2]), 2]
        vabs = float(v_ego + np.median(v_fin)) if len(v_fin) else None
        if abs(f.e_y - ego_l) > l_max or (vabs is not None and abs(vabs) < 0.5 and abs(f.e_y - ego_l) > 1.2):
            continue
        out.append((f.s, f.e_y, 4.5, 1.8, ObjectKind.VEHICLE, vabs))
    return out


def _to_world(pose: tuple[float, float, float], x: float, y: float) -> tuple[float, float]:
    c, s_ = math.cos(pose[2]), math.sin(pose[2])
    return pose[0] + c * x - s_ * y, pose[1] + s_ * x + c * y


@dataclass
class _Track:
    tid: int
    s: float
    l: float
    v: float = 0.0
    hits: int = 1
    miss: int = 0
    length: float = 4.5
    width: float = 1.9
    kind: ObjectKind = ObjectKind.VEHICLE
    v_l: float = 0.0


class ObjectTracker:
    """Nearest-neighbour tracker in the path frame with alpha-beta speed; radar gives speed."""

    def __init__(self, dt: float, gate: float = 3.5, confirm: int = 2, drop: int = 6) -> None:
        self.dt, self.gate, self.confirm, self.drop = dt, gate, confirm, drop
        self.tracks: list[_Track] = []
        self._next = 1

    def update(self, meas: list[tuple[float, float, float, float, ObjectKind, float | None]],
               ego_l: float = 0.0) -> tuple[ActorTruth, ...]:
        """meas: (s_rear, l, length, width, kind, v_abs_or_None). Returns confirmed tracks."""
        used = set()
        for tr in self.tracks:
            best, bd = None, self.gate
            for i, m in enumerate(meas):
                if i in used:
                    continue
                d = math.hypot(m[0] - tr.s, m[1] - tr.l)
                if d < bd:
                    best, bd = i, d
            if best is None:
                tr.miss += 1
                tr.s += tr.v * self.dt
                continue
            used.add(best)
            s, l, ln, wd, kind, vabs = meas[best]
            v_fd = (s - tr.s) / self.dt
            v_meas = vabs if vabs is not None else v_fd
            tr.v += 0.35 * (v_meas - tr.v) if tr.hits > 1 else (v_meas - tr.v) * 0.6
            tr.v_l += 0.2 * ((l - tr.l) / self.dt - tr.v_l)
            tr.s, tr.l, tr.hits, tr.miss = s, l, tr.hits + 1, 0
            tr.length, tr.width, tr.kind = max(tr.length * 0.9, ln), wd, kind
        for i, m in enumerate(meas):
            if i not in used:
                self.tracks.append(_Track(self._next, m[0], m[1], m[5] or 0.0, length=m[2],
                                          width=m[3], kind=m[4]))
                self._next += 1
        self.tracks = [t for t in self.tracks if t.miss <= self.drop]
        return tuple(ActorTruth(t.tid, t.s, t.l, t.v, 0.0, t.length, max(t.width, 0.5), t.kind,
                                t.v_l if abs(t.v_l) < 3.0 else 0.0)
                     for t in self.tracks if t.hits >= self.confirm and t.miss <= 2
                     and self._relevant(t, ego_l))

    @staticmethod
    def _relevant(t: "_Track", ego_l: float = 0.0) -> bool:
        """A narrow static thing at the lane edge (post, hydrant, bin) is not a hazard; a
        pedestrian-sized object is kept when it is inside the path or moving."""
        static = abs(t.v) < 0.4 and abs(t.v_l) < 0.3
        if t.kind is not ObjectKind.PEDESTRIAN:
            return not (static and abs(t.l - ego_l) > EDGE_STATIC_L)
        return abs(t.l - ego_l) < PED_STATIC_L or abs(t.v) > 0.4 or abs(t.v_l) > 0.3


def corridor_measurements(clusters: list[Cluster], radar: np.ndarray, pose: tuple[float, float, float],
                          path: Path, s_hint: float, v_ego: float, l_max: float = 2.4,
                          radar_gate: float = 2.5, ego_l: float = 0.0) -> list:
    """Clusters (ego frame) -> path-frame measurements; radar detections near a cluster give its
    absolute speed v = v_ego + radial_velocity (median; CARLA radial velocity is negative when closing)."""
    x, y, psi = pose
    c, s_ = math.cos(psi), math.sin(psi)
    out = []
    for cl in clusters:
        wx, wy = x + c * cl.x - s_ * cl.y, y + s_ * cl.x + c * cl.y
        f = path.project(wx, wy, psi, s_hint)
        if abs(f.e_y - ego_l) > l_max:
            continue
        near = [r for r in radar if math.hypot(r[0] - cl.x, r[1] - cl.y) < radar_gate]
        near_v = [r[2] for r in near if math.isfinite(r[2])]
        vabs = float(v_ego + np.median(near_v)) if near_v else None
        ped = cl.width < 1.0 and cl.height < 2.1
        out.append((f.s, f.e_y, max(cl.x_far - cl.x, 0.5) if ped else 4.5,
                    max(cl.width, 0.4) if ped else max(cl.width, 1.8),
                    ObjectKind.PEDESTRIAN if ped else ObjectKind.VEHICLE, vabs))
    return out


# --------------------------------------------------------------------------- traffic lights

def cam_to_world_from_pose(x: float, y: float, z: float, psi: float, cam_x: float, cam_z: float
                           ) -> np.ndarray:
    """4x4 camera->world (CARLA axes: x fwd, y right, z up) from the ESTIMATED ego pose."""
    c, s = math.cos(psi), math.sin(psi)
    m = np.eye(4)
    m[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    m[:3, 3] = [x + c * cam_x, y + s * cam_x, z + cam_z]
    return m


def head_corners(center: np.ndarray, half_w: float = 0.45, half_h: float = 0.9) -> np.ndarray:
    """8 world corners of a light-head search box around a mapped head position."""
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                out.append(center + np.array([sx * half_w, sy * half_w, sz * half_h]))
    return np.array(out)


class LightFilter:
    """3-frame hysteresis on the colour read from the image (unknown frames hold the last colour
    for at most hold_n frames, then report UNKNOWN)."""

    def __init__(self, n: int = 3, hold_n: int = 10) -> None:
        self.n, self.hold_n = n, hold_n
        self.cur, self.cand, self.cnt, self.miss = None, None, 0, 0

    def step(self, color):
        from adas.planning.signals import LightColor
        if color is LightColor.UNKNOWN:
            self.miss += 1
            return self.cur if (self.cur is not None and self.miss <= self.hold_n) else LightColor.UNKNOWN
        self.miss = 0
        if color == self.cur:
            self.cand, self.cnt = None, 0
            return self.cur
        # red/yellow are adopted at once (safe side); green needs n consistent frames
        if color is not LightColor.GREEN or self.cur is None:
            self.cur, self.cand, self.cnt = color, None, 0
            return self.cur
        self.cnt = self.cnt + 1 if color == self.cand else 1
        self.cand = color
        if self.cnt >= self.n:
            self.cur, self.cand, self.cnt = color, None, 0
        return self.cur


# ------------------------------------------------------------------------------ CARLA rig

class SensorOnlyRig(SensorRig):
    """Camera + LiDAR (SensorRig) + GNSS + IMU + radar. `take` never reads the vehicle pose."""

    GEO_FIT_M = 200.0

    def __init__(self, sess, cfg: SensorConfig = SensorConfig()) -> None:
        super().__init__(sess, cfg)
        self._gnss_buf, self._imu_buf, self._radar_buf = FrameBuffer(), FrameBuffer(), FrameBuffer()
        try:
            self._spawn("sensor.other.gnss", 0.0, 2.0, self._on_gnss)
            self._spawn("sensor.other.imu", 0.0, 0.5, self._on_imu)
            self._spawn("sensor.other.radar", 2.3, 0.6, self._on_radar, horizontal_fov=40,
                        vertical_fov=10, range=100, points_per_second=4000)
        except Exception:
            self.close()
            raise
        self._geo = self._fit_geo(sess)

    @staticmethod
    def _fit_geo(sess) -> np.ndarray:
        """Linear (lat, lon) -> local (x, y) from the map's geo-reference (OpenDRIVE header)."""
        carla, m = sess._carla, sess.map
        pts = [(0.0, 0.0), (SensorOnlyRig.GEO_FIT_M, 0.0), (0.0, SensorOnlyRig.GEO_FIT_M)]
        g = [m.transform_to_geolocation(carla.Location(x=a, y=b, z=0.0)) for a, b in pts]
        ll = np.array([[q.latitude, q.longitude] for q in g])
        A = np.array([ll[1] - ll[0], ll[2] - ll[0]]).T / SensorOnlyRig.GEO_FIT_M   # d(ll)/d(xy)
        return np.concatenate([ll[0], np.linalg.inv(A).ravel()])

    def _on_gnss(self, ev) -> None:
        self._gnss_buf.put(ev.frame, (float(ev.latitude), float(ev.longitude)))

    def _on_imu(self, ev) -> None:
        self._imu_buf.put(ev.frame, (float(ev.gyroscope.z), float(ev.accelerometer.x)))

    def _on_radar(self, ev) -> None:
        self._radar_buf.put(ev.frame, np.frombuffer(ev.raw_data, np.float32).reshape(-1, 4).copy())

    def wheel_speed_true(self) -> float:
        """Speed the wheel-speed model digitises (body x velocity); adapter, never the stack."""
        v = self._sess.vehicle.get_velocity()
        yaw = math.radians(self._sess.vehicle.get_transform().rotation.yaw)
        return float(v.x * math.cos(yaw) + v.y * math.sin(yaw))

    def gnss_xy(self, frame: int) -> np.ndarray | None:
        ll = self._gnss_buf.take(frame)
        if ll is None:
            return None
        return self._geo[2:].reshape(2, 2) @ (np.array(ll) - self._geo[:2])

    def imu(self, frame: int) -> tuple[float, float] | None:
        return self._imu_buf.take(frame)

    def radar(self, frame: int) -> np.ndarray | None:
        return self._radar_buf.take(frame)

    def take(self, frame: int) -> SensorFrame | None:          # ground height is not read from the actor
        cam, lidar = self._cam_buf.take(frame), self._lidar_buf.take(frame)
        if cam is None or lidar is None:
            return None
        return SensorFrame(cam[0], lidar[0], cam[1], lidar[1], math.nan)


@dataclass
class SensorOnlyState:
    """Per-run state of the sensor-only front end."""
    ekf: PoseEkf | None = None
    tracker: ObjectTracker | None = None
    light_filters: dict = field(default_factory=dict)
    s_hint: float = 0.0
    zupt: bool = True
    loc_fut: object = None
    grid: object = None
    lidar_first: bool = True
    settle: list = field(default_factory=list)
    extra: dict = field(default_factory=lambda: {k: [] for k in
                        ("gt_s", "gt_e_y", "gt_psi_err", "est_s", "est_e_y", "est_x_err",
                         "gt_light", "est_light", "n_obj", "n_gt_obj", "gnss_err", "imu_a", "imu_r", "wheel_v", "v_gt", "obj_gap", "obj_l", "obj_w", "obj_v", "lane_ok", "cam_ey", "cam_epsi", "ekf_bias", "clusters", "ground_z", "tracks", "gt_e_psi", "est_e_psi", "t_loc_ms", "t_take_ms", "rss", "lidar_rmse", "lidar_ok", "ekf_reseed", "t_lane_ms", "t_obj_ms", "t_light_ms", "t_stack_ms", "t_loop_ms")})


def make_lidar_loc(map_name: str | None, opts: SoOptions):
    """(ScanToMap | None, LidarOdometry | None) for the opt-ins; missing package or map -> None + a warning."""
    from adas.localization import lidar_loc as ll
    lloc = lodo = None
    if opts.lidar_loc:
        path = ll.MAP_DIR / f"{map_name}.npz"
        if ll.have_small_gicp() and path.exists():
            lloc = ll.ScanToMap(ll.LidarMap.load(path))
        else:
            log_.warning("lidar-loc requested but small_gicp or %s is missing: running without", path)
    if opts.lidar_odom:
        if ll.have_kiss_icp():
            lodo = ll.LidarOdometry()
        else:
            log_.warning("lidar-odom requested but kiss_icp is missing: running without")
    return lloc, lodo


MODEL_DIR = "~/fvpc_models"
PP_WEIGHTS = ("pointpillars/carla_ft.pth", "pointpillars/kitti_epoch_160.pth")
LANE_WEIGHTS = "lane/unet_r18.pth"


class LaneChangeTable:
    """(solid_left, solid_right) along the route from the OpenDRIVE lane_change attribute (offline HD map)."""

    def __init__(self, ds: float, flags: list) -> None:
        self.ds, self.flags = ds, flags

    def at(self, s: float) -> tuple[bool, bool]:
        if not math.isfinite(s):
            return (True, True)
        return self.flags[min(max(int(s / self.ds), 0), len(self.flags) - 1)]

    @staticmethod
    def build(path: Path, carla_map, carla, ds: float = 2.0) -> "LaneChangeTable":
        ok = carla.LaneChange
        flags = []
        for i in range(int(path.length / ds) + 1):
            p = path.point_at(min(i * ds, path.length))
            wp = carla_map.get_waypoint(carla.Location(x=float(p.x), y=float(p.y), z=0.0))
            flags.append((wp.lane_change not in (ok.Left, ok.Both), wp.lane_change not in (ok.Right, ok.Both)))
        return LaneChangeTable(ds, flags)


def make_pp_detector(score_thr: float = 0.3, surround: bool = False):
    """PointPillarsDetector from the fine-tuned (else the KITTI) weights; None + warning when unavailable."""
    from pathlib import Path
    try:
        from adas.perception.pointpillars import PointPillarsDetector
        for w in PP_WEIGHTS:
            f = Path(MODEL_DIR).expanduser() / w
            if f.exists():
                log_.warning("pp-det: weights %s", f)
                return PointPillarsDetector(str(f), score_thr=score_thr, surround=surround)
    except Exception as exc:                       # torch missing etc.
        log_.warning("pp-det unavailable: %r", exc)
    log_.warning("pp-det requested but no weights found: running with the grid clustering")
    return None


def make_lane_points_fn():
    from pathlib import Path
    f = Path(MODEL_DIR).expanduser() / LANE_WEIGHTS
    try:
        from adas.perception.lane_learned import LaneSeg, have_smp, points_fn_from
        if have_smp() and f.exists():
            from adas.perception.lane_cam import marking_points
            return points_fn_from(LaneSeg(str(f)), fallback=marking_points)
    except Exception as exc:
        log_.warning("lane-net unavailable: %r", exc)
    log_.warning("lane-net requested but %s or segmentation_models_pytorch is missing: classical lane fit", f)
    return None


def detections_to_clusters(det: np.ndarray, x_max: float = 70.0, y_max: float = 3.0, x_min: float = 3.2) -> list:
    """PointPillars rows (x, y, z, l, w, h, yaw, score, cls) -> Cluster list for corridor_measurements."""
    out = []
    for d in det:
        x, y, z, l, w, h, yaw = (float(v) for v in d[:7])
        ex = 0.5 * (abs(l * math.cos(yaw)) + abs(w * math.sin(yaw)))
        ey = abs(l * math.sin(yaw)) + abs(w * math.cos(yaw))
        if not (x_min < x + ex and x - ex < x_max and abs(y) - 0.5 * ey < y_max):
            continue
        out.append(Cluster(x - ex, y, x + ex, ey, h, 100))
    return out


def occ_measurements(st, pts: np.ndarray, gz: float, radar: np.ndarray, pose: tuple[float, float, float],
                     path: Path, s_front: float, meas: list, ahead: float = 45.0, gap_same: float = 5.0) -> list:
    """Static obstacle measurement from the BEV occupancy grid for an occupied corridor cell no measurement explains."""
    from adas.perception.bev_fusion import BevGrid
    if st.grid is None:
        st.grid = BevGrid()
    st.grid.update(pts, gz, radar=radar[:, :2] if len(radar) else None)
    ss = np.arange(s_front, min(s_front + ahead, path.length), 2.0)
    if len(ss) < 2:
        return []
    c, s_ = math.cos(pose[2]), math.sin(pose[2])
    poly = []
    for q in ss:
        p = path.point_at(float(q))
        dx, dy = p.x - pose[0], p.y - pose[1]
        poly.append((c * dx + s_ * dy, -s_ * dx + c * dy))
    d, _lat = st.grid.free_distance(np.array(poly), 1.0)
    if not math.isfinite(d) or d < 1.0:
        return []
    s_obj = s_front + d
    if any(abs(m[0] - s_obj) < gap_same for m in meas):
        return []
    return [(s_obj, 0.0, 1.0, 1.0, ObjectKind.VEHICLE, 0.0)]


def lidar_to_ego(scan: np.ndarray, lidar_z: float) -> np.ndarray:
    """CARLA lidar frame (sensor at 0,0,lidar_z, no rotation) -> ego frame with z up from the
    actor origin plane; ground is then near z = lidar_z - body_origin_height (fitted by RANSAC)."""
    p = scan[:, :3].astype(float).copy()
    p[:, 2] += lidar_z
    return p


def ground_level(pts: np.ndarray) -> float:
    """Ground height of a scan: RANSAC plane through the nearby points, evaluated under the car."""
    from adas.perception.ground import fit_ground_ransac
    if len(pts):
        pts = pts[np.isfinite(pts[:, :3]).all(axis=1)]
    if len(pts) == 0:
        return 0.0
    near = pts[(np.abs(pts[:, 1]) < 6.0) & (pts[:, 0] > 2.0) & (pts[:, 0] < 25.0)
               & (pts[:, 2] < 0.5)]
    if len(near) < 50:
        return float(np.percentile(pts[:, 2], 5))
    (n, d), _ = fit_ground_ransac(near[:: max(1, len(near) // 1500)], iters=60, thresh=0.08)
    return float(-(d + n[0] * 8.0) / n[2]) if abs(n[2]) > 0.5 else float(np.percentile(near[:, 2], 10))


__all__ = ["TruthLeakError", "ForbiddenTruth", "LoopSession", "GuardedWorld", "TruthOracle",
           "SensorNoise", "Gnss", "WheelSpeed", "PoseEkf", "EkfConfig", "ObjectTracker",
           "SensorOnlyRig", "SensorOnlyState", "LightFilter", "lidar_objects", "radar_xyv",
           "corridor_measurements", "cam_to_world_from_pose", "head_corners"]


# ------------------------------------------------------------------------------ the loop

def light_heads(carla_map, lights: tuple[tuple[str, float], ...]) -> dict:
    """OpenDRIVE traffic-light id -> (s_stop, head centre xyz) from the HD map landmarks."""
    from adas.carla_bridge.lights import TRAFFIC_LIGHT_LANDMARK
    ids = {lid for lid, _ in lights}
    heads = {}
    for mk in carla_map.get_all_landmarks_of_type(TRAFFIC_LIGHT_LANDMARK):
        if str(mk.id) in ids and str(mk.id) not in heads:
            t = mk.transform.location
            heads[str(mk.id)] = np.array([t.x, t.y, HEAD_Z])
    return {lid: (s, heads[lid]) for lid, s in lights if lid in heads}


def read_lights(heads: dict, st: SensorOnlyState, image, pose: tuple[float, float, float],
                s_front: float, d_look: float, cam: SensorConfig, strip: bool = False):
    """SignalObs of the mapped lights ahead, colour read from the image at the EKF pose.

    strip=False: colour inside the HD-map head box (needs the map's head height, which is wrong
    by metres on several maps). strip=True: a haze-robust lit-lamp search in the image column of
    the mapped (x, y) over every plausible head height (2..7 m)."""
    from adas.perception.light_cam import classify_light, classify_light_strip, head_box
    from adas.planning.signals import LightColor, SignalObs
    from adas.viz.camera_math import intrinsics, world_to_optical
    out = []
    for lid, (s_stop, xyz) in heads.items():
        if not (s_front - 5.0 <= s_stop <= s_front + d_look):
            continue
        col = LightColor.UNKNOWN
        if image is not None:
            h, w = image.rgb.shape[:2]
            c2w = cam_to_world_from_pose(pose[0], pose[1], 0.0, pose[2], cam.cam_x, cam.cam_z)
            k = intrinsics(w, h, cam.fov)
            if strip:
                o = world_to_optical(xyz[None, :], c2w)[0]
                if o[2] >= STRIP_MIN_DEPTH:
                    f = float(k[0, 0])
                    u = f * o[0] / o[2] + float(k[0, 2])
                    vs = [float(k[1, 1]) * world_to_optical(np.array([[xyz[0], xyz[1], z]]), c2w)[0, 1] / o[2]
                          + float(k[1, 2]) for z in (HEAD_Z_MAX, HEAD_Z_MIN)]
                    col, _ = classify_light_strip(image.rgb, u, vs[0], vs[1],
                                                  STRIP_LAT_M * f / o[2] + STRIP_YAW_RAD * f,
                                                  0.3 * f / o[2])
            else:
                for dz in HEAD_DZ:      # the mapped head height is uncertain: search a few heights
                    box = head_box(head_corners(xyz + np.array([0.0, 0.0, dz]), 0.3, 0.6), c2w, k, w, h)
                    if box is None:
                        continue
                    c, conf = classify_light(image.rgb, box)
                    if c is not LightColor.UNKNOWN:
                        col = c
                        break
        flt = st.light_filters.setdefault(lid, LightFilter())
        out.append(SignalObs(lid, s_stop, flt.step(col)))
    return tuple(out)


def drive(sess, world, path: Path, setup, stack_cfg, cfg, run_log, rig: SensorOnlyRig, eye,
          oracle: TruthOracle, heads: dict, noise: SensorNoise = SensorNoise(),
          opts: SoOptions = SoOptions(), lloc=None, lodo=None, pp=None, lc_table=None,
          live=None) -> tuple[str, SensorOnlyState]:
    """Closed loop with sensors only. `sess`/`world` are wrapped by the guards below, so any
    truth access from this function raises TruthLeakError."""
    from adas.carla_bridge.bridge import control_from_command, effective_max_steer_deg
    from adas.carla_bridge.run_carla import (BRAKE_LAMP_A, PATH_END_MARGIN, _actor_snap)
    from adas.carla_bridge.world import DRIVER_SPEED_GAIN, bumper_stations, standstill_speed
    from adas.control.common import make_lateral_input
    from adas.core.types import DriverInput
    from adas.vehicle.plant import PlantState
    from adas.sim.pipeline import WorldObs, stack_init, stack_step
    from adas.sim.runner import LOC_RNG_STREAM, _log_tick
    from adas.carla_bridge.world import truth_gap
    log_.warning("sensor-only: %d mapped traffic lights on the route", len(heads))
    ls, gw = LoopSession(sess), GuardedWorld(world)
    p, dt = cfg.stack.p, cfg.dt
    rng = np.random.default_rng(cfg.seed)
    rng_loc = np.random.default_rng((cfg.seed, LOC_RNG_STREAM))
    rng_n = np.random.default_rng((cfg.seed, 77))
    gnss, wheel = Gnss(noise, dt, rng_n), WheelSpeed(noise, rng_n)
    gyro_bias = float(rng_n.normal(0.0, noise.gyro_bias_sigma))
    st = SensorOnlyState(tracker=ObjectTracker(dt))
    mem = None
    v0 = float(world.v0)
    zero = control_from_command(0.0, 0.0, ls.max_steer_deg, cfg.accel_map)
    cam = SensorConfig(dt=dt)
    from concurrent.futures import ThreadPoolExecutor
    from adas.perception.sync import PoseHistory
    pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="perc")
    hist = PoseHistory()

    def _timed(fn, *a):
        t0_ = time.perf_counter()
        return fn(*a), 1e3 * (time.perf_counter() - t0_)

    def _loc_job(im, p0, s0, k0):
        return lloc.localize(im.lidar, p0, s0), k0

    def _detect(im):
        pts_ = lidar_to_ego(im.lidar, cam.lidar_z)
        gz_ = ground_level(pts_) if pp is None else math.nan
        y_lim = 6.5 if opts.wide_objects else 3.0
        x_lo = -15.0 if (opts.wide_objects and opts.pp_surround) else 3.2
        cls_ = (lidar_objects(pts_, gz_, y_max=y_lim) if pp is None
                else detections_to_clusters(pp(im.lidar), y_max=y_lim, x_min=x_lo))
        return cls_, gz_

    try:
        last_imu = None
        t_cam = -1e9
        for k in range(max(1, int(math.floor(cfg.seconds / dt + 1e-9)))):
            t = k * dt
            t_iter = time.perf_counter()
            frame = ls.frame()
            imu = rig.imu(frame) if k > 0 else None
            fix_xy = rig.gnss_xy(frame) if k > 0 else None
            if imu is None or fix_xy is None:
                ls.apply_control(zero)
                ls.tick()
                continue
            if not (math.isfinite(imu[0]) and math.isfinite(imu[1])) or abs(imu[1]) > 20.0 or abs(imu[0]) > 3.0:
                imu = last_imu or (0.0, 0.0)
            last_imu = imu
            r_m = imu[0] + gyro_bias + float(rng_n.normal(0.0, noise.gyro_sigma))
            a_m = imu[1] + float(rng_n.normal(0.0, noise.accel_sigma))
            v_w = wheel.read(rig.wheel_speed_true())
            z, new_fix = gnss.fix(float(fix_xy[0]), float(fix_xy[1]))
            if st.ekf is None:                       # first fix: map-match to the route start
                if not (math.isfinite(z[0]) and math.isfinite(z[1])):
                    ls.apply_control(zero)
                    ls.tick()
                    continue
                z0 = z
                if opts.ekf_robust:                  # let the GNSS settle: median of the first fixes
                    if new_fix:
                        st.settle.append(np.array(z, float))
                    if len(st.settle) < GNSS_SETTLE_FIXES:
                        ls.apply_control(zero)
                        ls.tick()
                        continue
                    z0 = np.median(np.array(st.settle), axis=0)
                f0 = path.project(float(z0[0]), float(z0[1]), 0.0, 0.0)
                st.ekf = PoseEkf(float(z0[0]), float(z0[1]), float(f0.psi_ref), v_w,
                                 EkfConfig(gnss_bias=opts.gnss_bias, robust=opts.ekf_robust))
                st.s_hint = f0.s
            else:
                still = v_w < ZUPT_V and st.zupt
                if still:
                    st.ekf.zupt(r_m)
                st.ekf.predict(r_m, a_m, dt, standstill=still)
            ekf = st.ekf
            ekf.update_speed(v_w)
            if new_fix:
                ekf.update_gnss(z)
            delta = float(ls.steer_angle_rad())
            v = standstill_speed(float(ekf.x[3]))
            prior = None
            if eye is not None:                      # HD-map lane at the localized pose guides the camera
                fm = path.project(float(ekf.x[0]), float(ekf.x[1]), float(ekf.x[2]), st.s_hint)
                prior = LaneEstimate(fm.e_y, fm.e_psi, fm.kappa, 3.5, 0.5, t)
            fut_lane = fut_det = None
            if opts.parallel and eye is not None:    # overlap lane camera wait/inference with rig.take(frame)
                fut_lane = pool.submit(_timed, eye.look, frame, t, v, delta, prior)
            tl0 = time.perf_counter()
            need_img = lloc is not None or lodo is not None or opts.deskew or opts.deskew_rev or opts.parallel
            image = rig.take(frame) if need_img else None
            t_take = 1e3 * (time.perf_counter() - tl0)         # waiting for the simulator's sensor callbacks, not compute
            if image is not None and (opts.deskew or opts.deskew_rev):
                from adas.perception.sync import deskew
                image = replace(image, lidar=deskew(image.lidar, v_w, r_m - float(ekf.x[4]), dt,
                                                    -1.0 if opts.deskew_rev else 1.0))
            if opts.parallel and image is not None:
                fut_det = pool.submit(_timed, _detect, image)
            lid_ok, lid_rmse = 0.0, math.nan
            hist.push(k, float(ekf.x[0]), float(ekf.x[1]), float(ekf.x[2]))
            res, k_res = None, k
            if lloc is not None and image is not None:
                if opts.async_loc:
                    if st.loc_fut is not None and st.loc_fut.done():       # result of an earlier tick: delayed measurement
                        res, k_res = st.loc_fut.result()[0]
                        st.loc_fut = None
                    if st.loc_fut is None and k % LIDAR_LOC_EVERY == 0:
                        pose0 = (float(ekf.x[0]), float(ekf.x[1]), float(ekf.x[2]))
                        sig0 = math.sqrt(max(ekf.P[0, 0], ekf.P[1, 1]))
                        st.loc_fut = pool.submit(_timed, _loc_job, image, pose0, sig0, k)
                elif k % LIDAR_LOC_EVERY == 0:
                    res = lloc.localize(image.lidar, (float(ekf.x[0]), float(ekf.x[1]), float(ekf.x[2])),
                                        sigma_hint=math.sqrt(max(ekf.P[0, 0], ekf.P[1, 1])))
            if res is not None:
                lid_rmse = res.rmse
                if res.ok:
                    if k_res != k:                    # measured k - k_res ticks ago: innovation against the pose then
                        old = hist.at(k_res)
                        if old is None:
                            res = None
                        else:
                            res = replace(res, x=float(ekf.x[0]) + res.x - old[0], y=float(ekf.x[1]) + res.y - old[1],
                                          psi=wrap(float(ekf.x[2]) + wrap(res.psi - old[2])))
                if res is not None and res.ok:
                    if st.lidar_first:                # first lock: take the map pose, then fuse
                        ekf.x[:2], ekf.x[2] = (res.x, res.y), res.psi
                        ekf.P[:2, :2] = np.eye(2) * 0.5
                        ekf.P[2, 2] = 0.02 ** 2
                        st.lidar_first = False
                        lid_ok = 1.0
                    else:
                        lid_ok = float(ekf.update_pose(res.x, res.y, res.psi))
            if lodo is not None and image is not None:
                dx, _dy, dpsi = lodo.step(image.lidar)
                if v_w > LANE_UPD_V:
                    ekf.update_odom(dx / dt, dpsi / dt, r_m)
            tl1 = time.perf_counter()
            v = standstill_speed(float(ekf.x[3]))
            tm0 = time.perf_counter()
            if fut_lane is not None:
                lane = fut_lane.result()[0]
            else:
                lane = eye.look(frame, t, v, delta, prior) if eye is not None else None
            tm1 = time.perf_counter()
            if lane is not None and lane.valid and lane.confidence >= 0.4:
                if v_w >= LANE_UPD_V and not (opts.own_track_lane and eye.prior_guided):
                    ekf.update_lane(lane.e_y, lane.e_psi, path, st.s_hint)
                t_cam = t
            lane_cam = lane
            lidar_locked = (
                lloc is not None and not st.lidar_first and float(ekf.P[0, 0] + ekf.P[1, 1]) < 0.25
            )
            if lane is None and prior is not None and (
                lidar_locked
                or t - t_cam <= (MAP_LANE_S_LONG if opts.long_map_lane else MAP_LANE_S)
                or v < 1.0
            ):
                # camera blind (e.g. unpainted road/junction): HD-map lane at the LiDAR/EKF-localized pose
                lane = replace(prior, confidence=MAP_LANE_CONF)
            plant = PlantState(x=float(ekf.x[0]), y=float(ekf.x[1]), psi=float(ekf.x[2]), v=v,
                               v_y=0.0, r=r_m, delta=delta, a=a_m)
            inp = make_lateral_input(plant, path, p, st.s_hint)
            if mem is None:
                mem = stack_init(setup, stack_cfg, rng_loc, inp.rear.s)
            if inp.rear.s >= path.length - PATH_END_MARGIN:
                return "path_end", st
            st.s_hint = inp.rear.s
            s_front, s_back = bumper_stations(inp.rear.s, p)
            image = image if image is not None else rig.take(frame)
            actors: tuple = ()
            dbg = ([], math.nan)
            if image is not None:
                radar = radar_xyv(rig.radar(frame) if rig.radar(frame) is not None else np.zeros((0, 4)),
                                  mount_x=2.3)
                cls, gz = fut_det.result()[0] if fut_det is not None else _detect(image)
                dbg = (cls, gz)
                corridor_l_max = OBJ_LAT_GATE_WIDE if opts.wide_objects else 2.4
                meas = corridor_measurements(cls, radar,
                                             (plant.x, plant.y, plant.psi), path, st.s_hint, v,
                                             l_max=corridor_l_max, ego_l=inp.rear.e_y)
                if opts.radar_far:
                    raw = rig.radar(frame)
                    meas += radar_far_measurements(raw if raw is not None else np.zeros((0, 4)),
                                                   [(c.x, c.y) for c in cls],
                                                   (plant.x, plant.y, plant.psi), path, st.s_hint, v,
                                                   l_max=corridor_l_max, ego_l=inp.rear.e_y)
                if opts.occ_grid:
                    pts = lidar_to_ego(image.lidar, cam.lidar_z)
                    meas += occ_measurements(st, pts, gz if math.isfinite(gz) else ground_level(pts), radar,
                                             (plant.x, plant.y, plant.psi), path, s_front, meas)
                actors = tuple(a for a in st.tracker.update(meas, inp.rear.e_y)
                               if abs(a.l - inp.rear.e_y) < (OBJ_LAT_GATE_WIDE if opts.wide_objects else OBJ_LAT_GATE))
            tm2 = time.perf_counter()
            signals = (read_lights(heads, st, image, (plant.x, plant.y, plant.psi), s_front,
                                   cfg.stack.signal.d_look, cam, opts.light_strip) if heads else ())
            sl, sr = (lc_table.at(st.s_hint) if lc_table is not None else (True, True))
            obs = WorldObs(
                t=t, k=k, truth=inp, v=v, r=r_m, delta=delta, pose=(plant.x, plant.y, plant.psi),
                actors=actors, signs=gw.signs, poles=(), s_front=s_front, s_back=s_back,
                ego_l=inp.rear.e_y, collided=False, driver=DriverInput(engage_request=True),
                delta_driver=0.0, a_driver=DRIVER_SPEED_GAIN * (v0 - v), v_y_rear=0.0,
                solid_left=sl, solid_right=sr, camera=True, lane_cam=lane, signals=signals)
            tm3 = time.perf_counter()
            out, mem = stack_step(obs, mem, setup, stack_cfg, rng, rng_loc)
            tm4 = time.perf_counter()
            if out.cmd is None:
                return "shutdown", st
            rss_hit = 0.0
            if opts.rss:
                from adas.safety.rss import RssObject, proper_response
                rr = proper_response(out.cmd, s_front, inp.rear.e_y, 1.9, v,
                                     [RssObject(a.s_rear, a.l, a.v, a.length, a.width, a.v_l) for a in actors])
                rss_hit = float(rr.lon_unsafe) + 2.0 * float(rr.lat_unsafe_right or rr.lat_unsafe_left)
                out = replace(out, cmd=rr.cmd)
            ls.apply_control(control_from_command(out.cmd.delta, out.cmd.accel,
                                                  effective_max_steer_deg(ls.max_steer_deg, v),
                                                  cfg.accel_map, out.cmd.hand_brake))
            ls.set_lights(out.cmd.indicator, out.cmd.hazard, out.cmd.accel < BRAKE_LAMP_A)
            # ---- metrics only: truth through the oracle, never fed back
            ego_t, inp_t = oracle.lateral(st.s_hint)
            gt_actors = oracle.actors(inp_t.rear.s)
            gap = truth_gap(gt_actors, *bumper_stations(inp_t.rear.s, p), inp_t.rear.e_y, p)
            _log_tick(run_log, obs, out, plant, _actor_snap(gt_actors), 1, gap, oracle.collided)
            if live is not None:
                live.step(oracle.session, run_log.rows)
            sf_t, sb_t = bumper_stations(inp_t.rear.s, p)
            scen = _ScenarioTick(t, sf_t, sb_t, inp_t.rear.e_y, ego_t.truth.v)     # scenario actuation only
            world.log_vru(scen)
            world.brake_lead(t, sf_t, inp_t.rear.e_y)
            world.step_vru(scen)                      # before the tick: acts on the next frame
            e = st.extra
            e["gt_s"].append(inp_t.rear.s)
            e["gt_e_y"].append(inp_t.rear.e_y)
            e["gt_psi_err"].append(wrap(ekf.x[2] - ego_t.truth.psi))
            e["t_loc_ms"].append(1e3 * (tl1 - tl0))
            e["t_take_ms"].append(t_take)
            e["lidar_ok"].append(lid_ok)
            e["rss"].append(rss_hit)
            e["lidar_rmse"].append(lid_rmse)
            e["ekf_reseed"].append(float(ekf.n_update["reseed"]))
            e["t_lane_ms"].append(1e3 * (tm1 - tm0))
            e["t_obj_ms"].append(1e3 * (tm2 - tm1))
            e["t_light_ms"].append(1e3 * (tm3 - tm2))
            e["t_stack_ms"].append(1e3 * (tm4 - tm3))
            e["t_loop_ms"].append(1e3 * (tm4 - t_iter))
            e["gt_e_psi"].append(inp_t.rear.e_psi)
            e["est_e_psi"].append(inp.rear.e_psi)
            e["est_s"].append(inp.rear.s)
            e["est_e_y"].append(inp.rear.e_y)
            e["est_x_err"].append(math.hypot(plant.x - ego_t.truth.x, plant.y - ego_t.truth.y))
            e["gnss_err"].append(math.hypot(z[0] - ego_t.truth.x, z[1] - ego_t.truth.y))
            e["imu_a"].append(a_m)
            e["imu_r"].append(r_m)
            e["wheel_v"].append(v_w)
            e["v_gt"].append(ego_t.truth.v)
            near = min(actors, key=lambda a: a.s_rear - s_front, default=None)
            e["obj_gap"].append(near.s_rear - s_front if near else math.nan)
            e["obj_l"].append(near.l if near else math.nan)
            e["obj_w"].append(near.width if near else math.nan)
            e["obj_v"].append(near.v if near else math.nan)
            e["lane_ok"].append(float(lane_cam is not None))
            e["cam_ey"].append(lane_cam.e_y if lane_cam is not None else math.nan)
            e["cam_epsi"].append(lane_cam.e_psi if lane_cam is not None else math.nan)
            e["ekf_bias"].append(float(ekf.x[4]))
            e["clusters"].append(';'.join(f"{c.x:.1f},{c.y:.1f},{c.width:.1f},{c.height:.1f},{c.n}" for c in sorted(dbg[0], key=lambda c: c.x)[:10]))
            e["ground_z"].append(dbg[1])
            e["tracks"].append(';'.join(f"{t.tid},{t.s - s_front:.1f},{t.l:.1f},{t.hits},{t.miss},{t.v:.1f},{t.width:.1f}"
                                        for t in st.tracker.tracks))
            e["n_obj"].append(len(actors))
            e["n_gt_obj"].append(sum(1 for a in gt_actors if 0.0 < a.s_rear - s_front < 60.0
                                     and abs(a.l) < 2.4))
            gts = [o for o in oracle_lights(oracle, heads, s_front, cfg.stack.signal.d_look)]
            e["gt_light"].append(gts[0] if gts else "")
            e["est_light"].append(signals[0].color.value if signals else "")
            ls.tick()
            if oracle.collided:
                run_log.collided = True
                run_log.rows["collided"][-1] = True
                return "collision", st
        return "time", st
    finally:
        pool.shutdown(wait=True)


def oracle_lights(oracle: TruthOracle, heads: dict, s_front: float, d_look: float) -> list[str]:
    from adas.carla_bridge.lights import light_states
    lights = tuple((lid, s) for lid, (s, _) in heads.items())
    return [o.color.value for o in sorted(
        light_states(oracle.session.world, lights, s_front, d_look), key=lambda o: o.s_stop)]
