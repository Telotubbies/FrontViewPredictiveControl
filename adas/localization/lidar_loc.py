"""LiDAR localisation against an offline point-cloud map [SIM-CARLA, not validated].

Open-source parts (lazy imports, tests skip when absent):
  * small_gicp (MIT, https://github.com/koide3/small_gicp): GICP scan-to-map registration.
  * kiss_icp   (MIT, https://github.com/PRBonn/kiss-icp):   map-free LiDAR odometry.

The map is built OFFLINE from a SIM sweep with the true pose (`build_lidar_map.py`); at run time
only the scan, the EKF prediction and the map are used. Frames: CARLA world frame (x fwd, y right,
z up, the stack's frame); the pose is the actor origin, the LiDAR sits LIDAR_X/LIDAR_Z above it.
"""
from __future__ import annotations

import importlib.util
import math
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAP_DIR = Path("~/fvpc_data/lidar_maps").expanduser()
TILE_M = 40.0
WINDOW_R = 85.0            # [m] radius of the local target cloud
REFRESH_M = 25.0           # [m] rebuild the local target when the pose is this far from its centre
LIDAR_H = 2.0              # [m] sensor height over the actor origin (SensorConfig.lidar_z)


def have_small_gicp() -> bool:
    return importlib.util.find_spec("small_gicp") is not None


def have_kiss_icp() -> bool:
    return importlib.util.find_spec("kiss_icp") is not None


def voxel_downsample(pts: np.ndarray, voxel: float) -> np.ndarray:
    """One point (the first) per voxel; numpy only."""
    if len(pts) == 0:
        return pts
    key = np.floor(pts[:, :3] / voxel).astype(np.int64)
    key -= key.min(axis=0)
    dims = key.max(axis=0) + 1
    flat = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    _, idx = np.unique(flat, return_index=True)
    return pts[idx]


def yaw_matrix(x: float, y: float, z: float, psi: float) -> np.ndarray:
    c, s = math.cos(psi), math.sin(psi)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = [x, y, z]
    return T


@dataclass(frozen=True, slots=True)
class LocResult:
    ok: bool
    x: float
    y: float
    psi: float
    inlier_frac: float
    rmse: float
    n_src: int


class LidarMap:
    """Tiled static point cloud (world frame). save/load as one npz."""

    def __init__(self, pts: np.ndarray) -> None:
        self.pts = np.ascontiguousarray(pts[:, :3], dtype=np.float32)
        tiles = np.floor(self.pts[:, :2] / TILE_M).astype(np.int64)
        self._tiles: dict[tuple[int, int], np.ndarray] = {}
        order = np.lexsort((tiles[:, 1], tiles[:, 0]))
        t = tiles[order]
        if len(t):
            cut = np.flatnonzero(np.any(np.diff(t, axis=0) != 0, axis=1)) + 1
            for seg in np.split(order, cut):
                k = tuple(tiles[seg[0]])
                self._tiles[(int(k[0]), int(k[1]))] = seg

    @staticmethod
    def load(path: str | Path) -> "LidarMap":
        return LidarMap(np.load(Path(path).expanduser())["pts"])

    def save(self, path: str | Path) -> None:
        Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(path).expanduser(), pts=self.pts)

    def crop(self, x: float, y: float, r: float) -> np.ndarray:
        r_t = int(math.ceil(r / TILE_M))
        cx, cy = int(math.floor(x / TILE_M)), int(math.floor(y / TILE_M))
        idx = [self._tiles[k] for i in range(cx - r_t, cx + r_t + 1) for j in range(cy - r_t, cy + r_t + 1)
               if (k := (i, j)) in self._tiles]
        if not idx:
            return np.zeros((0, 3), np.float32)
        p = self.pts[np.concatenate(idx)]
        return p[np.hypot(p[:, 0] - x, p[:, 1] - y) < r]

    def ground_z(self, x: float, y: float, r: float = 6.0) -> float | None:
        p = self.crop(x, y, r)
        return float(np.percentile(p[:, 2], 5)) if len(p) > 20 else None


class ScanToMap:
    """GICP of one scan against the local map window around the EKF prediction.

    The local target (downsampled, covariances, KD-tree) is rebuilt in a worker thread when the pose
    leaves the window centre, so the per-scan cost is the registration only."""

    def __init__(self, lmap: LidarMap, target_res: float = 0.4, source_res: float = 0.6,
                 max_corr_lock: float = 1.0, max_corr_search: float = 3.0, threads: int = 2,
                 range_max: float = 55.0, min_inlier: float = 0.35, async_refresh: bool = True) -> None:
        import small_gicp
        self._g = small_gicp
        self.map, self.target_res, self.source_res = lmap, target_res, source_res
        self.max_corr_lock, self.max_corr_search, self.threads = max_corr_lock, max_corr_search, threads
        self.range_max, self.min_inlier, self.async_refresh = range_max, min_inlier, async_refresh
        self._win = None                   # (cx, cy, PointCloud, KdTree)
        self._pending = None
        self._lock = threading.Lock()
        self._z = None
        self.locked = False

    def _build(self, cx: float, cy: float):
        p = self.map.crop(cx, cy, WINDOW_R).astype(np.float64)
        pc, tree = self._g.preprocess_points(p, self.target_res, 10, self.threads)
        return (cx, cy, pc, tree)

    def _refresh(self, cx: float, cy: float) -> None:
        w = self._build(cx, cy)
        with self._lock:
            self._win = w
            self._pending = None

    def _window(self, x: float, y: float):
        w = self._win
        if w is None:
            self._refresh(x, y)
            return self._win
        if math.hypot(x - w[0], y - w[1]) > REFRESH_M and self._pending is None:
            if self.async_refresh:
                self._pending = threading.Thread(target=self._refresh, args=(x, y), daemon=True)
                self._pending.start()
            else:
                self._refresh(x, y)
        return self._win

    def localize(self, scan: np.ndarray, pose: tuple[float, float, float],
                 sigma_hint: float = 1.0) -> LocResult:
        """scan: (n, >=3) points in the LiDAR sensor frame. pose: predicted (x, y, psi) of the actor."""
        x, y, psi = pose
        win = self._window(x, y)
        if win is None or win[2].size() < 200:
            return LocResult(False, x, y, psi, 0.0, math.nan, 0)
        r = np.hypot(scan[:, 0], scan[:, 1])
        src = scan[(r > 2.5) & (r < self.range_max), :3].astype(np.float64)
        if len(src) < 300:
            return LocResult(False, x, y, psi, 0.0, math.nan, len(src))
        spc, _ = self._g.preprocess_points(src, self.source_res, 10, self.threads)
        if self._z is None:
            gz = self.map.ground_z(x, y)
            self._z = (gz if gz is not None else 0.0) + LIDAR_H
        T0 = yaw_matrix(x, y, self._z, psi)
        corr = self.max_corr_lock if (self.locked and sigma_hint < 1.5) else self.max_corr_search
        res = self._g.align(win[2], spc, win[3], T0, "GICP", corr, self.threads, 20)
        T = np.asarray(res.T_target_source)
        n = max(1, spc.size())
        frac = float(res.num_inliers) / n
        psi_o = math.atan2(T[1, 0], T[0, 0])
        ok = bool(res.converged) and frac >= self.min_inlier and math.hypot(T[0, 3] - x, T[1, 3] - y) < 8.0
        if ok:
            self._z = float(T[2, 3])
        self.locked = ok
        return LocResult(ok, float(T[0, 3]), float(T[1, 3]), psi_o, frac,
                         math.sqrt(max(0.0, float(res.error)) / n), n)


class LidarOdometry:
    """KISS-ICP odometry: per-scan relative motion (dx, dy, dpsi) in the previous sensor frame."""

    def __init__(self, max_range: float = 60.0, min_range: float = 2.5) -> None:
        from kiss_icp.config import KISSConfig
        from kiss_icp.pipeline import KissICP
        cfg = KISSConfig()
        cfg.data.max_range, cfg.data.min_range = max_range, min_range
        cfg.data.deskew = False
        self._k = KissICP(cfg)
        self._prev = np.eye(4)

    def step(self, scan: np.ndarray) -> tuple[float, float, float]:
        self._k.register_frame(scan[:, :3].astype(np.float64), np.zeros(len(scan)))
        cur = np.asarray(self._k.last_pose)
        d = np.linalg.inv(self._prev) @ cur
        self._prev = cur
        return float(d[0, 3]), float(d[1, 3]), math.atan2(d[1, 0], d[0, 0])
