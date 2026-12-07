"""2D AI object detection with lazy ONNX/Ultralytics backend and 3D ground/LiDAR projection.

CARLA frame (x forward, y right, z up, SI units). Strictly separate from simulator truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import logging
import math
from pathlib import Path
import time
from typing import Callable, Sequence

import numpy as np

from adas.perception.light_cam import classify_light
from adas.viz.camera_math import world_to_optical

logger = logging.getLogger(__name__)


class ObjClass(str, Enum):
    CAR = "car"
    TRUCK = "truck"
    CYCLIST = "cyclist"
    PEDESTRIAN = "pedestrian"
    TRAFFIC_LIGHT = "traffic_light"
    UNKNOWN = "unknown"


# PROPOSED: nominal (width, length) in meters per object class
_CLASS_DIMS: dict[ObjClass, tuple[float, float]] = {
    ObjClass.CAR: (1.9, 4.5),
    ObjClass.TRUCK: (2.5, 8.0),
    ObjClass.CYCLIST: (0.8, 1.8),
    ObjClass.PEDESTRIAN: (0.6, 0.6),
    ObjClass.TRAFFIC_LIGHT: (0.5, 0.5),
    ObjClass.UNKNOWN: (1.5, 3.0),
}

_COCO_MAP: dict[int, ObjClass] = {
    0: ObjClass.PEDESTRIAN,
    1: ObjClass.CYCLIST,
    2: ObjClass.CAR,
    3: ObjClass.CYCLIST,
    5: ObjClass.TRUCK,
    7: ObjClass.TRUCK,
    9: ObjClass.TRAFFIC_LIGHT,
}


@dataclass(frozen=True, slots=True)
class Detection2D:
    cls: ObjClass
    box_px: tuple[float, float, float, float]
    conf: float
    light_color: str = ""


@dataclass(frozen=True, slots=True)
class PerceivedObj3D:
    cls: ObjClass
    x: float
    y: float
    z: float
    width: float
    length: float
    conf: float
    light_color: str = ""
    source: str = "ai_cam"


@dataclass(frozen=True, slots=True)
class AIDetectorConfig:
    backend: str = "auto"
    model_path: str = ""
    conf_min: float = 0.35      # PROPOSED: minimum detection confidence
    ground_z: float = 0.0
    max_range_m: float = 80.0   # PROPOSED: maximum projection range in meters


class AIDetector:
    """Lazy-loading 2D detector with clean fallback to stub when optional packages are absent."""

    __slots__ = ("cfg", "active_backend", "_model", "_predict_fn")

    def __init__(
        self,
        cfg: AIDetectorConfig | None = None,
        predict_fn: Callable[[np.ndarray], Sequence[Detection2D]] | None = None,
    ) -> None:
        self.cfg = cfg or AIDetectorConfig()
        self._model = None
        self._predict_fn = predict_fn
        self.active_backend = "callable" if predict_fn is not None else self._init_backend()

    def _init_backend(self) -> str:
        req = self.cfg.backend
        has_file = bool(self.cfg.model_path) and Path(self.cfg.model_path).is_file()
        if not has_file or req == "stub":
            return "stub"
        if req in ("auto", "ultralytics"):
            try:
                from ultralytics import YOLO  # type: ignore[import-not-found]
                self._model = YOLO(self.cfg.model_path)
                return "ultralytics"
            except Exception as exc:
                logger.warning("AIDetector ultralytics backend unavailable: %s", exc)
                if req == "ultralytics":
                    return "stub"
        if req in ("auto", "onnx"):
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]
                self._model = ort.InferenceSession(self.cfg.model_path)
                return "onnx"
            except Exception as exc:
                logger.warning("AIDetector onnx backend unavailable: %s", exc)
                return "stub"
        return "stub"

    def detect(self, rgb: np.ndarray) -> tuple[Detection2D, ...]:
        if self._predict_fn is not None:
            return tuple(self._predict_fn(rgb))
        if self.active_backend == "ultralytics":
            return self._run_ultralytics(rgb)
        if self.active_backend == "onnx":
            return self._run_onnx(rgb)
        return ()

    def _make_detection(
        self, cls: ObjClass, box: tuple[float, float, float, float], conf: float, rgb: np.ndarray
    ) -> Detection2D:
        light = _light_color(rgb, box) if cls == ObjClass.TRAFFIC_LIGHT else ""
        return Detection2D(cls, box, conf, light)

    def _run_ultralytics(self, rgb: np.ndarray) -> tuple[Detection2D, ...]:
        res = self._model.predict(rgb, conf=self.cfg.conf_min, verbose=False)[0]
        if res.boxes is None:
            return ()
        out = []
        for b in res.boxes:
            u0, v0, u1, v1 = (float(v) for v in b.xyxy[0].tolist())
            cls = _COCO_MAP.get(int(b.cls[0]))
            if cls is None:
                continue
            out.append(self._make_detection(cls, (u0, v0, u1, v1), float(b.conf[0]), rgb))
        return tuple(out)

    def _run_onnx(self, rgb: np.ndarray) -> tuple[Detection2D, ...]:
        # shortcut: assumes YOLO-style (N, 6) [x0,y0,x1,y1,conf,cls] output; upgrade per model
        meta = self._model.get_inputs()[0]
        img = rgb[:, :, :3]
        sx = sy = 1.0
        shp = list(getattr(meta, "shape", ()) or ())
        if len(shp) == 4 and all(isinstance(d, int) and d > 0 for d in shp[2:]):
            mh, mw = shp[2], shp[3]
            if (mh, mw) != img.shape[:2]:    # shortcut: nearest-neighbour resize, no letterbox
                img = img[np.arange(mh) * img.shape[0] // mh][:, np.arange(mw) * img.shape[1] // mw]
                sy, sx = rgb.shape[0] / mh, rgb.shape[1] / mw
        inp = np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))[None]
        raw = np.asarray(self._model.run(None, {meta.name: inp})[0])
        if raw.ndim == 3 and raw.shape[0] == 1:
            raw = raw[0]
        if raw.ndim != 2 or raw.shape[1] != 6:
            raise ValueError(f"ONNX output shape {raw.shape} is not (N, 6) [x0,y0,x1,y1,conf,cls]")
        out = []
        for u0, v0, u1, v1, conf, cid in raw:
            cls = _COCO_MAP.get(int(cid))
            if cls is not None and float(conf) >= self.cfg.conf_min:
                box = (float(u0) * sx, float(v0) * sy, float(u1) * sx, float(v1) * sy)
                out.append(self._make_detection(cls, box, float(conf), rgb))
        return tuple(out)


def _light_color(rgb: np.ndarray, box: tuple[float, float, float, float]) -> str:
    color, _ = classify_light(rgb, box)
    cval = color.value if hasattr(color, "value") else str(color)
    return cval if cval.upper() != "UNKNOWN" else ""


def _lidar_pixels(
    K: np.ndarray, cam_to_world: np.ndarray, lidar_pts: np.ndarray | None
) -> np.ndarray | None:
    """(n,3) [u, v, depth] of LiDAR points in front of the camera; once per frame, not per box."""
    if lidar_pts is None:
        return None
    pts = np.asarray(lidar_pts, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
        return None
    opt = world_to_optical(pts[:, :3], cam_to_world)
    opt = opt[opt[:, 2] > 0.1]
    if opt.shape[0] == 0:
        return None
    uv = opt @ np.asarray(K, dtype=float).T
    return np.column_stack([uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2], opt[:, 2]])


def _lidar_depth(box_px: tuple[float, float, float, float], uvz: np.ndarray | None) -> float | None:
    if uvz is None:
        return None
    u0, v0, u1, v1 = box_px
    u, v = uvz[:, 0], uvz[:, 1]
    mask = (u >= u0) & (u <= u1) & (v >= v0) & (v <= v1)
    return float(np.median(uvz[mask, 2])) if np.any(mask) else None


def project_box_to_ground(
    box_px: tuple[float, float, float, float],
    K: np.ndarray,
    cam_to_world: np.ndarray,
    ground_z: float = 0.0,
    lidar_pts: np.ndarray | None = None,
    max_range_m: float = 80.0,
) -> tuple[float, float, float] | None:
    """Project 2D box bottom-center to ground_z, or refine depth with LiDAR points inside box."""
    return _project(box_px, K, cam_to_world, ground_z, _lidar_pixels(K, cam_to_world, lidar_pts),
                    max_range_m)


def _project(
    box_px: tuple[float, float, float, float],
    K: np.ndarray,
    cam_to_world: np.ndarray,
    ground_z: float,
    lidar_uvz: np.ndarray | None,
    max_range_m: float,
) -> tuple[float, float, float] | None:
    u0, v0, u1, v1 = box_px
    if u1 <= u0 or v1 <= v0:
        return None
    origin = np.asarray(cam_to_world, dtype=float)[:3, 3]
    rot = np.asarray(cam_to_world, dtype=float)[:3, :3]
    z_med = _lidar_depth(box_px, lidar_uvz)
    if z_med is not None:
        rc_opt = np.linalg.solve(K, np.array([0.5 * (u0 + u1), 0.5 * (v0 + v1), 1.0])) * z_med
        p_w = rot @ np.array([rc_opt[2], rc_opt[0], -rc_opt[1]]) + origin
        if math.hypot(p_w[0] - origin[0], p_w[1] - origin[1]) <= max_range_m:
            return float(p_w[0]), float(p_w[1]), float(p_w[2])
        return None
    ray_opt = np.linalg.solve(K, np.array([0.5 * (u0 + u1), v1, 1.0]))
    dir_w = rot @ np.array([ray_opt[2], ray_opt[0], -ray_opt[1]])
    if abs(dir_w[2]) < 1e-9:
        return None
    t = (ground_z - origin[2]) / dir_w[2]
    if t <= 0.0:
        return None
    p_w = origin + t * dir_w
    if math.hypot(p_w[0] - origin[0], p_w[1] - origin[1]) > max_range_m:
        return None
    return float(p_w[0]), float(p_w[1]), float(p_w[2])


def detect_frame(
    rgb: np.ndarray,
    K: np.ndarray,
    cam_to_world: np.ndarray,
    cfg: AIDetectorConfig,
    lidar_pts: np.ndarray | None = None,
    detector: AIDetector | None = None,
) -> tuple[tuple[PerceivedObj3D, ...], float]:
    """Run 2D detection and project valid detections into 3D CARLA world coordinates."""
    t0 = time.perf_counter()
    det = detector if detector is not None else _default_detector(cfg)
    lidar_uvz = _lidar_pixels(K, cam_to_world, lidar_pts)
    objs: list[PerceivedObj3D] = []
    for d in det.detect(rgb):
        if d.conf < cfg.conf_min:
            continue
        pt = _project(d.box_px, K, cam_to_world, cfg.ground_z, lidar_uvz, cfg.max_range_m)
        if pt is None:
            continue
        w, l = _CLASS_DIMS[d.cls]
        color = d.light_color
        if d.cls == ObjClass.TRAFFIC_LIGHT and not color and det.active_backend == "callable":
            color = _light_color(rgb, d.box_px)    # model backends already classified it
        objs.append(PerceivedObj3D(d.cls, pt[0], pt[1], pt[2], w, l, d.conf, color, "ai_cam"))
    return tuple(objs), (time.perf_counter() - t0) * 1000.0


@lru_cache(maxsize=4)
def _default_detector(cfg: AIDetectorConfig) -> AIDetector:
    """One detector per config: loading YOLO/ONNX every frame cost seconds per tick."""
    return AIDetector(cfg)
