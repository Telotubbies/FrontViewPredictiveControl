"""Camera + LiDAR rig on the ego, frames matched to the CARLA frame id [SIM-CARLA, not validated].

The listen callbacks run on a CARLA thread: they copy raw_data and the transform of the same
measurement, and only put them into a FrameBuffer. take(frame) never returns another tick's data.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import numpy as np

log_ = logging.getLogger("adas.carla_bridge.sensors")
MAX_BUFFERED = 8      # frames kept per sensor; older ones go first


@dataclass(frozen=True, slots=True)
class SensorConfig:
    width: int = 1280
    height: int = 720
    fov: float = 90.0
    cam_x: float = 1.5
    cam_z: float = 1.6
    channels: int = 32
    range_m: float = 80.0
    points_per_second: int = 600000
    lidar_z: float = 2.0
    dt: float = 0.05


@dataclass(frozen=True, slots=True)
class SensorFrame:
    rgb: np.ndarray            # (h, w, 3) uint8
    lidar: np.ndarray          # (n, 4) float32, CARLA sensor frame
    cam_to_world: np.ndarray   # (4, 4), captured with the image
    lidar_to_world: np.ndarray
    ground_z: float            # ego actor z when the frame was taken


class FrameBuffer:
    def __init__(self) -> None:
        self._cv, self._data = threading.Condition(), {}

    def put(self, frame: int, data) -> None:
        with self._cv:
            self._data[frame] = data
            while len(self._data) > MAX_BUFFERED:
                del self._data[min(self._data)]
            self._cv.notify_all()

    def take(self, frame: int, timeout_s: float = 2.0):
        """Data of exactly `frame`, None on timeout. Older frames are dropped; `frame` itself stays,
        so the lane camera and the live link can share one rig."""
        end = time.monotonic() + timeout_s
        with self._cv:
            while frame not in self._data:
                left = end - time.monotonic()
                if left <= 0.0:
                    return None
                self._cv.wait(left)
            for old in [f for f in self._data if f < frame]:
                del self._data[old]
            return self._data[frame]


def _matrix(tf) -> np.ndarray:
    return np.array(tf.get_matrix(), dtype=float)


class SensorRig:
    def __init__(self, sess, cfg: SensorConfig = SensorConfig(), seg: bool = False) -> None:
        self._sess, self._cfg = sess, cfg
        self._cam_buf, self._lidar_buf = FrameBuffer(), FrameBuffer()
        self._seg_buf = FrameBuffer() if seg else None
        self._actors: list = []
        try:
            self._spawn("sensor.camera.rgb", cfg.cam_x, cfg.cam_z, self._on_camera,
                        image_size_x=cfg.width, image_size_y=cfg.height, fov=cfg.fov,
                        sensor_tick=0.0)
            self._spawn("sensor.lidar.ray_cast", 0.0, cfg.lidar_z, self._on_lidar,
                        channels=cfg.channels, range=cfg.range_m,
                        points_per_second=cfg.points_per_second,
                        rotation_frequency=1.0 / cfg.dt)
            if seg:                          # same pose, size and FOV as the RGB camera
                self._spawn("sensor.camera.semantic_segmentation", cfg.cam_x, cfg.cam_z,
                            self._on_seg, image_size_x=cfg.width, image_size_y=cfg.height,
                            fov=cfg.fov, sensor_tick=0.0)
        except Exception:
            self.close()                     # a half-built rig must not leak its first sensor
            raise

    def _spawn(self, bp_id: str, x: float, z: float, callback, **attrs) -> None:
        carla, world = self._sess._carla, self._sess.world
        bp = world.get_blueprint_library().find(bp_id)
        for key, value in attrs.items():
            bp.set_attribute(key, str(value))
        tf = carla.Transform(carla.Location(x=x, z=z))
        actor = world.spawn_actor(bp, tf, attach_to=self._sess.vehicle)
        self._actors.append(actor)
        actor.listen(callback)

    def _on_camera(self, image) -> None:
        bgra = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)
        self._cam_buf.put(image.frame, (bgra[:, :, 2::-1].copy(), _matrix(image.transform)))

    def _on_seg(self, image) -> None:
        bgra = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)
        self._seg_buf.put(image.frame, bgra[:, :, 2].copy())      # CARLA tag is in R

    def _on_lidar(self, scan) -> None:
        pts = np.frombuffer(scan.raw_data, np.float32).reshape(-1, 4).copy()
        self._lidar_buf.put(scan.frame, (pts, _matrix(scan.transform)))

    def take(self, frame: int) -> SensorFrame | None:
        cam, lidar = self._cam_buf.take(frame), self._lidar_buf.take(frame)
        if cam is None or lidar is None:
            return None
        z = float(self._sess.vehicle.get_transform().location.z)
        return SensorFrame(cam[0], lidar[0], cam[1], lidar[1], z)

    def take_seg(self, frame: int) -> np.ndarray | None:
        """(h, w) uint8 CARLA tags of exactly `frame`; None on timeout or when seg is off."""
        return None if self._seg_buf is None else self._seg_buf.take(frame)

    def close(self) -> tuple[str, ...]:
        errors, actors, self._actors = [], self._actors, []
        for actor in actors:
            for action in (actor.stop, actor.destroy):      # a failed stop must not skip destroy
                try:
                    action()
                except Exception as exc:
                    errors.append(f"sensor {getattr(actor, 'id', '?')}: {exc!r}")
        return tuple(errors)
