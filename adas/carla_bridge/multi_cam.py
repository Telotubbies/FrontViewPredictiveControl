"""Tesla-style 4-camera surround rig on the ego, frames matched to the CARLA frame id [SIM-CARLA].

Extrinsics are in the CARLA vehicle frame (x forward, y right, z up, metres; yaw in degrees,
positive turns right). Each listen callback runs on a CARLA thread and only copies the image and
its transform into a per-camera FrameBuffer, so take(frame) never mixes ticks: either all four
cameras of exactly `frame` come back together, or None.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from adas.carla_bridge.sensors import FrameBuffer, _matrix

log_ = logging.getLogger("adas.carla_bridge.multi_cam")

CAMERA_NAMES = ("front", "rear", "left_repeater", "right_repeater")


@dataclass(frozen=True, slots=True)
class CameraSpec:
    name: str
    x: float
    y: float
    z: float
    yaw: float
    fov: float
    pitch: float = 0.0


def default_camera_specs() -> tuple[CameraSpec, ...]:
    """The four surround cameras in CAMERA_NAMES order (pure, no CARLA)."""
    return (
        CameraSpec("front", x=1.5, y=0.0, z=1.6, yaw=0.0, fov=90.0),
        CameraSpec("rear", x=-2.1, y=0.0, z=1.2, yaw=180.0, fov=120.0),
        CameraSpec("left_repeater", x=0.6, y=-0.95, z=1.1, yaw=-130.0, fov=90.0),
        CameraSpec("right_repeater", x=0.6, y=0.95, z=1.1, yaw=130.0, fov=90.0),
    )


@dataclass(frozen=True, slots=True)
class SurroundCamConfig:
    width: int = 640
    height: int = 360
    specs: tuple[CameraSpec, ...] = field(default_factory=default_camera_specs)
    timeout_s: float = 2.0


@dataclass(frozen=True, slots=True)
class SurroundFrame:
    frame: int
    rgb: dict[str, np.ndarray]  # name -> (h, w, 3) uint8
    cam_to_world: dict[str, np.ndarray]  # name -> (4, 4), captured with the image


class SurroundCamRig:
    def __init__(self, sess, cfg: SurroundCamConfig | None = None) -> None:
        self._sess, self._cfg = sess, cfg or SurroundCamConfig()
        names = [s.name for s in self._cfg.specs]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate camera names: {names}")
        self._bufs: dict[str, FrameBuffer] = {n: FrameBuffer() for n in names}
        self._actors: list = []
        try:
            for spec in self._cfg.specs:
                self._spawn(spec)
        except Exception:
            self.close()  # a half-built rig must not leak its first cameras
            raise

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._bufs)

    def _spawn(self, spec: CameraSpec) -> None:
        carla, world = self._sess._carla, self._sess.world
        bp = world.get_blueprint_library().find("sensor.camera.rgb")
        for key, value in (
            ("image_size_x", self._cfg.width),
            ("image_size_y", self._cfg.height),
            ("fov", spec.fov),
            ("sensor_tick", 0.0),
        ):
            bp.set_attribute(key, str(value))
        tf = carla.Transform(
            carla.Location(x=spec.x, y=spec.y, z=spec.z),
            carla.Rotation(pitch=spec.pitch, yaw=spec.yaw, roll=0.0),
        )
        actor = world.spawn_actor(bp, tf, attach_to=self._sess.vehicle)
        self._actors.append(actor)
        actor.listen(self._callback(spec.name))

    def _callback(self, name: str):
        buf = self._bufs[name]

        def on_image(image) -> None:
            bgra = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)
            buf.put(image.frame, (bgra[:, :, 2::-1].copy(), _matrix(image.transform)))

        return on_image

    def take(self, frame: int) -> SurroundFrame | None:
        """All cameras of exactly `frame`; None if any camera times out."""
        rgb, tfs = {}, {}
        for name, buf in self._bufs.items():
            got = buf.take(frame, self._cfg.timeout_s)
            if got is None:
                log_.warning("surround camera %s missed frame %d", name, frame)
                return None
            rgb[name], tfs[name] = got
        return SurroundFrame(frame, rgb, tfs)

    def close(self) -> tuple[str, ...]:
        errors, actors, self._actors = [], self._actors, []
        for actor in actors:
            for action in (actor.stop, actor.destroy):  # a failed stop must not skip destroy
                try:
                    action()
                except Exception as exc:
                    errors.append(f"camera {getattr(actor, 'id', '?')}: {exc!r}")
        return tuple(errors)
